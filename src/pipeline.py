import time
from src import intent_classifier, ner_engine, validation_engine, confidence_engine, fallback_handler, session_manager, preprocess

fallback_engine = fallback_handler.FallbackEngine()

def process(text, session_id=None, conv_manager=None, use_hf=False):
    session = None
    if conv_manager:
        session = conv_manager.get_session(session_id)
        session.add_history("user", text)
        session.turn_count += 1
        session.total_turns += 1

    if use_hf:
        ner_engine.load_hf()

    def get_professional_response(intent, entities):
        intent = intent.lower()
        if intent == "create_meeting":
            person = entities.get("person", "someone").title()
            date_str = entities.get("date", "")
            time_str = entities.get("time", "")
            when = f" on {date_str}" if date_str else ""
            when += f" at {time_str}" if time_str else ""
            return f"Got it! I have successfully scheduled your meeting with {person}{when}."
        elif intent == "create_task":
            task = entities.get("task_name", "the task")
            return f"Done. I've added '{task}' to your tasks."
        elif intent == "create_reminder":
            task = entities.get("task_name", "the reminder")
            date_str = entities.get("date", "")
            time_str = entities.get("time", "")
            when = f" for {date_str}" if date_str else ""
            when += f" at {time_str}" if time_str else ""
            return f"I've set a reminder for '{task}'{when}."
        elif intent == "draft_email":
            person = entities.get("person", entities.get("email", "them")).title()
            return f"I've drafted an email to {person} for you."
        elif intent == "cancel_event":
            target = entities.get("task_name", entities.get("person", "the event")).title()
            return f"Alright, I've cancelled {target} as requested."
        elif intent == "query_schedule":
            return "Here is a quick look at your current schedule."
        elif intent == "greeting":
            return "Hi there! ✨ I'm here to help make your day a little easier. You can ask me to schedule a meeting, set a reminder, draft an email, or create a task. What can I do for you today?"
        else:
            return f"I have successfully processed your request."

    # Check for cancellation
    if text.strip().lower() in ["cancel", "stop", "nevermind", "abort"]:
        if session:
            session.reset()
        return {
            "input_text": text,
            "fallback_response": "Okay, I've cancelled that. What else can I help you with?"
        }

    # Preprocessing
    intent_text = preprocess.preprocess_for_intent(text)
    ner_text = preprocess.preprocess_for_ner(text)

    intent_lr, conf_lr = intent_classifier.predict_intent(intent_classifier.model_lr, intent_text)
    intent_svm, conf_svm = intent_classifier.predict_intent(intent_classifier.model_svm, intent_text)

    # Always fetch LLM intent for comparison
    llm_intent, llm_conf = fallback_handler.classify_intent_with_llm(text)

    # Use LR intent as primary since it has actual probabilities.
    primary_intent = intent_lr
    primary_conf = conf_lr
    
    # Production-Level Heuristic: Trust the LLM if the basic ML model is uncertain
    if primary_conf < 0.85 and llm_intent != 'fallback':
        primary_intent = llm_intent
        primary_conf = 0.95 # High confidence because LLM is a stronger reasoning engine
    
    # Heuristic: If we predict 'greeting' but the text is not in a common greeting list, trust the LLM
    if primary_intent == 'greeting':
        clean_text = text.strip().lower()
        common_greetings = ["hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening", "howdy"]
        if clean_text not in common_greetings:
            if llm_intent != "fallback":
                primary_intent = llm_intent
                primary_conf = 0.95
            else:
                primary_intent = "fallback"
                primary_conf = 1.0

    is_slot_filling = session and session.current_intent and session.missing_entities
    
    if primary_intent == 'fallback' and not is_slot_filling:
        if llm_intent != 'fallback':
            primary_intent = llm_intent
            primary_conf = llm_conf

    # Multi-turn context logic
    if session:
        if session.current_intent and session.missing_entities:
            # We are in slot filling mode
            # Check if user completely changed topic (extremely high confidence new intent)
            if primary_intent != 'fallback' and primary_conf > 0.95 and primary_intent != session.current_intent:
                # User changed topic, reset session and use new intent
                session.reset()
                session.current_intent = primary_intent
                session.fallback_count = 0
            else:
                # Maintain existing intent context
                primary_intent = session.current_intent
                primary_conf = 1.0 # Contextually assumed
        else:
            # New turn, no pending slots
            if primary_intent != 'fallback':
                session.current_intent = primary_intent
                session.fallback_count = 0
        
    start_t = time.time()
    rule_based_ents = ner_engine.extract_entities_rule_based(ner_text)
    rb_time = (time.time() - start_t) * 1000
    
    start_t = time.time()
    spacy_ents = ner_engine.extract_entities_spacy(ner_text)
    spacy_time = (time.time() - start_t) * 1000
    
    # Context Continuation Heuristic for Slot Filling
    if is_slot_filling:
        # Ask LLM to robustly extract any missing entities, ignoring garbage
        extracted_from_llm = fallback_handler.extract_slot_entity_with_llm(text.strip(), session.missing_entities)
        
        # Merge the LLM's findings into our rule-based set
        for k, v in extracted_from_llm.items():
            if k not in rule_based_ents:
                rule_based_ents[k] = v
                session.fallback_count = 0  # Reset fallback counter since progress was made
    
    result = {
        "input_text": text,
        "predicted_intent_lr": intent_lr,
        "confidence_lr": conf_lr,
        "predicted_intent_svm": intent_svm,
        "confidence_svm": conf_svm,
        "predicted_intent_llm": llm_intent,
        "confidence_llm": llm_conf,
        "session_intent": primary_intent if session else None,
        "primary_intent": primary_intent,
        "extracted_entities": {
            "rule_based": {"entities": rule_based_ents, "time_ms": rb_time},
            "spacy": {"entities": spacy_ents, "time_ms": spacy_time}
        }
    }
    
    if ner_engine.hf_ner:
        start_t = time.time()
        hf_ents = ner_engine.extract_entities_hf(text)
        hf_time = (time.time() - start_t) * 1000
        result["extracted_entities"]["huggingface"] = {"entities": hf_ents, "time_ms": hf_time}
        
    # Phase 3: Validation & Confidence Layer
    # Combine entities from rule-based and spacy for a richer set to validate
    best_entities = {**spacy_ents, **rule_based_ents}
    
    if session:
        session.update_entities(best_entities)
        best_entities = session.collected_entities
    
    is_valid, missing_ents = validation_engine.validate_intent_entities(primary_intent, best_entities)
    final_confidence, conf_category = confidence_engine.calculate_confidence(primary_conf, is_valid, len(best_entities))
    
    if session:
        session.missing_entities = missing_ents
    
    result["validation"] = {
        "is_valid": is_valid,
        "missing_entities": missing_ents,
        "final_confidence": float(round(final_confidence, 2)),
        "confidence_category": conf_category
    }
    
    if conf_category == "Low Confidence":
        primary_intent = "fallback"
        
    if primary_intent == 'fallback':
        fb_msg = (
            "I'm sorry, I didn't quite catch that. Did you mean:\n\n"
            "* Schedule a meeting\n"
            "* Reminder\n"
            "* Draft an email\n"
            "* Create a task"
        )
        result["fallback_response"] = fb_msg
        if session:
            session.add_history("assistant", fb_msg)

    elif not is_valid:
        if session:
            session.fallback_count += 1
            session.total_fallbacks += 1
            if session.fallback_count >= 3:
                fb_msg = "I'm having a hard time understanding the details. Let's start over. What can I help you with?"
                result["fallback_response"] = fb_msg
                session.add_history("assistant", fb_msg)
                session.reset()
                return result
                
        clarification_msg = fallback_handler.generate_clarification_question(primary_intent, missing_ents, text)
        result["clarification_question"] = clarification_msg
        if session:
            session.add_history("assistant", clarification_msg)
    else:
        # Valid and complete
        success_msg = get_professional_response(primary_intent, best_entities)
        result["success_response"] = success_msg
        if session:
            session.completed_intents.append(primary_intent)
            session.add_history("assistant", success_msg)
            session.reset() # clear current task

    return result
