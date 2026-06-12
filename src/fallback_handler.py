import requests

import os

GROK_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

def _call_groq(messages, max_tokens=60, temperature=0.7):
    headers = {
        "Authorization": f"Bearer {GROK_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    try:
        response = requests.post(GROQ_URL, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"DEBUG LLM ERROR: {e}")
        return None

def generate_clarification_question(intent, missing_entities, user_input):
    """
    Calls Grok API to generate a natural clarification question for missing entities.
    """
    missing_str = ", ".join(missing_entities)
    
    prompt = f"""
The user said: "{user_input}"
We detected they want to perform the intent: "{intent}".
However, we are missing the following required information: {missing_str}.

Generate a polite, concise, and natural sounding single question to ask the user for this missing information. 
Do not be overly verbose. Be direct but friendly. Do not include quotes around your response.
"""
    messages = [
        {"role": "system", "content": "You are a helpful, concise AI assistant."},
        {"role": "user", "content": prompt}
    ]
    
    result = _call_groq(messages, max_tokens=60, temperature=0.7)
    if result:
        return result
    return f"Please provide the following missing details: {missing_str}."

def classify_intent_with_llm(user_input):
    """
    Uses the Groq API to classify the user intent when local models fail.
    Returns a tuple (intent, confidence)
    """
    prompt = f"""
Classify the following user input into one of these intents:
- create_meeting
- create_task
- create_reminder
- draft_email
- cancel_event
- query_schedule
- greeting

User Input: "{user_input}"

If the input is gibberish, meaningless letters, or does not clearly match any of the above, respond with "fallback".
Respond ONLY with the exact intent name. Do not include any other text, punctuation, or quotes.
"""
    messages = [
        {"role": "system", "content": "You are a precise intent classification engine."},
        {"role": "user", "content": prompt}
    ]
    
    result = _call_groq(messages, max_tokens=20, temperature=0.0)
    if result:
        predicted_intent = result.lower()
        valid_intents = ["create_meeting", "create_task", "create_reminder", "draft_email", "cancel_event", "query_schedule", "greeting"]
        for valid in valid_intents:
            if valid in predicted_intent:
                return valid, 0.95
                
    return "fallback", 0.0

def extract_slot_entity_with_llm(user_input, missing_entities):
    """
    Uses the Groq API to robustly extract missing entities from a user's conversational response.
    Returns a dictionary of extracted entities, or empty dict if it's gibberish.
    """
    import json
    missing_str = ", ".join(missing_entities)
    prompt = f"""
We are trying to fill the following missing entities: {missing_str}.
The user provided this response: "{user_input}"

Extract the value for any of the missing entities from the user's response.
If the response is gibberish, nonsense, or does not contain a valid value for the missing entities, return an empty JSON object {{}}.
Otherwise, return a JSON object with the extracted values.
Use ONLY the following strict keys in your JSON, depending on what is missing:
- "person" (for names or recipients)
- "time" (for time of day)
- "date" (for calendar dates)
- "task_name" (for task or reminder topics)
- "email" (for email addresses)

Do not make assumptions if the user input is ambiguous or random letters.
Example output format: {{"person": "John Doe", "time": "9 PM"}}
Respond ONLY with valid JSON.
"""
    messages = [
        {"role": "system", "content": "You are a robust entity extraction engine. You ignore gibberish and output strictly JSON."},
        {"role": "user", "content": prompt}
    ]
    
    result = _call_groq(messages, max_tokens=60, temperature=0.0)
    if result:
        try:
            if "```json" in result:
                result = result.split("```json")[1].split("```")[0].strip()
            elif "```" in result:
                result = result.split("```")[1].split("```")[0].strip()
            return json.loads(result)
        except Exception as e:
            print(f"DEBUG JSON Parse Error: {e}")
    return {}


class FallbackEngine:
    def __init__(self, max_retries=3):
        self.max_retries = max_retries
        
    def handle_fallback(self, session):
        """
        Handles fallback escalation based on the number of consecutive fallbacks.
        Returns the fallback message to display to the user.
        """
        session.fallback_count += 1
        
        if session.fallback_count >= self.max_retries:
            session.reset()
            return "I'm sorry, I'm still having trouble understanding. Let's start over. What can I help you with?"
        
        if session.fallback_count == 1:
            return (
                "I could not clearly identify your request. Would you like to:\n"
                "- Schedule a meeting\n"
                "- Create a task\n"
                "- Draft an email"
            )
        elif session.fallback_count == 2:
            return "I'm still not sure what you mean. Could you please rephrase or choose one of the options above?"
        else:
            return "I'm having a hard time. Please try using simpler terms like 'Schedule meeting' or 'Create a task'."
