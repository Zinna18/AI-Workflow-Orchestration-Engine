import re

def is_valid_email(email):
    return re.match(r'^[\w\.-]+@[\w\.-]+\.\w+$', email) is not None

def is_valid_time(time_str):
    # Simple check for numbers and am/pm or format 14:00
    return re.match(r'(\d{1,2}(:\d{2})?\s*(am|pm|a\.m\.|p\.m\.|o\'clock))|(\d{1,2}:\d{2})', time_str, re.IGNORECASE) is not None

def validate_intent_entities(intent, entities):
    """
    Validates if the extracted entities satisfy the requirements of the predicted intent.
    Returns a tuple (is_valid, missing_entities_list).
    """
    missing = []
    
    # Standardize intent name
    if not intent:
        return False, ["a clear request"]
        
    intent = intent.lower().strip()
    
    if intent == "create_meeting":
        if not entities.get("person"):
            missing.append("person to meet with")
        
        has_time = entities.get("time") and is_valid_time(entities["time"])
        has_date = entities.get("date")
        
        if not has_date:
            missing.append("date of the meeting")
        if not has_time:
            missing.append("time of the meeting")
            
    elif intent == "create_reminder":
        if not entities.get("task_name"):
            missing.append("reminder topic or task name")
            
        has_time = entities.get("time") and is_valid_time(entities["time"])
        has_date = entities.get("date")
        
        if not has_date:
            missing.append("date for the reminder")
        if not has_time:
            missing.append("time for the reminder")
            
    elif intent == "create_task":
        if not entities.get("task_name"):
            missing.append("task name")
            
    elif intent == "draft_email":
        if not entities.get("person") and not (entities.get("email") and is_valid_email(entities["email"])):
            missing.append("recipient of the email (name or valid email address)")
            
    elif intent == "cancel_event":
        if not entities.get("person") and not entities.get("time") and not entities.get("date") and not entities.get("task_name"):
            missing.append("details (like person, time, or date) to identify the event to cancel")
            
    elif intent == "query_schedule":
        # Usually checking schedule might not absolutely require time, but often good. Let's make it optional.
        pass
        
    elif intent == "greeting":
        pass
        
    elif intent == "fallback":
        missing.append("a clear request")
        
    is_valid = len(missing) == 0
    return is_valid, missing
