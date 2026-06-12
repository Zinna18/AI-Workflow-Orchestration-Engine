import re
import sys

# 1. spaCy Model
nlp = None
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
except ImportError:
    print("Warning: spacy not installed.", file=sys.stderr)
except OSError:
    print("Warning: en_core_web_sm model not found.", file=sys.stderr)

# 2. HuggingFace NER
hf_ner = None
def load_hf():
    global hf_ner
    if hf_ner is not None: return
    try:
        from transformers import pipeline, logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_ner = pipeline("ner", aggregation_strategy="simple")
    except Exception as e:
        print(f"Warning: HF pipeline failed to load: {e}", file=sys.stderr)

def extract_entities_rule_based(text):
    """
    Rule-based entity extraction for:
    person, date, time, location, priority, app_name, task_name
    """
    entities = {}
    
    # Priority
    priority_match = re.search(r'\b(high|medium|low|urgent)\b', text, re.IGNORECASE)
    if priority_match:
        entities['priority'] = priority_match.group(1).lower()

    # Time
    time_match = re.search(r'\b(\d{1,2}(:\d{2})?\s*(am|pm|a\.m\.|p\.m\.|o\'clock))\b', text, re.IGNORECASE)
    if time_match:
        entities['time'] = time_match.group(1)

    # Date
    date_match = re.search(r'\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', text, re.IGNORECASE)
    if date_match:
        entities['date'] = date_match.group(1).lower()
        
    # App Name
    app_match = re.search(r'\b(slack|teams|zoom|email|gmail|calendar|jira|notion)\b', text, re.IGNORECASE)
    if app_match:
        entities['app_name'] = app_match.group(1).lower()
        
    # Task Name (heuristics)
    task_match = re.search(r'(?:task|called|for|to|about) ([a-zA-Z0-9\s]+?)(?: on | at | priority | with |$)', text, re.IGNORECASE)
    if task_match:
        task_candidate = task_match.group(1).strip()
        # Avoid matching generic terms
        if len(task_candidate) > 2 and task_candidate.lower() not in ["sprint", "meeting", "email", "the", "me"]:
            entities['task_name'] = task_candidate
            
    # Person (heuristics: capitalized words after 'with', 'to', 'for')
    person_match = re.search(r'\b(?:with|to|for) ([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b', text)
    if person_match:
        entities['person'] = person_match.group(1)
    else:
        # Fallback for lowercase casual typing
        lower_match = re.search(r'\b(?:with|to|for) ([a-zA-Z]+)\b', text)
        if lower_match:
            candidate = lower_match.group(1)
            ignore_list = ["the", "a", "an", "my", "your", "his", "her", "our", "their", "me", "him", "us", "them", "someone", "anyone", "it", "this", "that"]
            if candidate.lower() not in ignore_list:
                entities['person'] = candidate.title()

    return entities

def extract_entities_spacy(text):
    if not nlp:
        return {"error": "spaCy model not loaded"}
    
    doc = nlp(text)
    entities = {}
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            entities['person'] = ent.text
        elif ent.label_ == "DATE":
            entities['date'] = ent.text
        elif ent.label_ == "TIME":
            entities['time'] = ent.text
        elif ent.label_ in ["GPE", "LOC", "FAC"]:
            entities['location'] = ent.text
            
    return entities

def extract_entities_hf(text):
    if not hf_ner:
        return {"error": "HF model not loaded"}
    
    entities = {}
    try:
        hf_ents = hf_ner(text)
        for ent in hf_ents:
            if ent['entity_group'] == 'PER':
                entities['person'] = ent['word']
            elif ent['entity_group'] == 'LOC':
                entities['location'] = ent['word']
    except Exception as e:
        entities['error'] = str(e)
    return entities
