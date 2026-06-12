import re
import spacy

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Warning: en_core_web_sm not found for preprocess.")
    nlp = None

def clean_text(text: str) -> str:
    """Removes special characters and extra whitespaces."""
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def normalize_text(text: str) -> str:
    """Converts text to lowercase."""
    return text.lower()

def remove_stopwords(text: str) -> str:
    """Removes stopwords using spaCy."""
    if not nlp:
        return text
    
    doc = nlp(text)
    filtered_tokens = [token.text for token in doc if not token.is_stop]
    return " ".join(filtered_tokens)

def tokenize(text: str) -> list:
    """Tokenizes the string."""
    if not nlp:
        return text.split()
    doc = nlp(text)
    return [token.text for token in doc]

def preprocess_for_intent(text: str) -> str:
    """Full preprocessing pipeline for Intent Classification."""
    text = clean_text(text)
    text = normalize_text(text)
    text = remove_stopwords(text)
    return text

def preprocess_for_ner(text: str) -> str:
    """Preprocessing for NER (keeps casing, punctuation, and stopwords for context)."""
    # Just remove extra whitespaces, but keep original case and punctuation
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
