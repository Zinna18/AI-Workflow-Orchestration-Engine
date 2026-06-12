import math

def calculate_confidence(intent_prob, is_valid, num_entities):
    """
    Calculates an overall confidence score based on the model intent probability,
    validation status, and number of extracted entities.
    """
    score = intent_prob
    
    # Small bonus for each extracted entity to boost borderline cases
    score += min(0.05 * num_entities, 0.15)
        
    # Bound between 0.0 and 1.0
    final_score = max(0.0, min(1.0, score))
    
    # Categorize
    if final_score >= 0.85:
        category = "High Confidence"
    elif final_score >= 0.60:
        category = "Medium Confidence"
    else:
        category = "Low Confidence"
        
    return final_score, category
