import joblib
import sys
from src import config

def load_models():
    model_lr = None
    model_svm = None
    try:
        if config.MODEL_LR_PATH.exists():
            model_lr = joblib.load(config.MODEL_LR_PATH)
    except Exception as e:
        print(f"Warning: Could not load Logistic Regression model: {e}", file=sys.stderr)

    try:
        if config.MODEL_SVM_PATH.exists():
            model_svm = joblib.load(config.MODEL_SVM_PATH)
    except Exception as e:
        print(f"Warning: Could not load SVM model: {e}", file=sys.stderr)
        
    return model_lr, model_svm

model_lr, model_svm = load_models()

def predict_intent(model, text):
    intent = "unknown"
    confidence = 0.0
    if model:
        try:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([text])[0]
                max_prob_idx = probs.argmax()
                intent = model.classes_[max_prob_idx]
                confidence = probs[max_prob_idx]
            else:
                intent = model.predict([text])[0]
                confidence = 1.0 # SVM might not have proba
            
            if intent == 'fallback' or confidence < 0.35:
                intent = 'fallback'
        except Exception as e:
            intent = f"Error predicting intent: {e}"
    return intent, float(round(confidence, 2))
