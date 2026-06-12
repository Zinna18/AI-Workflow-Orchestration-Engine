import os
from pathlib import Path

# Project Roots
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = BASE_DIR / "data"
INTENT_DATASET_PATH = DATA_DIR / "intents_dataset.csv"
NER_DATASET_PATH = DATA_DIR / "ner_dataset.json"

# Model Paths
MODEL_DIR = BASE_DIR / "models"
MODEL_LR_PATH = MODEL_DIR / "intent_model_LogisticRegression.pkl"
MODEL_SVM_PATH = MODEL_DIR / "intent_model_svm.pkl"

# Logs & Sessions
LOG_DIR = BASE_DIR / "logs"
SESSIONS_PATH = LOG_DIR / "sessions.json"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
