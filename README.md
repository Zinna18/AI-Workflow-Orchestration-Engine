# Stackly AI Assistant 🤖

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=Streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready NLP pipeline featuring a premium, multi-turn conversational interface. Stackly AI is designed to seamlessly integrate into professional environments, managing tasks, scheduling meetings, and drafting emails with high accuracy and a polished user experience.

## 📖 Documentation

For detailed technical information, please refer to our dedicated documentation:

- 🏗️ **[Architecture & System Design](docs/ARCHITECTURE.md)**: Understand the core pipeline, data flow, and state management.
- ⚙️ **[Technical Reference & API](docs/API_REFERENCE.md)**: Detailed breakdown of modules, functions, and configuration.

## ✨ Core Features

- **Premium Streamlit Dashboard**: A sleek, dark-mode optimized chat interface with a real-time, side-by-side analytical dashboard displaying live pipeline metrics.
- **Robust Multi-turn Session Management**: Advanced contextual tracking and slot-filling. The assistant intelligently remembers past turns, handles topic switching, and gracefully recovers from missing information.
- **Hybrid Intent Classification**: Combines the speed of traditional Machine Learning (Logistic Regression, SVM) with the reasoning capabilities of Groq LLMs acting as a fallback for ambiguous inputs.
- **Ensemble NER Extraction**: Utilizes a tiered approach combining fast rule-based regular expressions, general-purpose `spaCy` extraction, and deep-learning `HuggingFace` models for maximum entity coverage.
- **Intelligent Validation Layer**: Dynamically calculates confidence scores and penalizes missing required entities, leveraging the LLM to generate natural, conversational clarification queries.

## 📂 Project Structure

```text
├── app/
│   └── main.py            # Streamlit Application and UI Dashboard
├── data/                  # Datasets and generated synthetic data
├── docs/                  # Production documentation
│   ├── ARCHITECTURE.md    # System architecture guide
│   └── API_REFERENCE.md   # Developer API documentation
├── logs/                  # Application logs and session states
├── models/                # Serialized machine learning models (.pkl)
├── notebooks/             # Exploratory analysis and training notebooks
├── reports/               # Evaluation metrics and generated reports
├── src/                   # Core pipeline modules
│   ├── config.py          # Centralized configuration
│   ├── pipeline.py        # Main orchestrator
│   └── ...                # Engines (Intent, NER, Validation, Confidence)
├── requirements.txt       # Project dependencies
└── README.md              # Project overview
```

## 🚀 Quick Start

### 1. Prerequisites

Ensure you have Python 3.10+ installed.

### 2. Install Dependencies

```bash
# Install core Python requirements
pip install -r requirements.txt

# Download the required spaCy model
python -m spacy download en_core_web_sm
```

### 3. Environment Variables

For the LLM fallback and advanced dynamic clarification generation to work, you must set your Groq API key.

```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

### 4. Run the Application

Launch the premium Streamlit dashboard:

```bash
streamlit run app/main.py
```

Navigate to `http://localhost:8501` in your browser to interact with the assistant and view real-time pipeline metrics.

---
*Built for the Modern Professional Workflow.*
