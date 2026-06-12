# Stackly AI Assistant - Architecture & System Design

This document provides a comprehensive overview of the architecture and design patterns used in the Stackly AI Assistant. The system is designed for production use, prioritizing robustness, modularity, and natural conversational flow.

## High-Level Architecture

Stackly AI utilizes a pipeline-driven architecture. User inputs flow from the frontend interface through a series of specialized Natural Language Processing (NLP) engines, culminating in a dynamic response generation system.

### Core Components

1.  **Frontend Interface (Streamlit App)**
    *   **Location:** `app/main.py`
    *   **Role:** Provides a premium, interactive user interface. It handles real-time chat, renders dynamic metrics dashboards, and manages the visual presentation of intent probabilities, confidence scores, and extracted entities.
    *   **Key Features:** Custom CSS for modern UI/UX, responsive layout, side-by-side analytical dashboard.

2.  **Core Orchestrator (Pipeline)**
    *   **Location:** `src/pipeline.py`
    *   **Role:** The brain of the application. It receives input from the UI and routes it sequentially through the preprocessing, intent classification, NER, and validation stages.
    *   **Key Features:** Manages the multi-turn conversational context, handles fallbacks, and delegates tasks to specific engines based on heuristic thresholds.

3.  **Intent Classification Engine**
    *   **Location:** `src/intent_classifier.py`
    *   **Role:** Determines the user's primary goal (e.g., `create_meeting`, `draft_email`).
    *   **Implementation:** Utilizes an ensemble approach, primarily leaning on lightweight traditional ML models (Logistic Regression, SVM) for speed, with robust confidence thresholding.

4.  **Named Entity Recognition (NER) Ensemble**
    *   **Location:** `src/ner_engine.py`
    *   **Role:** Extracts structured data (Dates, Times, Persons, Locations) from unstructured text.
    *   **Implementation:** Employs a multi-layered extraction strategy:
        *   **Rule-Based (Regex):** Fast, precise extraction for common patterns.
        *   **spaCy:** General-purpose statistical NER.
        *   **HuggingFace (Optional/On-Demand):** Deep learning-based extraction for complex edge cases.

5.  **Validation & Confidence Layer**
    *   **Location:** `src/validation_engine.py`, `src/confidence_engine.py`
    *   **Role:** Ensures the extracted data meets the minimum requirements for the identified intent.
    *   **Implementation:** Maps intents to required entity slots. Penalizes the overall confidence score if crucial information is missing.

6.  **Fallback & LLM Integration**
    *   **Location:** `src/fallback_handler.py`
    *   **Role:** Steps in when traditional ML models fail or when conversational context requires intelligent reasoning (e.g., generating natural clarification questions).
    *   **Implementation:** Integrates with Groq LLM APIs to handle ambiguous intents and perform dynamic slot-filling.

7.  **Session & State Management**
    *   **Location:** `src/session_manager.py`
    *   **Role:** Maintains the multi-turn conversational memory.
    *   **Implementation:** Tracks chat history, current active intent, missing entities across turns, and handles context resets when the user completes a task or changes the topic.

## Data Flow Diagram

```mermaid
graph TD
    A[User Input] --> B(Streamlit UI)
    B --> C{Pipeline Orchestrator}
    C --> D[Preprocessing]
    D --> E[Intent Classification LR/SVM]
    E --> F{Confidence > Threshold?}
    F -- Yes --> H[NER Ensemble]
    F -- No --> G[LLM Fallback Intent]
    G --> H
    H --> I[Validation Engine]
    I --> J{Are Slots Filled?}
    J -- Yes --> K[Generate Success Response]
    J -- No --> L[LLM Clarification Generation]
    K --> M(Update UI & Session State)
    L --> M
```

## State Management Design

The system implements a robust state machine via `ConversationManager`. 
- **Slot Filling:** When an intent is detected but lacks required entities, the session enters a "slot filling" state. Subsequent user inputs are evaluated within the context of the active intent.
- **Topic Switching:** If the intent classifier detects a highly confident completely different intent during slot filling, the system safely aborts the current task and pivots to the new context.
- **Fail-safes:** If the user fails to provide valid entities after consecutive turns (fallback count exceeds threshold), the system automatically resets the state to prevent infinite loops.
