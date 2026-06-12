# Stackly AI Assistant - Technical Reference & API

This document serves as a technical guide for developers working with the Stackly AI Assistant codebase. It details the primary interfaces, configuration points, and module functionalities.

## Core Modules

### 1. Orchestration (`src/pipeline.py`)

The pipeline orchestrator acts as the central router for all processing requests.

*   `process(text: str, session_id: str, conv_manager: ConversationManager, use_hf: bool = False) -> dict`
    *   **Description:** Processes a single user utterance. Manages the full lifecycle of intent prediction, entity extraction, context tracking, and response generation.
    *   **Parameters:**
        *   `text`: The raw user input string.
        *   `session_id`: Unique identifier for the user session.
        *   `conv_manager`: Instance of `ConversationManager` to maintain state.
        *   `use_hf`: Boolean flag to enable heavy-weight HuggingFace NER models.
    *   **Returns:** A dictionary containing comprehensive metrics:
        *   `primary_intent`: Final resolved intent.
        *   `extracted_entities`: Dictionary of entities discovered by various engines.
        *   `validation`: Dictionary detailing requirement fulfillment.
        *   `success_response` | `clarification_question` | `fallback_response`: The final text to display to the user.

### 2. Session Management (`src/session_manager.py`)

Handles multi-turn state persistence.

*   `Class ConversationManager`
    *   `get_session(session_id: str) -> Session`: Retrieves an existing session or initializes a new one.
    *   `save()`: Persists the current state (Implementation details depend on backing store, currently in-memory/file).

*   `Class Session`
    *   `update_entities(new_entities: dict)`: Merges newly extracted entities with historically collected ones.
    *   `add_history(role: str, text: str)`: Appends an interaction to the conversational log.
    *   `reset()`: Clears the current intent, pending entities, and fallback counters after task completion or explicit cancellation.

### 3. Named Entity Recognition (`src/ner_engine.py`)

Provides multiple strategies for extracting structured data.

*   `extract_entities_rule_based(text: str) -> dict`
    *   **Description:** Utilizes highly optimized regular expressions to catch explicit time, date, priority, and application names. Recommended for fast, predictable parsing.
*   `extract_entities_spacy(text: str) -> dict`
    *   **Description:** Leverages `en_core_web_sm` for general statistical entity recognition (PERSON, GPE, DATE, TIME).
*   `extract_entities_hf(text: str) -> dict`
    *   **Description:** Connects to HuggingFace `pipeline("ner")`. Use cautiously in synchronous flows due to potential latency overhead.

### 4. Validation & Confidence (`src/validation_engine.py`, `src/confidence_engine.py`)

Ensures data integrity before task execution.

*   `validate_intent_entities(intent: str, entities: dict) -> Tuple[bool, list]`
    *   **Description:** Cross-references the detected intent against a hardcoded schema of required fields (e.g., `create_meeting` requires `person` and `date`/`time`).
    *   **Returns:** A boolean indicating validity and a list of missing required slot keys.
*   `calculate_confidence(base_conf: float, is_valid: bool, entity_count: int) -> Tuple[float, str]`
    *   **Description:** Adjusts the ML classifier's raw probability score. Penalizes scores heavily if required entities are missing, dropping them into a "Low Confidence" category which triggers LLM fallback.

### 5. LLM Fallback (`src/fallback_handler.py`)

Interfaces with external generative models for complex reasoning.

*   `classify_intent_with_llm(text: str) -> Tuple[str, float]`
    *   **Description:** Zero-shot classification using an LLM. Used as a secondary opinion when traditional models are uncertain.
*   `generate_clarification_question(intent: str, missing_entities: list, last_input: str) -> str`
    *   **Description:** Generates a professional, context-aware question prompting the user for missing slot data.

## Configuration (`src/config.py`)

Centralized configuration for models, paths, and external API keys.

*   `MODEL_LR_PATH`, `MODEL_SVM_PATH`: Paths to serialized `.pkl` files for intent classifiers.
*   `GROQ_API_KEY`: Required environment variable for LLM fallback capabilities. Ensure this is set in production environments.
