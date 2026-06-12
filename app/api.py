import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src import pipeline, session_manager, validation_engine, confidence_engine

app = FastAPI(
    title="Stackly AI Backend",
    description="NLP Pipeline API",
    version="1.0.0"
)

# Pydantic Models
class QueryRequest(BaseModel):
    text: str
    session_id: str | None = None

class IntentPrediction(BaseModel):
    primary_intent: str
    confidence: float
    fallback_used: bool

class NERPrediction(BaseModel):
    entities: dict

class ValidationResult(BaseModel):
    is_valid: bool
    missing_entities: list
    confidence_category: str

# Endpoints
@app.post("/predict_intent", response_model=IntentPrediction)
async def predict_intent(request: QueryRequest):
    manager = session_manager.ConversationManager()
    res = pipeline.process(request.text, session_id=request.session_id, conv_manager=manager)
    manager.save()
    
    val = res.get("validation", {})
    return IntentPrediction(
        primary_intent=res.get("primary_intent", "unknown"),
        confidence=val.get("final_confidence", 0.0),
        fallback_used=res.get("predicted_intent_llm") is not None
    )

@app.post("/extract_entities", response_model=NERPrediction)
async def extract_entities(request: QueryRequest):
    manager = session_manager.ConversationManager()
    res = pipeline.process(request.text, session_id=request.session_id, conv_manager=manager)
    manager.save()
    
    # Returning the final merged entities from the session
    session = manager.get_session(request.session_id if request.session_id else res.get("session_id"))
    
    return NERPrediction(
        entities=session.collected_entities
    )

@app.post("/validate_input", response_model=ValidationResult)
async def validate_input(request: QueryRequest):
    manager = session_manager.ConversationManager()
    res = pipeline.process(request.text, session_id=request.session_id, conv_manager=manager)
    manager.save()
    
    val = res.get("validation", {})
    return ValidationResult(
        is_valid=val.get("is_valid", False),
        missing_entities=val.get("missing_entities", []),
        confidence_category=val.get("confidence_category", "Low Confidence")
    )

@app.post("/confidence_score")
async def confidence_score(request: QueryRequest):
    manager = session_manager.ConversationManager()
    res = pipeline.process(request.text, session_id=request.session_id, conv_manager=manager)
    
    val = res.get("validation", {})
    return {
        "score": val.get("final_confidence", 0.0),
        "category": val.get("confidence_category", "Low Confidence")
    }

@app.post("/fallback_handler")
async def handle_fallback(request: QueryRequest):
    manager = session_manager.ConversationManager()
    res = pipeline.process(request.text, session_id=request.session_id, conv_manager=manager)
    manager.save()
    
    if "fallback_response" in res:
        return {"action": "fallback", "message": res["fallback_response"]}
    elif "clarification_question" in res:
        return {"action": "clarify", "message": res["clarification_question"]}
    elif "success_response" in res:
        return {"action": "success", "message": res["success_response"]}
        
    return {"action": "unknown", "message": "No specific fallback triggered."}
