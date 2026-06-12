import sys
import os
from pathlib import Path

# Add project root to path so we can import src
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
import uuid
import time
from src.session_manager import ConversationManager
from src import pipeline

# Configure Page
st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Premium Design
st.markdown("""
<style>
    /* Global Styles */
    body {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    
    /* Custom Chat Bubbles */
    .chat-user {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        padding: 15px 20px;
        border-radius: 20px 20px 0 20px;
        margin-bottom: 10px;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.2);
    }
    .chat-assistant {
        background: #1E2329;
        color: #E2E8F0;
        padding: 15px 20px;
        border-radius: 20px 20px 20px 0;
        margin-bottom: 10px;
        max-width: 80%;
        margin-right: auto;
        border: 1px solid #2D3748;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    /* Metrics panel */
    .metric-card {
        background-color: #1A202C;
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 15px;
        border-left: 4px solid #4facfe;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #A0AEC0;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 1.1rem;
        color: #FFFFFF;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1F2937;
    }
</style>
""", unsafe_allow_html=True)

# Initialization
if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if 'conv_manager' not in st.session_state:
    st.session_state.conv_manager = ConversationManager()
if 'last_result' not in st.session_state:
    st.session_state.last_result = None
if 'page' not in st.session_state:
    st.session_state.page = "chat"

manager = st.session_state.conv_manager
session_id = st.session_state.session_id
current_session = manager.get_session(session_id)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.title("⚡ AI Insights")
    st.markdown("Real-time NLP Pipeline Metrics")
    
    st.divider()
    
    if st.session_state.page == "chat":
        if st.button("📊 View Intent Dashboard", use_container_width=True):
            st.session_state.page = "dashboard"
            st.rerun()
    else:
        if st.button("💬 Back to Chat", use_container_width=True):
            st.session_state.page = "chat"
            st.rerun()
            
    st.divider()
    
    if st.button("🔄 Reset Conversation", use_container_width=True):
        current_session.reset()
        st.session_state.last_result = None
        manager.save()
        st.rerun()
        
    st.divider()
    
    st.subheader("Latest Turn Analysis")
    result = st.session_state.last_result
    
    if result:
        # Intent & Confidence
        primary_intent = result.get('primary_intent', 'unknown')
        val_data = result.get("validation", {})
        final_conf = val_data.get("final_confidence", 0.0)
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Intent</div>
            <div class="metric-value">{primary_intent.upper()}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: {'#48BB78' if final_conf > 0.7 else '#ED8936'};">
            <div class="metric-label">Confidence Score</div>
            <div class="metric-value">{final_conf * 100:.0f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Model Comparison
        st.subheader("Model Comparison")
        intent_lr = result.get('predicted_intent_lr') or 'unknown'
        conf_lr = result.get('confidence_lr', 0.0)
        intent_svm = result.get('predicted_intent_svm') or 'unknown'
        conf_svm = result.get('confidence_svm', 0.0)
        intent_llm = result.get('predicted_intent_llm') or 'fallback'
        conf_llm = result.get('confidence_llm', 0.0)
        
        st.markdown(f"**Logistic Regression:** `{intent_lr}` ({conf_lr*100:.0f}%)")
        st.markdown(f"**SVM:** `{intent_svm}` ({conf_svm*100:.0f}%)")
        st.markdown(f"**Groq LLM:** `{intent_llm}` ({conf_llm*100:.0f}%)")
            
        st.divider()
        
        
        # Extracted Entities Comparison
        st.subheader("Extracted Entities")
        
        extracted = result.get('extracted_entities', {})
        
        # Rule-based
        rb_data = extracted.get('rule_based', {})
        rb_ents = rb_data.get('entities', {})
        st.markdown("**Rule-Based Engine:**")
        if rb_ents and not "error" in rb_ents:
            for k, v in rb_ents.items():
                st.markdown(f"- `{k}`: {v}")
        else:
            st.caption("No entities detected.")
            
        # spaCy
        spacy_data = extracted.get('spacy', {})
        spacy_ents = spacy_data.get('entities', {})
        st.markdown("**spaCy Engine:**")
        if spacy_ents and not "error" in spacy_ents:
            for k, v in spacy_ents.items():
                st.markdown(f"- `{k}`: {v}")
        elif "error" in spacy_ents:
            st.caption(f"Error: {spacy_ents['error']}")
        else:
            st.caption("No entities detected.")
            
        # HuggingFace (if used)
        hf_data = extracted.get('huggingface')
        if hf_data:
            hf_ents = hf_data.get('entities', {})
            st.markdown("**HuggingFace NER:**")
            if hf_ents and not "error" in hf_ents:
                for k, v in hf_ents.items():
                    st.markdown(f"- `{k}`: {v}")
            elif "error" in hf_ents:
                st.caption(f"Error: {hf_ents['error']}")
            else:
                st.caption("No entities detected.")
                
        st.divider()
        
        # Validation
        st.subheader("Validation Status")
        is_valid = val_data.get("is_valid", False)
        if is_valid:
            st.success("✅ Requirements Met")
        else:
            st.error("❌ Missing Entities")
            missing = val_data.get("missing_entities", [])
            for m in missing:
                st.caption(f"- {m}")
    else:
        st.info("Awaiting input...")


if st.session_state.page == "dashboard":
    # ----------------- DASHBOARD -----------------
    st.title("📊 Intent Classification Dashboard")
    st.markdown("Real-time monitoring and analytics for AI intent prediction performance.")
    
    active_sessions = [s for s in manager.sessions.values() if getattr(s, 'total_turns', s.turn_count) > 0]
    total_sessions = len(active_sessions)
    total_turns = sum(getattr(s, 'total_turns', s.turn_count) for s in active_sessions)
    total_fallbacks = sum(getattr(s, 'total_fallbacks', s.fallback_count) for s in active_sessions)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Sessions", total_sessions)
    col2.metric("Total Turns", total_turns)
    accuracy = 100 - (total_fallbacks / max(total_turns, 1) * 100) if total_turns > 0 else 100.0
    col3.metric("Intent Accuracy", f"{accuracy:.1f}%")
    col4.metric("Active Fallbacks", total_fallbacks)
    
    st.divider()
    
    st.subheader("Class Distribution (Live Project Data)")
    import pandas as pd
    
    counts = {"Schedule a meeting": 0, "Reminder": 0, "Draft an email": 0, "Create a task": 0}
    for session in active_sessions:
        intents_to_count = getattr(session, 'completed_intents', [])
        if session.current_intent:
            intents_to_count = intents_to_count + [session.current_intent]
            
        for intent in intents_to_count:
            if intent == "create_meeting": counts["Schedule a meeting"] += 1
            elif intent == "create_reminder": counts["Reminder"] += 1
            elif intent == "draft_email": counts["Draft an email"] += 1
            elif intent == "create_task": counts["Create a task"] += 1
    
    df = pd.DataFrame({
        "Intent": list(counts.keys()),
        "Count": list(counts.values())
    }).set_index("Intent")
    
    st.bar_chart(df)

else:
    # ----------------- MAIN CHAT -----------------
    st.title("Assistant ✨")

    # Display chat history from session
    for msg in current_session.history:
        role = msg["role"]
        text = msg["text"]
        if role == "user":
            st.markdown(f'<div class="chat-user">{text}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-assistant">{text}</div>', unsafe_allow_html=True)

    # Chat Input
    if prompt := st.chat_input("How can I help you today?"):
        # Immediately render user message
        st.markdown(f'<div class="chat-user">{prompt}</div>', unsafe_allow_html=True)
        
        with st.spinner("Processing..."):
            # Process the input using our backend pipeline
            res = pipeline.process(prompt, session_id=session_id, conv_manager=manager)
            st.session_state.last_result = res
            manager.save()
            
            # Determine the response
            if "success_response" in res:
                response_text = res["success_response"]
            elif "clarification_question" in res:
                response_text = res["clarification_question"]
            elif "fallback_response" in res:
                response_text = res["fallback_response"]
            else:
                response_text = "I processed your request but have no response."
                
            st.markdown(f'<div class="chat-assistant">{response_text}</div>', unsafe_allow_html=True)
            
        st.rerun()
