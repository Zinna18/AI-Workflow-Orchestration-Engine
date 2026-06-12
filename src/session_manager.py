import uuid
import time
import json
import os
from src import config

class Session:
    def __init__(self, session_id):
        self.session_id = session_id
        self.current_intent = None
        self.collected_entities = {}
        self.missing_entities = []
        self.turn_count = 0
        self.fallback_count = 0
        self.total_turns = 0
        self.total_fallbacks = 0
        self.completed_intents = []
        self.last_updated = time.time()
        self.history = []

    def to_dict(self):
        return {
            "session_id": self.session_id,
            "current_intent": self.current_intent,
            "collected_entities": self.collected_entities,
            "missing_entities": self.missing_entities,
            "turn_count": self.turn_count,
            "fallback_count": self.fallback_count,
            "total_turns": getattr(self, 'total_turns', self.turn_count),
            "total_fallbacks": getattr(self, 'total_fallbacks', self.fallback_count),
            "completed_intents": getattr(self, 'completed_intents', []),
            "last_updated": self.last_updated,
            "history": self.history
        }

    @classmethod
    def from_dict(cls, data):
        s = cls(data["session_id"])
        s.current_intent = data.get("current_intent")
        s.collected_entities = data.get("collected_entities", {})
        s.missing_entities = data.get("missing_entities", [])
        s.turn_count = data.get("turn_count", 0)
        s.fallback_count = data.get("fallback_count", 0)
        s.total_turns = data.get("total_turns", s.turn_count)
        s.total_fallbacks = data.get("total_fallbacks", s.fallback_count)
        s.completed_intents = data.get("completed_intents", [])
        s.last_updated = data.get("last_updated", time.time())
        s.history = data.get("history", [])
        return s

    def update_entities(self, new_entities):
        """Merges new extracted entities into the collected entities."""
        for k, v in new_entities.items():
            if v and (isinstance(v, dict) and "error" not in v) or (isinstance(v, str)):
                 self.collected_entities[k] = v
        self.last_updated = time.time()
        
    def add_history(self, role, text):
        self.history.append({"role": role, "text": text, "timestamp": time.time()})
        self.last_updated = time.time()
        
    def reset(self):
        """Resets the current intent and entity state."""
        self.current_intent = None
        self.collected_entities = {}
        self.missing_entities = []
        self.turn_count = 0
        self.fallback_count = 0
        self.last_updated = time.time()


class ConversationManager:
    def __init__(self, persist_file=None):
        self.persist_file = persist_file or config.SESSIONS_PATH
        self.sessions = {}
        self.load()
        
    def load(self):
        if os.path.exists(self.persist_file):
            try:
                with open(self.persist_file, "r") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        self.sessions[k] = Session.from_dict(v)
            except Exception as e:
                pass
                
    def save(self):
        try:
            with open(self.persist_file, "w") as f:
                json.dump({k: v.to_dict() for k, v in self.sessions.items()}, f)
        except Exception:
            pass

    def get_session(self, session_id=None):
        if not session_id or session_id not in self.sessions:
            session_id = session_id or str(uuid.uuid4())
            self.sessions[session_id] = Session(session_id)
        return self.sessions[session_id]
        
    def delete_session(self, session_id):
        if session_id in self.sessions:
            del self.sessions[session_id]
