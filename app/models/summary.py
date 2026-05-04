from datetime import datetime
from typing import Optional, Dict, Any
import json
from sqlalchemy import Column, Integer, String, Text, DateTime, SmallInteger
from sqlalchemy.ext.mutable import MutableDict
from sqlalchemy.dialects.sqlite import JSON
from app.database import Base


class Summary(Base):
    __tablename__ = "summary_records"

    id = Column(Integer, primary_key=True, index=True)
    original_text = Column(Text, nullable=False)
    summary_text = Column(Text, nullable=False)
    sentence_count = Column(Integer, nullable=False)
    algorithm = Column(String(50), nullable=False, default="extractive")
    created_at = Column(DateTime, default=datetime.utcnow)

    feedback = Column(SmallInteger, nullable=True)
    feedback_at = Column(DateTime, nullable=True)

    reference_summary = Column(Text, nullable=True)
    rouge_scores = Column(MutableDict.as_mutable(JSON), nullable=True)

    used_fallback = Column(SmallInteger, nullable=True, default=0)

    def __repr__(self):
        return f"<Summary(id={self.id}, algorithm={self.algorithm}, feedback={self.feedback})>"

    def set_feedback(self, feedback: int) -> None:
        if feedback not in [-1, 0, 1]:
            raise ValueError("Feedback must be -1 (thumbs down), 0 (none), or 1 (thumbs up)")
        self.feedback = feedback
        self.feedback_at = datetime.utcnow()

    def set_rouge_scores(self, scores: Dict[str, Any]) -> None:
        self.rouge_scores = scores

    def get_rouge_scores(self) -> Optional[Dict[str, Any]]:
        return self.rouge_scores
