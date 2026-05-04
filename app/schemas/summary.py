from datetime import datetime
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field


class SummaryCreate(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="中文文章内容，最长2000字")
    max_sentences: int = Field(default=4, ge=3, le=5, description="摘要句数，3-5句")
    force_extractive: bool = Field(default=False, description="强制使用抽取式摘要")


class SummaryResponse(BaseModel):
    id: int
    original_text: str
    summary_text: str
    sentence_count: int
    algorithm: str
    created_at: datetime
    feedback: Optional[int] = None
    feedback_at: Optional[datetime] = None
    used_fallback: Optional[bool] = None
    rouge_scores: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True


class SummaryItem(BaseModel):
    id: int
    summary_preview: str
    original_preview: str
    sentence_count: int
    algorithm: str
    created_at: datetime
    feedback: Optional[int] = None
    used_fallback: Optional[bool] = None

    class Config:
        from_attributes = True


class SummaryListResponse(BaseModel):
    items: List[SummaryItem]
    total: int
    page: int
    page_size: int


class FeedbackRequest(BaseModel):
    feedback: int = Field(..., ge=-1, le=1, description="1=点赞, -1=点踩, 0=清除")


class FeedbackResponse(BaseModel):
    id: int
    feedback: int
    feedback_at: datetime
    message: str


class EvaluationRequest(BaseModel):
    candidate: str = Field(..., description="生成的摘要")
    reference: str = Field(..., description="人工参考摘要")
    language: str = Field(default="chinese", description="语言: chinese 或 english")


class RougeScore(BaseModel):
    precision: float
    recall: float
    f1: float


class EvaluationResponse(BaseModel):
    rouge_1: RougeScore
    rouge_l: RougeScore
    candidate_length: int
    reference_length: int


class SaveEvaluationRequest(BaseModel):
    summary_id: int = Field(..., description="摘要记录ID")
    reference_summary: str = Field(..., description="人工参考摘要")
    language: str = Field(default="chinese", description="语言: chinese 或 english")


class SaveEvaluationResponse(BaseModel):
    id: int
    rouge_scores: Dict[str, Any]
    message: str
