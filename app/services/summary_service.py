from typing import List, Optional, Dict, Any
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import desc

from app.models.summary import Summary
from app.schemas.summary import (
    SummaryCreate, SummaryResponse, SummaryItem, SummaryListResponse,
    FeedbackResponse, EvaluationResponse, SaveEvaluationResponse
)
from app.summarizers import get_summarizer, BaseSummarizer, FallbackSummarizer, ExtractiveSummarizer
from app.utils.rouge import RougeScorer
from app.config import settings


class SummaryService:
    def __init__(self, db: Session):
        self.db = db
        self.summarizer: BaseSummarizer = get_summarizer(settings.SUMMARIZER_TYPE)
        self._rouge_scorer: Optional[RougeScorer] = None

    def _get_rouge_scorer(self, language: str = "chinese") -> RougeScorer:
        if self._rouge_scorer is None or self._rouge_scorer.language != language:
            self._rouge_scorer = RougeScorer(language=language)
        return self._rouge_scorer

    def create_summary(self, request: SummaryCreate) -> SummaryResponse:
        if len(request.text) > settings.MAX_TEXT_LENGTH:
            raise ValueError(f"文本长度不能超过 {settings.MAX_TEXT_LENGTH} 字")

        max_sentences = min(
            max(request.max_sentences, settings.MIN_SENTENCES),
            settings.MAX_SENTENCES
        )

        used_fallback = False
        algorithm_name = self.summarizer.algorithm_name

        if request.force_extractive:
            extractive = ExtractiveSummarizer()
            summary_text = extractive.summarize(request.text, max_sentences)
            algorithm_name = extractive.algorithm_name
        else:
            summary_text = self.summarizer.summarize(request.text, max_sentences)
            
            if isinstance(self.summarizer, FallbackSummarizer):
                used_fallback = self.summarizer.used_fallback
                if used_fallback:
                    algorithm_name = "extractive"

        sentences = self.summarizer.split_sentences(summary_text)
        sentence_count = len(sentences)

        db_summary = Summary(
            original_text=request.text,
            summary_text=summary_text,
            sentence_count=sentence_count,
            algorithm=algorithm_name,
            used_fallback=1 if used_fallback else 0
        )

        self.db.add(db_summary)
        self.db.commit()
        self.db.refresh(db_summary)

        response = SummaryResponse.model_validate(db_summary)
        response.used_fallback = used_fallback
        return response

    def get_summary_by_id(self, summary_id: int) -> Optional[SummaryResponse]:
        db_summary = self.db.query(Summary).filter(Summary.id == summary_id).first()
        if db_summary:
            response = SummaryResponse.model_validate(db_summary)
            if db_summary.used_fallback is not None:
                response.used_fallback = bool(db_summary.used_fallback)
            return response
        return None

    def get_summaries_list(
        self,
        page: int = 1,
        page_size: int = 10
    ) -> SummaryListResponse:
        page = max(page, 1)
        page_size = max(min(page_size, 100), 1)

        query = self.db.query(Summary).order_by(desc(Summary.created_at))

        total = query.count()
        items = query.offset((page - 1) * page_size).limit(page_size).all()

        summary_items = []
        for item in items:
            summary_preview = item.summary_text[:100]
            if len(item.summary_text) > 100:
                summary_preview += "..."

            original_preview = item.original_text[:50]
            if len(item.original_text) > 50:
                original_preview += "..."

            summary_item = SummaryItem(
                id=item.id,
                summary_preview=summary_preview,
                original_preview=original_preview,
                sentence_count=item.sentence_count,
                algorithm=item.algorithm,
                created_at=item.created_at,
                feedback=item.feedback,
                used_fallback=bool(item.used_fallback) if item.used_fallback is not None else None
            )
            summary_items.append(summary_item)

        return SummaryListResponse(
            items=summary_items,
            total=total,
            page=page,
            page_size=page_size
        )

    def set_feedback(self, summary_id: int, feedback: int) -> FeedbackResponse:
        db_summary = self.db.query(Summary).filter(Summary.id == summary_id).first()
        if not db_summary:
            raise ValueError(f"摘要记录 {summary_id} 不存在")

        if feedback not in [-1, 0, 1]:
            raise ValueError("反馈值必须是 -1, 0 或 1")

        db_summary.set_feedback(feedback)
        self.db.commit()
        self.db.refresh(db_summary)

        feedback_text = {1: "点赞", -1: "点踩", 0: "清除"}.get(feedback, "未知")
        return FeedbackResponse(
            id=db_summary.id,
            feedback=db_summary.feedback,
            feedback_at=db_summary.feedback_at,
            message=f"已保存反馈: {feedback_text}"
        )

    def evaluate_summary(
        self,
        candidate: str,
        reference: str,
        language: str = "chinese"
    ) -> EvaluationResponse:
        scorer = self._get_rouge_scorer(language)
        scores = scorer.score(candidate, reference)

        return EvaluationResponse(
            rouge_1=scores["rouge-1"],
            rouge_l=scores["rouge-l"],
            candidate_length=len(candidate),
            reference_length=len(reference)
        )

    def save_evaluation(
        self,
        summary_id: int,
        reference_summary: str,
        language: str = "chinese"
    ) -> SaveEvaluationResponse:
        db_summary = self.db.query(Summary).filter(Summary.id == summary_id).first()
        if not db_summary:
            raise ValueError(f"摘要记录 {summary_id} 不存在")

        scorer = self._get_rouge_scorer(language)
        scores = scorer.score(db_summary.summary_text, reference_summary)

        db_summary.reference_summary = reference_summary
        db_summary.set_rouge_scores(scores)
        self.db.commit()
        self.db.refresh(db_summary)

        return SaveEvaluationResponse(
            id=db_summary.id,
            rouge_scores=scores,
            message=f"已保存评估结果，ROUGE-1 F1: {scores['rouge-1']['f1']:.4f}, ROUGE-L F1: {scores['rouge-l']['f1']:.4f}"
        )
