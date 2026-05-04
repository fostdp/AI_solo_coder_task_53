from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.summary import (
    SummaryCreate,
    SummaryResponse,
    SummaryListResponse,
    FeedbackRequest,
    FeedbackResponse,
    EvaluationRequest,
    EvaluationResponse,
    SaveEvaluationRequest,
    SaveEvaluationResponse
)
from app.services.summary_service import SummaryService

router = APIRouter(prefix="/api", tags=["summaries"])


@router.post(
    "/summarize",
    response_model=SummaryResponse,
    summary="生成文本摘要",
    description="接收一段中文文章，返回3-5句的摘要。支持生成式模型（Hugging Face API或本地模型），自动fallback到抽取式算法。"
)
def create_summary(
    request: SummaryCreate,
    db: Session = Depends(get_db)
) -> SummaryResponse:
    try:
        service = SummaryService(db)
        return service.create_summary(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"生成摘要失败: {str(e)}")


@router.get(
    "/summaries",
    response_model=SummaryListResponse,
    summary="获取历史摘要列表",
    description="分页获取所有历史生成的摘要记录。"
)
def list_summaries(
    page: int = Query(1, ge=1, description="页码，从1开始"),
    page_size: int = Query(10, ge=1, le=100, description="每页数量"),
    db: Session = Depends(get_db)
) -> SummaryListResponse:
    service = SummaryService(db)
    return service.get_summaries_list(page=page, page_size=page_size)


@router.get(
    "/summaries/{summary_id}",
    response_model=SummaryResponse,
    summary="获取单个摘要详情",
    description="根据ID获取完整的原文和摘要信息，包含反馈和ROUGE分数。"
)
def get_summary(
    summary_id: int,
    db: Session = Depends(get_db)
) -> SummaryResponse:
    service = SummaryService(db)
    summary = service.get_summary_by_id(summary_id)
    if not summary:
        raise HTTPException(status_code=404, detail=f"摘要记录 {summary_id} 不存在")
    return summary


@router.post(
    "/summaries/{summary_id}/feedback",
    response_model=FeedbackResponse,
    summary="提交用户反馈",
    description="为摘要记录提交用户反馈（1=点赞, -1=点踩, 0=清除），用于后续模型调优。"
)
def submit_feedback(
    summary_id: int,
    request: FeedbackRequest,
    db: Session = Depends(get_db)
) -> FeedbackResponse:
    try:
        service = SummaryService(db)
        return service.set_feedback(summary_id, request.feedback)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存反馈失败: {str(e)}")


@router.post(
    "/evaluate",
    response_model=EvaluationResponse,
    summary="评估摘要质量",
    description="计算生成摘要和人工参考摘要之间的ROUGE分数，返回ROUGE-1和ROUGE-L。"
)
def evaluate_summary(
    request: EvaluationRequest
) -> EvaluationResponse:
    try:
        from app.services.summary_service import SummaryService
        from app.database import SessionLocal
        db = SessionLocal()
        try:
            service = SummaryService(db)
            return service.evaluate_summary(
                candidate=request.candidate,
                reference=request.reference,
                language=request.language
            )
        finally:
            db.close()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"评估失败: {str(e)}")


@router.post(
    "/summaries/{summary_id}/evaluate",
    response_model=SaveEvaluationResponse,
    summary="保存评估结果",
    description="为已有摘要记录提供人工参考摘要，计算并保存ROUGE分数到数据库。"
)
def save_evaluation(
    summary_id: int,
    request: SaveEvaluationRequest,
    db: Session = Depends(get_db)
) -> SaveEvaluationResponse:
    try:
        service = SummaryService(db)
        return service.save_evaluation(
            summary_id=summary_id,
            reference_summary=request.reference_summary,
            language=request.language
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存评估失败: {str(e)}")
