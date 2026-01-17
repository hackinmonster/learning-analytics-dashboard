"""Evaluation API routes."""

from fastapi import APIRouter, HTTPException
from ...api.models import LearningGainsResponse, EngagementResponse

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.get("/learning-gains", response_model=LearningGainsResponse)
async def get_learning_gains():
    """
    Get aggregate learning gains metrics.
    
    Returns:
        Learning gains response
    """
    return LearningGainsResponse(
        overall_improvement={"improvement": 0.0},
        improvement_by_skill={},
        n_users=0,
        n_skills=0
    )


@router.get("/engagement/{user_id}", response_model=EngagementResponse)
async def get_engagement(user_id: int):
    """
    Get engagement metrics for a user.
    
    Args:
        user_id: User ID
        
    Returns:
        Engagement response
    """
    return EngagementResponse(
        user_id=user_id,
        disengagement_rate=0.0,
        session_quality=None,
        risk_factors=[],
        at_risk=False
    )
