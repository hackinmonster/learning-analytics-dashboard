"""Pydantic models for API requests and responses."""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


class MasteryResponse(BaseModel):
    """Response model for mastery queries."""
    user_id: int
    skill: str
    mastery_probability: float = Field(..., ge=0, le=1)
    timestamp: Optional[datetime] = None


class MasteryBatchRequest(BaseModel):
    """Request model for batch mastery queries."""
    queries: List[Dict[str, Any]] = Field(..., description="List of {userId, skill} pairs")


class DifficultyResponse(BaseModel):
    """Response model for difficulty queries."""
    problem_id: int
    difficulty_score: float
    difficulty_normalized: float = Field(..., ge=0, le=1)
    avg_correctness: float
    n_attempts: int


class DifficultyMatchingResponse(BaseModel):
    """Response model for difficulty matching."""
    user_id: int
    current_mastery: float
    recommended_difficulty_range: Dict[str, float]
    optimal_zone_percentage: float


class LearningGainsResponse(BaseModel):
    """Response model for learning gains."""
    overall_improvement: Dict[str, float]
    improvement_by_skill: Dict[str, Dict[str, float]]
    n_users: int
    n_skills: int


class EngagementResponse(BaseModel):
    """Response model for engagement metrics."""
    user_id: int
    disengagement_rate: float
    session_quality: Optional[float] = None
    risk_factors: List[str]
    at_risk: bool
