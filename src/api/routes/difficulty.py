"""Difficulty API routes."""

from fastapi import APIRouter, HTTPException, Depends
from typing import Optional
from ...api.models import DifficultyResponse, DifficultyMatchingResponse
from pathlib import Path
import pandas as pd
import yaml

router = APIRouter(prefix="/difficulty", tags=["difficulty"])

_difficulty_cache: Optional[pd.DataFrame] = None


def load_difficulty_data() -> pd.DataFrame:
    """Load difficulty data from CSV."""
    global _difficulty_cache
    
    if _difficulty_cache is None:
        config_path = Path(__file__).parent.parent.parent.parent / "config" / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        difficulty_path = Path(__file__).parent.parent.parent.parent / config['data']['output_dir'] / "difficulty_scores.csv"
        
        if not difficulty_path.exists():
            _difficulty_cache = pd.DataFrame()
        else:
            _difficulty_cache = pd.read_csv(difficulty_path)
            _difficulty_cache.set_index('problemId', inplace=True)
    
    return _difficulty_cache


@router.get("/{problem_id}", response_model=DifficultyResponse)
async def get_difficulty(problem_id: int):
    """
    Get difficulty estimate for a problem.
    
    Args:
        problem_id: Problem ID
        
    Returns:
        Difficulty response
    """
    difficulty_df = load_difficulty_data()
    
    if difficulty_df.empty or problem_id not in difficulty_df.index:
        raise HTTPException(status_code=404, detail="Difficulty estimate not found")
    
    row = difficulty_df.loc[problem_id]
    return DifficultyResponse(
        problem_id=int(problem_id),
        difficulty_score=float(row['difficulty_score']),
        difficulty_normalized=float(row['difficulty_normalized']),
        avg_correctness=float(row['observed_correctness']),
        n_attempts=int(row['n_attempts'])
    )


@router.get("/matching/{user_id}", response_model=DifficultyMatchingResponse)
async def get_difficulty_matching(user_id: int):
    """
    Get recommended difficulty level for a user.
    
    Args:
        user_id: User ID
        
    Returns:
        Difficulty matching response
    """
    return DifficultyMatchingResponse(
        user_id=user_id,
        current_mastery=0.5,
        recommended_difficulty_range={"min": 0.3, "max": 0.7},
        optimal_zone_percentage=0.0
    )
