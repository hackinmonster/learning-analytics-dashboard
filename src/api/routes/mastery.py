"""Mastery API routes."""

from fastapi import APIRouter, HTTPException, Depends
from typing import Optional
from ...api.models import MasteryResponse, MasteryBatchRequest
from ...models.bkt import BKTModel
from typing import List
from pathlib import Path
import yaml

router = APIRouter(prefix="/mastery", tags=["mastery"])

_model_cache: Optional[BKTModel] = None


def get_model() -> BKTModel:
    """Dependency to get loaded model."""
    global _model_cache
    
    if _model_cache is None:
        config_path = Path(__file__).parent.parent.parent.parent / "config" / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        model_path = Path(__file__).parent.parent.parent.parent / config['data']['output_dir'] / "bkt_model.pkl"
        
        if not model_path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model not found at {model_path}. Please run the training pipeline first."
            )
        
        try:
            _model_cache = BKTModel.load(str(model_path))
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load model: {str(e)}"
            )
    
    return _model_cache


@router.get("/{user_id}/{skill}", response_model=MasteryResponse)
async def get_mastery(
    user_id: int,
    skill: str,
    model: BKTModel = Depends(get_model)
):
    """
    Get current mastery estimate for a user-skill pair.
    
    Args:
        user_id: User ID
        skill: Skill name
        model: BKT model instance
        
    Returns:
        Mastery response
    """
    try:
        key = f"{user_id}_{skill}"
        if key in model.mastery_estimates:
            mastery_series = model.mastery_estimates[key]
            if len(mastery_series) > 0:
                mastery = mastery_series.iloc[-1]
                return MasteryResponse(
                    user_id=user_id,
                    skill=skill,
                    mastery_probability=float(mastery)
                )
            else:
                raise HTTPException(status_code=404, detail="No mastery data available for this user-skill pair")
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Mastery estimate not found for user {user_id} and skill '{skill}'"
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving mastery: {str(e)}")


@router.get("/{user_id}", response_model=List[MasteryResponse])
async def get_all_mastery(
    user_id: int,
    model: BKTModel = Depends(get_model)
):
    """
    Get mastery estimates for all skills for a user.
    
    Args:
        user_id: User ID
        model: BKT model instance
        
    Returns:
        List of mastery responses
    """
    try:
        results = []
        prefix = f"{user_id}_"
        for key, mastery_series in model.mastery_estimates.items():
            if key.startswith(prefix):
                skill = key[len(prefix):]
                if len(mastery_series) > 0:
                    mastery = mastery_series.iloc[-1]
                    results.append(MasteryResponse(
                        user_id=user_id,
                        skill=skill,
                        mastery_probability=float(mastery)
                    ))
        if not results:
            raise HTTPException(
                status_code=404,
                detail=f"No mastery estimates found for user {user_id}"
            )
        return results
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving mastery: {str(e)}")


@router.post("/batch", response_model=List[MasteryResponse])
async def get_mastery_batch(
    request: MasteryBatchRequest,
    model: BKTModel = Depends(get_model)
):
    """
    Get mastery estimates for multiple user-skill pairs.
    
    Args:
        request: Batch request with queries
        model: BKT model instance
        
    Returns:
        List of mastery responses
    """
    try:
        results = []
        for query in request.queries:
            user_id = query['userId']
            skill = query['skill']
            key = f"{user_id}_{skill}"
            
            if key in model.mastery_estimates:
                mastery = model.mastery_estimates[key].iloc[-1]
                results.append(MasteryResponse(
                    user_id=user_id,
                    skill=skill,
                    mastery_probability=float(mastery)
                ))
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
