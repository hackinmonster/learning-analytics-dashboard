"""P(J) model implementation - joint probability estimation."""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import pickle
from pathlib import Path
from .base import BaseModel


class PJModel(BaseModel):
    """
    P(J) model - estimates joint probability of performance.
    
    This is a simpler baseline model that estimates P(correct | skill, attempt_count)
    without modeling latent knowledge states.
    """
    
    def __init__(
        self,
        convergence_threshold: float = 1e-6,
        max_iterations: int = 100
    ):
        """
        Initialize P(J) model.
        
        Args:
            convergence_threshold: Convergence threshold (for future extensions)
            max_iterations: Maximum iterations (for future extensions)
        """
        self.convergence_threshold = float(convergence_threshold)
        self.max_iterations = int(max_iterations)
        
        self.parameters: Dict[str, Dict[int, float]] = {}
        self.mastery_estimates: Dict[str, pd.Series] = {}
    
    def fit(self, data: pd.DataFrame, **kwargs) -> 'PJModel':
        """
        Fit P(J) model by estimating joint probabilities.
        
        Args:
            data: DataFrame with columns: skill, correct, attemptCount
            **kwargs: Additional parameters
            
        Returns:
            Self
        """
        for skill, group in data.groupby('skill'):
            skill_params = {}
            
            for attempt_count, attempt_group in group.groupby('attemptCount'):
                p_correct = attempt_group['correct'].mean()
                skill_params[int(attempt_count)] = float(p_correct)
            
            self.parameters[skill] = skill_params
        
        self._compute_mastery_estimates(data)
        
        return self
    
    def _compute_mastery_estimates(self, data: pd.DataFrame) -> None:
        """Compute mastery probability estimates."""
        self.mastery_estimates = {}
        
        for (user_id, skill), group in data.groupby(['userId', 'skill']):
            sequence = group.sort_values('startTime')
            mastery_probs = []
            
            if skill in self.parameters:
                params = self.parameters[skill]
                
                for _, row in sequence.iterrows():
                    attempt_count = int(row['attemptCount'])
                    if attempt_count in params:
                        mastery_probs.append(params[attempt_count])
                    else:
                        if params:
                            max_attempt = max(params.keys())
                            mastery_probs.append(params[max_attempt])
                        else:
                            mastery_probs.append(0.5)
            else:
                mastery_probs = [0.5] * len(sequence)
            
            self.mastery_estimates[f"{user_id}_{skill}"] = pd.Series(
                mastery_probs,
                index=sequence.index
            )
    
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Predict mastery probabilities.
        
        Args:
            data: DataFrame with skill, attemptCount columns
            
        Returns:
            DataFrame with mastery predictions
        """
        result = data.copy()
        result['mastery_probability'] = np.nan
        
        for idx, row in data.iterrows():
            skill = row['skill']
            attempt_count = int(row['attemptCount'])
            
            if skill in self.parameters:
                params = self.parameters[skill]
                if attempt_count in params:
                    result.loc[idx, 'mastery_probability'] = params[attempt_count]
                else:
                    if params:
                        closest = min(params.keys(), key=lambda x: abs(x - attempt_count))
                        result.loc[idx, 'mastery_probability'] = params[closest]
                    else:
                        result.loc[idx, 'mastery_probability'] = 0.5
            else:
                result.loc[idx, 'mastery_probability'] = 0.5
        
        return result
    
    def get_parameters(self) -> Dict[str, Dict[int, float]]:
        """Get all fitted parameters."""
        return self.parameters.copy()
    
    def save(self, filepath: str) -> None:
        """Save model to disk."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'parameters': self.parameters,
                'mastery_estimates': self.mastery_estimates,
                'convergence_threshold': self.convergence_threshold,
                'max_iterations': self.max_iterations
            }, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'PJModel':
        """Load model from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        model = cls(
            convergence_threshold=data['convergence_threshold'],
            max_iterations=data['max_iterations']
        )
        model.parameters = data['parameters']
        model.mastery_estimates = data.get('mastery_estimates', {})
        
        return model
