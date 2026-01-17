"""Base model interface for psychometric models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import pandas as pd


class BaseModel(ABC):
    """Abstract base class for psychometric models."""
    
    @abstractmethod
    def fit(self, data: pd.DataFrame, **kwargs) -> 'BaseModel':
        """
        Fit the model to data.
        
        Args:
            data: Training data
            **kwargs: Additional fitting parameters
            
        Returns:
            Self for method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Predict mastery probabilities.
        
        Args:
            data: Data to make predictions on
            
        Returns:
            DataFrame with predictions
        """
        pass
    
    @abstractmethod
    def get_parameters(self) -> Dict[str, Any]:
        """
        Get model parameters.
        
        Returns:
            Dictionary of model parameters
        """
        pass
    
    @abstractmethod
    def save(self, filepath: str) -> None:
        """
        Save model to disk.
        
        Args:
            filepath: Path to save model
        """
        pass
    
    @classmethod
    @abstractmethod
    def load(cls, filepath: str) -> 'BaseModel':
        """
        Load model from disk.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            Loaded model instance
        """
        pass
