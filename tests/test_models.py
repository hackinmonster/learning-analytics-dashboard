"""Tests for BKT and P(J) models."""

import pytest
import pandas as pd
import numpy as np
from src.models.bkt import BKTModel
from src.models.pj import PJModel


def test_bkt_model_fit():
    """Test BKT model fitting."""
    # Create sample sequence data
    data = {
        'userId': [1, 1, 1, 1, 1],
        'skill': ['skill1', 'skill1', 'skill1', 'skill1', 'skill1'],
        'correct': [0, 0, 1, 1, 1],
        'startTime': [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
        'attemptCount': [1, 2, 3, 4, 5]
    }
    
    df = pd.DataFrame(data)
    model = BKTModel(per_student_skill=True)
    model.fit(df)
    
    assert len(model.parameters) > 0
    assert 'l0' in list(model.parameters.values())[0]


def test_bkt_model_predict():
    """Test BKT model prediction."""
    data = {
        'userId': [1, 1],
        'skill': ['skill1', 'skill1'],
        'correct': [0, 1],
        'startTime': [1000.0, 2000.0],
        'attemptCount': [1, 2]
    }
    
    df = pd.DataFrame(data)
    model = BKTModel(per_student_skill=True)
    model.fit(df)
    
    predictions = model.predict(df)
    assert 'mastery_probability' in predictions.columns
    assert predictions['mastery_probability'].notna().all()


def test_pj_model_fit():
    """Test P(J) model fitting."""
    data = {
        'skill': ['skill1', 'skill1', 'skill1', 'skill2', 'skill2'],
        'correct': [0, 1, 1, 0, 1],
        'attemptCount': [1, 2, 3, 1, 2]
    }
    
    df = pd.DataFrame(data)
    model = PJModel()
    model.fit(df)
    
    assert len(model.parameters) > 0


def test_pj_model_predict():
    """Test P(J) model prediction."""
    data = {
        'skill': ['skill1', 'skill1'],
        'correct': [0, 1],
        'attemptCount': [1, 2]
    }
    
    df = pd.DataFrame(data)
    model = PJModel()
    model.fit(df)
    
    predictions = model.predict(df)
    assert 'mastery_probability' in predictions.columns
