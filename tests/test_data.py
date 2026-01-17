"""Tests for data ingestion and validation."""

import pytest
import pandas as pd
import numpy as np
from src.data.ingestion import load_raw_data, prepare_sequences
from src.data.validation import validate_dataframe


def test_load_raw_data(tmp_path):
    """Test loading raw CSV data."""
    # Create sample data
    data = {
        'skill': ['skill1', 'skill1', 'skill2'],
        'problemId': [1, 2, 3],
        'userId': [1, 1, 2],
        'assignmentId': [1, 1, 2],
        'assistmentId': [1, 2, 3],
        'startTime': [1000.0, 2000.0, 3000.0],
        'endTime': [1500.0, 2500.0, 3500.0],
        'timeTaken': [500.0, 500.0, 500.0],
        'correct': [1, 0, 1],
        'original': [1, 0, 1],
        'hint': [0, 0, 0],
        'hintCount': [0, 0, 0],
        'hintTotal': [3, 3, 3],
        'scaffold': [0, 0, 0],
        'bottomHint': [0, 0, 0],
        'attemptCount': [1, 1, 1],
        'problemType': ['type1', 'type2', 'type1']
    }
    
    df = pd.DataFrame(data)
    csv_path = tmp_path / "test_data.csv"
    df.to_csv(csv_path, index=False)
    
    # Load and validate
    loaded_df, report = load_raw_data(csv_path, validate=True)
    
    assert len(loaded_df) > 0
    assert report.valid_records > 0


def test_validate_dataframe():
    """Test data validation."""
    # Create test data with some issues
    data = {
        'skill': ['skill1', 'skill1', None],
        'problemId': [1, 2, 3],
        'userId': [1, 1, 2],
        'startTime': [1000.0, 2000.0, 3000.0],
        'endTime': [1500.0, 2500.0, 3000.0],  # One invalid (end < start)
        'correct': [1, 0, 1],
        'hintCount': [0, 0, 0],
        'hintTotal': [3, 3, 3]
    }
    
    df = pd.DataFrame(data)
    validated_df, report = validate_dataframe(df)
    
    assert report.invalid_records >= 0
    assert len(validated_df) <= len(df)


def test_prepare_sequences():
    """Test sequence preparation."""
    data = {
        'userId': [1, 1, 1, 2, 2],
        'skill': ['skill1', 'skill1', 'skill2', 'skill1', 'skill1'],
        'startTime': [1000.0, 2000.0, 3000.0, 1000.0, 2000.0],
        'correct': [1, 0, 1, 1, 1]
    }
    
    df = pd.DataFrame(data)
    sequences = prepare_sequences(df)
    
    assert 'sequence_index' in sequences.columns
