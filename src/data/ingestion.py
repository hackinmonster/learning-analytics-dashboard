"""Data ingestion and loading module."""

import pandas as pd
from pathlib import Path
from typing import Optional
from .validation import validate_dataframe, check_data_quality
from .schemas import DataQualityReport


def load_raw_data(
    file_path: str | Path,
    n_rows: Optional[int] = None,
    validate: bool = True
) -> tuple[pd.DataFrame, Optional[DataQualityReport]]:
    """
    Load raw CSV data from file.
    
    Args:
        file_path: Path to CSV file
        n_rows: Optional limit on number of rows to load (for testing)
        validate: Whether to validate and clean the data
        
    Returns:
        Tuple of (DataFrame, optional quality report)
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_csv(file_path, nrows=n_rows)
    df = _coerce_types(df)
    
    if validate:
        df, report = validate_dataframe(df)
        return df, report
    else:
        return df, None


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce columns to appropriate types."""
    df = df.copy()
    
    int_cols = [
        'problemId', 'userId', 'assignmentId', 'assistmentId',
        'correct', 'original', 'hint', 'hintCount', 'hintTotal',
        'scaffold', 'bottomHint', 'attemptCount'
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype('Int64')
    
    float_cols = ['startTime', 'endTime', 'timeTaken']
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    str_cols = ['skill', 'problemType']
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
    
    return df


def prepare_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare data for sequence-based analysis.
    
    Sorts by user, skill, and time to create proper learning sequences.
    
    Args:
        df: Validated DataFrame
        
    Returns:
        DataFrame sorted for sequence analysis
    """
    df = df.copy()
    df = df.sort_values(['userId', 'skill', 'startTime'])
    
    df['sequence_index'] = (
        df.groupby(['userId', 'skill'])
        .cumcount() + 1
    )
    
    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Get summary statistics of the dataset.
    
    Args:
        df: DataFrame to summarize
        
    Returns:
        Dictionary of summary statistics
    """
    summary = {
        'total_records': len(df),
        'unique_users': df['userId'].nunique(),
        'unique_skills': df['skill'].nunique(),
        'unique_problems': df['problemId'].nunique(),
        'date_range': {
            'start': pd.to_datetime(df['startTime'], unit='s').min(),
            'end': pd.to_datetime(df['startTime'], unit='s').max()
        },
        'skill_distribution': df['skill'].value_counts().to_dict(),
        'problem_type_distribution': df['problemType'].value_counts().to_dict(),
        'average_attempts_per_user_skill': (
            df.groupby(['userId', 'skill']).size().mean()
        ),
        'overall_correctness_rate': df['correct'].mean(),
    }
    
    return summary
