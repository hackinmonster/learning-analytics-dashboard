"""Data quality validation and checks."""

import pandas as pd
from datetime import datetime
from typing import Optional
from .schemas import DataQualityReport, ActionRecord


def validate_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
    """
    Validate and clean the input DataFrame.
    
    Args:
        df: Raw input DataFrame
        
    Returns:
        Tuple of (cleaned DataFrame, quality report)
    """
    original_count = len(df)
    df = df.copy()
    
    missing_values = {}
    invalid_sequences = 0
    timestamp_errors = 0
    hint_logic_errors = 0
    
    for col in df.columns:
        missing = df[col].isna().sum()
        if missing > 0:
            missing_values[col] = int(missing)
    
    critical_cols = ['skill', 'problemId', 'userId', 'startTime', 'endTime', 'correct']
    df = df.dropna(subset=critical_cols)
    
    df['startTime'] = pd.to_numeric(df['startTime'], errors='coerce')
    df['endTime'] = pd.to_numeric(df['endTime'], errors='coerce')
    
    invalid_timestamps = df['endTime'] < df['startTime']
    timestamp_errors = int(invalid_timestamps.sum())
    df = df[~invalid_timestamps]
    
    calculated_time = df['endTime'] - df['startTime']
    df['timeTaken'] = df['timeTaken'].fillna(calculated_time)
    
    hint_inconsistencies = (
        (df['hint'] == 1) & (df['hintCount'] == 0) |
        (df['hintCount'] > df['hintTotal'])
    )
    hint_logic_errors = int(hint_inconsistencies.sum())
    
    binary_fields = ['correct', 'original', 'hint', 'scaffold', 'bottomHint']
    for field in binary_fields:
        if field in df.columns:
            df[field] = df[field].clip(0, 1).astype(int)
    
    df['attemptCount'] = df['attemptCount'].clip(lower=1).astype(int)
    
    high_attempt_count = int((df['attemptCount'] > 20).sum())
    df = df[df['attemptCount'] <= 20]
    
    df = df.sort_values(['userId', 'problemId', 'startTime'])
    sequence_issues = []
    for (user_id, problem_id), group in df.groupby(['userId', 'problemId']):
        expected_attempts = range(1, len(group) + 1)
        actual_attempts = group['attemptCount'].values
        if not all(a == e for a, e in zip(actual_attempts, expected_attempts)):
            sequence_issues.append((user_id, problem_id))
    invalid_sequences = len(sequence_issues)
    
    duplicate_cols = ['userId', 'problemId', 'attemptCount', 'startTime']
    duplicates = df.duplicated(subset=duplicate_cols, keep='first')
    duplicate_count = int(duplicates.sum())
    df = df[~duplicates]
    
    if len(df) > 0:
        start_dt = datetime.fromtimestamp(df['startTime'].min())
        end_dt = datetime.fromtimestamp(df['endTime'].max())
        date_range = (start_dt, end_dt)
    else:
        date_range = (datetime.now(), datetime.now())
    
    report = DataQualityReport(
        total_records=original_count,
        valid_records=len(df),
        invalid_records=original_count - len(df),
        missing_values=missing_values,
        duplicate_records=duplicate_count,
        invalid_sequences=invalid_sequences,
        timestamp_errors=timestamp_errors,
        hint_logic_errors=hint_logic_errors,
        unique_users=int(df['userId'].nunique()) if len(df) > 0 else 0,
        unique_skills=int(df['skill'].nunique()) if len(df) > 0 else 0,
        unique_problems=int(df['problemId'].nunique()) if len(df) > 0 else 0,
        date_range=date_range
    )
    
    return df, report


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Perform additional data quality checks.
    
    Args:
        df: DataFrame to check
        
    Returns:
        Dictionary of quality metrics
    """
    quality = {}
    
    quality['negative_times'] = int((df['timeTaken'] < 0).sum())
    quality['extreme_times'] = int((df['timeTaken'] > 3600).sum())
    
    quality['high_attempt_counts'] = int((df['attemptCount'] > 20).sum())
    
    skill_counts = df['skill'].value_counts()
    quality['skills_with_few_attempts'] = int((skill_counts < 10).sum())
    
    user_counts = df['userId'].value_counts()
    quality['users_with_few_attempts'] = int((user_counts < 5).sum())
    
    return quality
