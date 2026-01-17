"""Learning-aware feature engineering."""

import pandas as pd
import numpy as np
from typing import Optional


def create_attempt_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create attempt-level features.
    
    Args:
        df: DataFrame with action records
        
    Returns:
        DataFrame with attempt-level features added
    """
    df = df.copy()
    
    df['time_per_attempt'] = df['timeTaken'] / df['attemptCount']
    df['log_time_taken'] = np.log1p(df['timeTaken'])
    
    df['hint_utilization'] = df['hintCount'] / (df['hintTotal'] + 1e-6)
    df['used_all_hints'] = (df['hintCount'] == df['hintTotal']).astype(int)
    df['hint_intensity'] = df['hintCount'] / (df['attemptCount'] + 1e-6)
    
    df['is_first_attempt'] = (df['attemptCount'] == 1).astype(int)
    df['is_final_attempt'] = (df.groupby(['userId', 'problemId'])['attemptCount'].transform('max') == df['attemptCount']).astype(int)
    
    df['scaffold_used'] = df['scaffold'].astype(int)
    
    return df


def create_problem_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create problem-level aggregated features.
    
    Args:
        df: DataFrame with action records
        
    Returns:
        DataFrame with problem-level features added
    """
    df = df.copy()
    
    problem_stats = df.groupby(['userId', 'problemId']).agg({
        'attemptCount': 'max',
        'correct': 'max',
        'hintCount': 'max',
        'hintTotal': 'first',
        'timeTaken': 'sum',
        'scaffold': 'first',
        'problemType': 'first',
        'skill': 'first'
    }).reset_index()
    
    problem_stats.columns = [
        'userId', 'problemId', 'total_attempts', 'final_correct',
        'total_hints_used', 'hints_available', 'total_time',
        'is_scaffolded', 'problemType', 'skill'
    ]
    
    problem_stats['hint_usage_rate'] = problem_stats['total_hints_used'] / (problem_stats['hints_available'] + 1e-6)
    problem_stats['avg_time_per_attempt'] = problem_stats['total_time'] / problem_stats['total_attempts']
    problem_stats['struggled'] = ((problem_stats['total_attempts'] > 3) & (problem_stats['final_correct'] == 0)).astype(int)
    problem_stats['mastered_quickly'] = ((problem_stats['total_attempts'] == 1) & (problem_stats['final_correct'] == 1)).astype(int)
    
    df = df.merge(
        problem_stats[['userId', 'problemId', 'total_attempts', 'total_time',
                       'hint_usage_rate', 'struggled', 'mastered_quickly']],
        on=['userId', 'problemId'],
        how='left'
    )
    
    return df


def create_sequence_features(df: pd.DataFrame, window_size: int = 10) -> pd.DataFrame:
    """
    Create sequence-level features using rolling windows.
    
    Args:
        df: DataFrame sorted by user, skill, time
        window_size: Size of rolling window
        
    Returns:
        DataFrame with sequence features added
    """
    df = df.copy()
    df = df.sort_values(['userId', 'skill', 'startTime'])
    
    for col in ['correct', 'timeTaken', 'hintCount', 'attemptCount']:
        df[f'{col}_rolling_mean'] = (
            df.groupby(['userId', 'skill'])[col]
            .transform(lambda x: x.rolling(window=window_size, min_periods=1).mean())
        )
        
        df[f'{col}_rolling_std'] = (
            df.groupby(['userId', 'skill'])[col]
            .transform(lambda x: x.rolling(window=window_size, min_periods=1).std().fillna(0))
        )
    
    df['cumulative_correct'] = (
        df.groupby(['userId', 'skill'])['correct']
        .transform(lambda x: x.cumsum())
    )
    df['cumulative_attempts'] = (
        df.groupby(['userId', 'skill'])['correct']
        .transform('cumcount') + 1
    )
    df['running_accuracy'] = df['cumulative_correct'] / df['cumulative_attempts']
    
    df['recent_correct'] = (
        df.groupby(['userId', 'skill'])['correct']
        .transform(lambda x: x.rolling(window=5, min_periods=1).sum())
    )
    
    return df


def create_temporal_features(df: pd.DataFrame, session_hours: int = 24) -> pd.DataFrame:
    """
    Create temporal features for session detection and time-based patterns.
    
    Args:
        df: DataFrame with timestamps
        session_hours: Hours gap to define new session
        
    Returns:
        DataFrame with temporal features added
    """
    df = df.copy()
    
    df['datetime'] = pd.to_datetime(df['startTime'], unit='s')
    df = df.sort_values(['userId', 'startTime'])
    
    df['time_since_last'] = (
        df.groupby('userId')['startTime']
        .diff()
        .fillna(0)
    )
    
    session_gap = session_hours * 3600
    df['new_session'] = (
        (df['time_since_last'] > session_gap) | 
        (df.groupby('userId')['userId'].transform(lambda x: x.index == x.index[0]))
    ).astype(int)
    
    df['session_id'] = df.groupby('userId')['new_session'].cumsum()
    
    df['hour_of_day'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    df['days_since_start'] = (
        (df['datetime'] - df.groupby('userId')['datetime'].transform('min'))
        .dt.total_seconds() / 86400
    )
    
    return df


def create_skill_transition_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features related to skill transitions.
    
    Args:
        df: DataFrame sorted by user, time
        
    Returns:
        DataFrame with skill transition features
    """
    df = df.copy()
    df = df.sort_values(['userId', 'startTime'])
    
    df['previous_skill'] = df.groupby('userId')['skill'].shift(1)
    df['skill_changed'] = (df['skill'] != df['previous_skill']).astype(int)
    
    df['skill_sequence_pos'] = (
        df.groupby(['userId', 'skill'])
        .cumcount() + 1
    )
    
    df['previous_skill_correct'] = df.groupby('userId')['correct'].shift(1)
    df['previous_skill_time'] = df.groupby('userId')['timeTaken'].shift(1)
    
    return df


def create_all_features(
    df: pd.DataFrame,
    window_size: int = 10,
    session_hours: int = 24
) -> pd.DataFrame:
    """
    Create all learning-aware features.
    
    Args:
        df: Raw DataFrame
        window_size: Window size for sequence features
        session_hours: Hours for session boundary detection
        
    Returns:
        DataFrame with all features added
    """
    df = df.copy()
    
    df = create_attempt_features(df)
    df = create_problem_features(df)
    df = create_sequence_features(df, window_size=window_size)
    df = create_temporal_features(df, session_hours=session_hours)
    df = create_skill_transition_features(df)
    
    return df
