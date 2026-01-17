"""Engagement analysis and disengagement detection."""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from datetime import timedelta


def detect_disengagement(
    data: pd.DataFrame,
    pause_threshold_hours: float = 24,
    hint_abuse_threshold: float = 0.8,
    failure_threshold: int = 5
) -> pd.DataFrame:
    """
    Detect disengagement indicators.
    
    Args:
        data: DataFrame with student interaction data
        pause_threshold_hours: Hours of inactivity to flag as disengagement
        hint_abuse_threshold: Fraction of hints used to flag abuse
        failure_threshold: Consecutive failures to flag frustration
        
    Returns:
        DataFrame with disengagement flags
    """
    result = data.copy()
    result['datetime'] = pd.to_datetime(result['startTime'], unit='s')
    result = result.sort_values(['userId', 'datetime'])
    
    result['long_pause'] = False
    result['hint_abuse'] = False
    result['repeated_failures'] = False
    result['disengaged'] = False
    
    for user_id, user_data in result.groupby('userId'):
        user_data = user_data.sort_values('datetime')
        user_indices = user_data.index
        
        time_diffs = user_data['datetime'].diff()
        long_pauses = time_diffs > timedelta(hours=pause_threshold_hours)
        result.loc[user_indices[long_pauses], 'long_pause'] = True
        
        if 'hintCount' in user_data.columns and 'hintTotal' in user_data.columns:
            hint_utilization = user_data['hintCount'] / (user_data['hintTotal'] + 1e-6)
            hint_abuse = hint_utilization >= hint_abuse_threshold
            result.loc[user_indices[hint_abuse], 'hint_abuse'] = True
        
        failures = (user_data['correct'] == 0).astype(int)
        consecutive_failures = failures.groupby((failures != failures.shift()).cumsum()).cumsum()
        repeated = consecutive_failures >= failure_threshold
        result.loc[user_indices[repeated], 'repeated_failures'] = True
        
        result.loc[user_indices, 'disengaged'] = (
            result.loc[user_indices, 'long_pause'] |
            result.loc[user_indices, 'hint_abuse'] |
            result.loc[user_indices, 'repeated_failures']
        )
    
    return result


def compute_session_quality(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute session quality metrics.
    
    Args:
        data: DataFrame with session information
        
    Returns:
        DataFrame with session quality metrics
    """
    if 'session_id' not in data.columns:
        data = data.copy()
        data['datetime'] = pd.to_datetime(data['startTime'], unit='s')
        data = data.sort_values(['userId', 'datetime'])
        data['time_since_last'] = data.groupby('userId')['datetime'].diff()
        data['new_session'] = (
            (data['time_since_last'] > pd.Timedelta(hours=24)) |
            (data.groupby('userId')['userId'].transform(lambda x: x.index == x.index[0]))
        ).astype(int)
        data['session_id'] = data.groupby('userId')['new_session'].cumsum()
    
    session_metrics = []
    
    for (user_id, session_id), session_data in data.groupby(['userId', 'session_id']):
        session_metrics.append({
            'userId': user_id,
            'session_id': session_id,
            'n_problems': len(session_data),
            'avg_correctness': session_data['correct'].mean(),
            'total_time_minutes': session_data['timeTaken'].sum() / 60,
            'avg_time_per_problem': session_data['timeTaken'].mean(),
            'hint_usage_rate': (
                session_data['hintCount'].sum() / 
                (session_data['hintTotal'].sum() + 1e-6)
            ),
            'skills_practiced': session_data['skill'].nunique(),
            'session_start': session_data['datetime'].min() if 'datetime' in session_data.columns else None,
        'session_end': session_data['datetime'].max() if 'datetime' in session_data.columns else None
    })
    
    session_df = pd.DataFrame(session_metrics)
    
    session_df['quality_score'] = (
        session_df['avg_correctness'] * 0.4 +
        (1 - session_df['hint_usage_rate']) * 0.2 +
        (session_df['n_problems'] / session_df['n_problems'].max()) * 0.2 +
        (session_df['skills_practiced'] / session_df['skills_practiced'].max()) * 0.2
    )
    
    return session_df


def compute_engagement_summary(
    data: pd.DataFrame,
    disengagement_data: Optional[pd.DataFrame] = None
) -> Dict:
    """
    Compute overall engagement summary statistics.
    
    Args:
        data: DataFrame with student data
        disengagement_data: Optional DataFrame with disengagement flags
        
    Returns:
        Dictionary of engagement metrics
    """
    if disengagement_data is None:
        disengagement_data = detect_disengagement(data)
    
    summary = {
        'total_students': data['userId'].nunique(),
        'students_with_disengagement': disengagement_data.groupby('userId')['disengaged'].any().sum(),
        'pct_disengaged': (
            disengagement_data.groupby('userId')['disengaged'].any().mean() * 100
        ),
        'disengagement_reasons': {
            'long_pause': disengagement_data['long_pause'].sum(),
            'hint_abuse': disengagement_data['hint_abuse'].sum(),
            'repeated_failures': disengagement_data['repeated_failures'].sum()
        },
        'avg_session_quality': None
    }
    
    if 'session_id' in data.columns:
        session_quality = compute_session_quality(data)
        summary['avg_session_quality'] = session_quality['quality_score'].mean()
        summary['n_sessions'] = len(session_quality)
    
    return summary


def identify_at_risk_students(
    data: pd.DataFrame,
    mastery_data: Optional[pd.DataFrame] = None,
    engagement_threshold: float = 0.3
) -> pd.DataFrame:
    """
    Identify students at risk of disengagement.
    
    Args:
        data: DataFrame with student data
        mastery_data: Optional DataFrame with mastery estimates
        engagement_threshold: Threshold for low engagement
        
    Returns:
        DataFrame of at-risk students with risk factors
    """
    disengagement_data = detect_disengagement(data)
    session_quality = compute_session_quality(data)
    
    student_risk = []
    
    for user_id, user_data in data.groupby('userId'):
        user_disengagement = disengagement_data[disengagement_data['userId'] == user_id]
        user_sessions = session_quality[session_quality['userId'] == user_id]
        
        risk_factors = []
        risk_score = 0
        
        if user_data['correct'].mean() < 0.5:
            risk_factors.append('low_correctness')
            risk_score += 1
        
        if user_disengagement['disengaged'].mean() > engagement_threshold:
            risk_factors.append('high_disengagement')
            risk_score += 1
        
        if len(user_data) > 10:
            recent_correctness = user_data.tail(10)['correct'].mean()
            early_correctness = user_data.head(10)['correct'].mean()
            if recent_correctness < early_correctness - 0.1:
                risk_factors.append('declining_performance')
                risk_score += 1
        
        if len(user_sessions) > 0 and user_sessions['quality_score'].mean() < 0.5:
            risk_factors.append('low_session_quality')
            risk_score += 1
        
        if mastery_data is not None:
            user_mastery = mastery_data[mastery_data['userId'] == user_id]
            if len(user_mastery) > 0:
                final_mastery = user_mastery['mastery_probability'].iloc[-1]
                if final_mastery < 0.3:
                    risk_factors.append('low_mastery')
                    risk_score += 1
        
        student_risk.append({
            'userId': user_id,
            'risk_score': risk_score,
            'risk_factors': ', '.join(risk_factors),
            'n_risk_factors': len(risk_factors),
            'at_risk': risk_score >= 2
        })
    
    return pd.DataFrame(student_risk).sort_values('risk_score', ascending=False)
