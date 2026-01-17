"""Mastery analysis and trajectory computation."""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime


def compute_mastery_trajectories(
    data: pd.DataFrame,
    mastery_probs: pd.Series,
    user_id: Optional[int] = None,
    skill: Optional[str] = None
) -> pd.DataFrame:
    """
    Compute mastery trajectories over time.
    
    Args:
        data: DataFrame with user, skill, timestamp columns
        mastery_probs: Series of mastery probabilities (aligned with data index)
        user_id: Optional filter for specific user
        skill: Optional filter for specific skill
        
    Returns:
        DataFrame with mastery trajectories
    """
    result = data.copy()
    result['mastery_probability'] = mastery_probs
    
    if user_id is not None:
        result = result[result['userId'] == user_id]
    if skill is not None:
        result = result[result['skill'] == skill]
    
    result = result.sort_values(['userId', 'skill', 'startTime'])
    result['datetime'] = pd.to_datetime(result['startTime'], unit='s')
    
    required_cols = ['userId', 'skill', 'datetime', 'mastery_probability', 'correct', 'attemptCount']
    if 'timeTaken' in result.columns:
        required_cols.append('timeTaken')
    
    return result[required_cols]


def compute_mastery_speed(
    trajectories: pd.DataFrame,
    mastery_threshold: float = 0.8
) -> pd.DataFrame:
    """
    Compute how quickly students reach mastery.
    
    Args:
        trajectories: DataFrame with mastery trajectories
        mastery_threshold: Threshold for considering mastery achieved
        
    Returns:
        DataFrame with mastery speed metrics per user-skill
    """
    mastery_speed = []
    
    for (user_id, skill), group in trajectories.groupby(['userId', 'skill']):
        group = group.sort_values('datetime')
        
        mastered = group[group['mastery_probability'] >= mastery_threshold]
        
        if len(mastered) > 0:
            first_mastery_idx = mastered.index[0]
            first_mastery_pos = group.index.get_loc(first_mastery_idx)
            
            problems_to_mastery = first_mastery_pos + 1
            
            if 'timeTaken' in group.columns:
                time_to_mastery = group.iloc[:first_mastery_pos + 1]['timeTaken'].sum() / 3600
            else:
                first_mastery_time = group.loc[first_mastery_idx, 'datetime']
                first_attempt_time = group.iloc[0]['datetime']
                time_to_mastery = (first_mastery_time - first_attempt_time).total_seconds() / 3600
            
            mastery_speed.append({
                'userId': user_id,
                'skill': skill,
                'problems_to_mastery': problems_to_mastery,
                'time_to_mastery_hours': time_to_mastery,
                'mastery_achieved': True,
                'final_mastery': group['mastery_probability'].iloc[-1]
            })
        else:
            mastery_speed.append({
                'userId': user_id,
                'skill': skill,
                'problems_to_mastery': len(group),
                'time_to_mastery_hours': np.nan,
                'mastery_achieved': False,
                'final_mastery': group['mastery_probability'].iloc[-1]
            })
    
    return pd.DataFrame(mastery_speed)


def compute_learning_curves(
    trajectories: pd.DataFrame,
    bin_size: int = 5
) -> pd.DataFrame:
    """
    Compute learning curves (mastery vs practice amount).
    
    Args:
        trajectories: DataFrame with mastery trajectories
        bin_size: Number of problems per bin
        
    Returns:
        DataFrame with learning curve data
    """
    learning_curves = []
    
    for (user_id, skill), group in trajectories.groupby(['userId', 'skill']):
        group = group.sort_values('datetime')
        group['problem_number'] = range(1, len(group) + 1)
        group['bin'] = (group['problem_number'] - 1) // bin_size
        
        for bin_num, bin_group in group.groupby('bin'):
            learning_curves.append({
                'userId': user_id,
                'skill': skill,
                'bin': bin_num,
                'problem_range_start': bin_group['problem_number'].min(),
                'problem_range_end': bin_group['problem_number'].max(),
                'avg_mastery': bin_group['mastery_probability'].mean(),
                'avg_correctness': bin_group['correct'].mean(),
                'n_problems': len(bin_group)
            })
    
    return pd.DataFrame(learning_curves)


def identify_mastery_states(
    trajectories: pd.DataFrame,
    mastery_threshold: float = 0.8,
    unmastered_threshold: float = 0.3
) -> pd.DataFrame:
    """
    Identify mastery states (learned, unlearned, learning).
    
    Args:
        trajectories: DataFrame with mastery trajectories
        mastery_threshold: Threshold for "mastered" state
        unmastered_threshold: Threshold for "unmastered" state
        
    Returns:
        DataFrame with mastery state labels
    """
    result = trajectories.copy()
    result['mastery_state'] = 'learning'
    
    result.loc[result['mastery_probability'] >= mastery_threshold, 'mastery_state'] = 'mastered'
    result.loc[result['mastery_probability'] <= unmastered_threshold, 'mastery_state'] = 'unmastered'
    
    return result


def compute_mastery_summary(
    trajectories: pd.DataFrame,
    mastery_threshold: float = 0.8
) -> Dict:
    """
    Compute summary statistics for mastery.
    
    Args:
        trajectories: DataFrame with mastery trajectories
        mastery_threshold: Threshold for mastery
        
    Returns:
        Dictionary of summary statistics
    """
    summary = {
        'total_user_skills': trajectories.groupby(['userId', 'skill']).ngroups,
        'users_reaching_mastery': 0,
        'skills_with_mastery': set(),
        'avg_final_mastery': trajectories.groupby(['userId', 'skill'])['mastery_probability'].last().mean(),
        'mastery_by_skill': {}
    }
    
    for (user_id, skill), group in trajectories.groupby(['userId', 'skill']):
        final_mastery = group['mastery_probability'].iloc[-1]
        if final_mastery >= mastery_threshold:
            summary['users_reaching_mastery'] += 1
            summary['skills_with_mastery'].add(skill)
    
    for skill, skill_group in trajectories.groupby('skill'):
        final_masteries = skill_group.groupby('userId')['mastery_probability'].last()
        summary['mastery_by_skill'][skill] = {
            'avg_final_mastery': final_masteries.mean(),
            'pct_reaching_mastery': (final_masteries >= mastery_threshold).mean() * 100,
            'n_users': len(final_masteries)
        }
    
    summary['skills_with_mastery'] = list(summary['skills_with_mastery'])
    
    return summary
