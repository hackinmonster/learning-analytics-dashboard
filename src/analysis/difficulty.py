"""Difficulty matching analysis - Goldilocks effect quantification."""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional


def estimate_problem_difficulty(
    data: pd.DataFrame,
    mastery_probs: pd.Series
) -> pd.DataFrame:
    """
    Estimate problem difficulty based on performance vs mastery.
    
    Args:
        data: DataFrame with problem performance data
        mastery_probs: Series of mastery probabilities
        
    Returns:
        DataFrame with problem difficulty estimates
    """
    result = data.copy()
    result['mastery_probability'] = mastery_probs
    
    problem_stats = result.groupby('problemId').agg({
        'correct': 'mean',
        'mastery_probability': 'mean',
        'timeTaken': 'mean',
        'attemptCount': 'mean',
        'hintCount': 'mean',
        'userId': 'count'
    }).reset_index()
    
    problem_stats.columns = [
        'problemId', 'observed_correctness', 'avg_student_mastery',
        'avg_time', 'avg_attempts', 'avg_hints', 'n_attempts'
    ]
    
    problem_stats['difficulty_score'] = (
        problem_stats['avg_student_mastery'] - problem_stats['observed_correctness']
    )
    
    problem_stats['difficulty_normalized'] = (
        (problem_stats['difficulty_score'] - problem_stats['difficulty_score'].min()) /
        (problem_stats['difficulty_score'].max() - problem_stats['difficulty_score'].min() + 1e-6)
    )
    
    return problem_stats


def compute_goldilocks_effect(
    data: pd.DataFrame,
    mastery_probs: pd.Series,
    difficulty_scores: pd.Series,
    optimal_range: Tuple[float, float] = None
) -> pd.DataFrame:
    """
    Quantify Goldilocks effect - optimal challenge zone.
    
    Uses mastery probability (P(Lt)) before attempt:
    - Too hard: mastery < 0.5 (student hasn't mastered skill yet)
    - Too easy: mastery > 0.8 (student already mastered skill)
    - Optimal: 0.5 <= mastery <= 0.8
    
    Args:
        data: DataFrame with problem and student data
        mastery_probs: Series of mastery probabilities (P(Lt))
        difficulty_scores: Series of problem difficulty scores
        optimal_range: Unused (kept for compatibility)
        
    Returns:
        DataFrame with Goldilocks analysis
    """
    result = data.copy()
    result['mastery_probability'] = mastery_probs
    result['difficulty_score'] = difficulty_scores[result['problemId']].values
    
    result['challenge_zone'] = 'optimal'
    result.loc[
        result['mastery_probability'] < 0.5,
        'challenge_zone'
    ] = 'too_hard'
    result.loc[
        result['mastery_probability'] > 0.8,
        'challenge_zone'
    ] = 'too_easy'
    
    result['ability_difficulty_match'] = (
        result['mastery_probability'] - result['difficulty_score']
    )
    
    return result


def compute_optimal_challenge_metrics(
    goldilocks_data: pd.DataFrame
) -> Dict:
    """
    Compute metrics for optimal challenge zone.
    
    Args:
        goldilocks_data: DataFrame with Goldilocks analysis
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'pct_optimal': (goldilocks_data['challenge_zone'] == 'optimal').mean() * 100,
        'pct_too_easy': (goldilocks_data['challenge_zone'] == 'too_easy').mean() * 100,
        'pct_too_hard': (goldilocks_data['challenge_zone'] == 'too_hard').mean() * 100,
        'avg_ability_difficulty_match': goldilocks_data['ability_difficulty_match'].mean(),
        'performance_by_zone': {}
    }
    
    for zone in ['too_easy', 'optimal', 'too_hard']:
        zone_data = goldilocks_data[goldilocks_data['challenge_zone'] == zone]
        if len(zone_data) > 0:
            metrics['performance_by_zone'][zone] = {
                'avg_correctness': zone_data['correct'].mean(),
                'avg_time': zone_data['timeTaken'].mean(),
                'avg_attempts': zone_data['attemptCount'].mean(),
                'n_problems': len(zone_data)
            }
    
    return metrics


def recommend_difficulty_level(
    user_id: int,
    skill: str,
    current_mastery: float,
    available_problems: pd.DataFrame,
    difficulty_scores: pd.Series,
    target_zone: str = 'optimal'
) -> pd.DataFrame:
    """
    Recommend problem difficulty level for a student.
    
    Args:
        user_id: User ID
        skill: Skill name
        current_mastery: Current mastery probability
        available_problems: DataFrame of available problems
        difficulty_scores: Series of problem difficulty scores
        target_zone: Target challenge zone
        
    Returns:
        DataFrame of recommended problems
    """
    skill_problems = available_problems[available_problems['skill'] == skill].copy()
    
    if len(skill_problems) == 0:
        return pd.DataFrame()
    
    skill_problems['ability_difficulty_match'] = (
        current_mastery - difficulty_scores[skill_problems['problemId']].values
    )
    
    skill_problems['challenge_zone'] = 'optimal'
    skill_problems.loc[
        skill_problems['ability_difficulty_match'] > 0.2,
        'challenge_zone'
    ] = 'too_easy'
    skill_problems.loc[
        skill_problems['ability_difficulty_match'] < -0.2,
        'challenge_zone'
    ] = 'too_hard'
    
    recommended = skill_problems[skill_problems['challenge_zone'] == target_zone]
    recommended['optimality_score'] = np.abs(recommended['ability_difficulty_match'])
    recommended = recommended.sort_values('optimality_score')
    
    return recommended


def compute_difficulty_calibration(
    data: pd.DataFrame,
    difficulty_scores: pd.Series
) -> Dict:
    """
    Evaluate how well difficulty estimates match actual performance.
    
    Args:
        data: DataFrame with problem performance
        difficulty_scores: Series of difficulty scores
        
    Returns:
        Dictionary of calibration metrics
    """
    result = data.copy()
    result['difficulty_score'] = difficulty_scores[result['problemId']].values
    
    result['difficulty_bin'] = pd.cut(
        result['difficulty_score'],
        bins=10,
        labels=False
    )
    
    calibration = result.groupby('difficulty_bin').agg({
        'correct': 'mean',
        'difficulty_score': 'mean',
        'problemId': 'count'
    }).reset_index()
    
    calibration.columns = ['difficulty_bin', 'observed_correctness', 'avg_difficulty', 'n_problems']
    
    calibration['expected_correctness'] = 1 - calibration['avg_difficulty']
    
    calibration['calibration_error'] = (
        calibration['observed_correctness'] - calibration['expected_correctness']
    )
    
    return {
        'calibration_data': calibration.to_dict('records'),
        'mean_calibration_error': calibration['calibration_error'].abs().mean(),
        'rmse': np.sqrt((calibration['calibration_error'] ** 2).mean())
    }
