"""Learning gains and performance metrics."""

import pandas as pd
import numpy as np
from typing import Dict, Optional


def compute_learning_gains(
    data: pd.DataFrame,
    mastery_data: Optional[pd.DataFrame] = None
) -> Dict:
    """
    Compute learning gains metrics.
    
    Args:
        data: DataFrame with student performance data
        mastery_data: Optional DataFrame with mastery estimates
        
    Returns:
        Dictionary of learning gains metrics
    """
    gains = {
        'overall_improvement': None,
        'improvement_by_skill': {},
        'improvement_by_user': {}
    }
    
    if len(data) > 0:
        sorted_data = data.sort_values(['userId', 'skill', 'startTime'])
        mid_point = len(sorted_data) // 2
        
        first_half = sorted_data.iloc[:mid_point]
        second_half = sorted_data.iloc[mid_point:]
        
        gains['overall_improvement'] = {
            'first_half_correctness': first_half['correct'].mean(),
            'second_half_correctness': second_half['correct'].mean(),
            'improvement': second_half['correct'].mean() - first_half['correct'].mean()
        }
    
    for skill, skill_data in data.groupby('skill'):
        skill_sorted = skill_data.sort_values(['userId', 'startTime'])
        if len(skill_sorted) > 1:
            mid = len(skill_sorted) // 2
            first = skill_sorted.iloc[:mid]['correct'].mean()
            second = skill_sorted.iloc[mid:]['correct'].mean()
            
            gains['improvement_by_skill'][skill] = {
                'first_half': first,
                'second_half': second,
                'improvement': second - first
            }
    
    for user_id, user_data in data.groupby('userId'):
        user_sorted = user_data.sort_values('startTime')
        if len(user_sorted) > 1:
            mid = len(user_sorted) // 2
            first = user_sorted.iloc[:mid]['correct'].mean()
            second = user_sorted.iloc[mid:]['correct'].mean()
            
            gains['improvement_by_user'][user_id] = {
                'first_half': first,
                'second_half': second,
                'improvement': second - first
            }
    
    if mastery_data is not None:
        gains['mastery_gains'] = {}
        
        for (user_id, skill), group in mastery_data.groupby(['userId', 'skill']):
            if len(group) > 1:
                initial_mastery = group['mastery_probability'].iloc[0]
                final_mastery = group['mastery_probability'].iloc[-1]
                mastery_gain = final_mastery - initial_mastery
                
                gains['mastery_gains'][f"{user_id}_{skill}"] = {
                    'initial': initial_mastery,
                    'final': final_mastery,
                    'gain': mastery_gain
                }
    
    return gains


def compute_mastery_speed_metrics(
    mastery_data: pd.DataFrame,
    mastery_threshold: float = 0.8
) -> Dict:
    """
    Compute metrics related to mastery speed.
    
    Args:
        mastery_data: DataFrame with mastery trajectories
        mastery_threshold: Threshold for mastery
        
    Returns:
        Dictionary of mastery speed metrics
    """
    from ..analysis.mastery import compute_mastery_speed
    
    speed_data = compute_mastery_speed(mastery_data, mastery_threshold=mastery_threshold)
    
    metrics = {
        'avg_problems_to_mastery': speed_data[speed_data['mastery_achieved']]['problems_to_mastery'].mean(),
        'avg_time_to_mastery_hours': speed_data[speed_data['mastery_achieved']]['time_to_mastery_hours'].mean(),
        'pct_reaching_mastery': speed_data['mastery_achieved'].mean() * 100,
        'mastery_speed_by_skill': {}
    }
    
    for skill, skill_speed in speed_data.groupby('skill'):
        metrics['mastery_speed_by_skill'][skill] = {
            'avg_problems': skill_speed[skill_speed['mastery_achieved']]['problems_to_mastery'].mean(),
            'pct_mastery': skill_speed['mastery_achieved'].mean() * 100
        }
    
    return metrics


def compute_prediction_accuracy(
    predictions: pd.Series,
    actuals: pd.Series,
    threshold: float = 0.5
) -> Dict:
    """
    Compute prediction accuracy metrics.
    
    Args:
        predictions: Series of predicted probabilities
        actuals: Series of actual binary outcomes
        threshold: Threshold for binary prediction
        
    Returns:
        Dictionary of accuracy metrics
    """
    valid_mask = ~(predictions.isna() | actuals.isna())
    pred_clean = predictions[valid_mask]
    actual_clean = actuals[valid_mask]
    
    if len(pred_clean) == 0:
        return {
            'accuracy': np.nan,
            'precision': np.nan,
            'recall': np.nan,
            'f1': np.nan
        }
    
    pred_binary = (pred_clean >= threshold).astype(int)
    
    tp = ((pred_binary == 1) & (actual_clean == 1)).sum()
    fp = ((pred_binary == 1) & (actual_clean == 0)).sum()
    fn = ((pred_binary == 0) & (actual_clean == 1)).sum()
    tn = ((pred_binary == 0) & (actual_clean == 0)).sum()
    
    accuracy = (tp + tn) / len(pred_clean)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': {
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn)
        }
    }


def compute_model_comparison(
    predictions_dict: Dict[str, pd.Series],
    actuals: pd.Series
) -> pd.DataFrame:
    """
    Compare multiple models' predictions.
    
    Args:
        predictions_dict: Dictionary of model_name -> predictions Series
        actuals: Series of actual outcomes
        
    Returns:
        DataFrame with comparison metrics
    """
    comparison = []
    
    for model_name, predictions in predictions_dict.items():
        accuracy_metrics = compute_prediction_accuracy(predictions, actuals)
        
        comparison.append({
            'model': model_name,
            'accuracy': accuracy_metrics['accuracy'],
            'precision': accuracy_metrics['precision'],
            'recall': accuracy_metrics['recall'],
            'f1': accuracy_metrics['f1']
        })
    
    return pd.DataFrame(comparison)
