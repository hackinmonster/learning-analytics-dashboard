"""Model robustness and sensitivity analysis."""

import pandas as pd
import numpy as np
from typing import Dict, List, Callable
try:
    from sklearn.model_selection import KFold
except ImportError:
    KFold = None


def cross_validate_model(
    data: pd.DataFrame,
    model_factory: Callable,
    n_folds: int = 5,
    random_state: int = 42
) -> Dict:
    """
    Perform cross-validation on model.
    
    Args:
        data: DataFrame with training data
        model_factory: Function that returns a model instance
        n_folds: Number of CV folds
        random_state: Random seed
        
    Returns:
        Dictionary of CV results
    """
    if KFold is None:
        raise ImportError("scikit-learn is required for cross-validation")
    
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    
    cv_results = {
        'fold_scores': [],
        'mean_score': None,
        'std_score': None
    }
    
    user_ids = data['userId'].unique()
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(user_ids)):
        train_users = user_ids[train_idx]
        val_users = user_ids[val_idx]
        
        train_data = data[data['userId'].isin(train_users)]
        val_data = data[data['userId'].isin(val_users)]
        
        model = model_factory()
        model.fit(train_data)
        
        predictions = model.predict(val_data)
        
        if 'mastery_probability' in predictions.columns:
            pred_binary = (predictions['mastery_probability'] > 0.5).astype(int)
            actual = val_data['correct'].values
            accuracy = (pred_binary == actual).mean()
            cv_results['fold_scores'].append(accuracy)
    
    if cv_results['fold_scores']:
        cv_results['mean_score'] = np.mean(cv_results['fold_scores'])
        cv_results['std_score'] = np.std(cv_results['fold_scores'])
    
    return cv_results


def sensitivity_analysis(
    model,
    data: pd.DataFrame,
    parameter_ranges: Dict[str, List[float]]
) -> Dict:
    """
    Perform sensitivity analysis on model parameters.
    
    Args:
        model: Model instance
        data: Test data
        parameter_ranges: Dictionary of parameter names to value ranges
        
    Returns:
        Dictionary of sensitivity results
    """
    baseline_predictions = model.predict(data)
    baseline_score = (baseline_predictions['mastery_probability'] > 0.5).astype(int)
    baseline_accuracy = (baseline_score == data['correct'].values).mean()
    
    sensitivity_results = {}
    
    for param_name, param_values in parameter_ranges.items():
        param_results = []
        
        for param_value in param_values:
            modified_model = model.__class__(**{param_name: param_value})
            modified_model.fit(data)
            
            predictions = modified_model.predict(data)
            pred_binary = (predictions['mastery_probability'] > 0.5).astype(int)
            accuracy = (pred_binary == data['correct'].values).mean()
            
            param_results.append({
                'parameter_value': param_value,
                'accuracy': accuracy,
                'accuracy_change': accuracy - baseline_accuracy
            })
        
        sensitivity_results[param_name] = param_results
    
    return {
        'baseline_accuracy': baseline_accuracy,
        'sensitivity': sensitivity_results
    }


def bootstrap_confidence_intervals(
    model,
    data: pd.DataFrame,
    n_bootstrap: int = 100,
    confidence_level: float = 0.95
) -> Dict:
    """
    Compute bootstrap confidence intervals for model metrics.
    
    Args:
        model: Model instance
        data: Test data
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level (e.g., 0.95 for 95% CI)
        
    Returns:
        Dictionary with confidence intervals
    """
    bootstrap_scores = []
    
    for _ in range(n_bootstrap):
        bootstrap_data = data.sample(n=len(data), replace=True)
        
        predictions = model.predict(bootstrap_data)
        pred_binary = (predictions['mastery_probability'] > 0.5).astype(int)
        accuracy = (pred_binary == bootstrap_data['correct'].values).mean()
        
        bootstrap_scores.append(accuracy)
    
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    return {
        'mean': np.mean(bootstrap_scores),
        'std': np.std(bootstrap_scores),
        'ci_lower': np.percentile(bootstrap_scores, lower_percentile),
        'ci_upper': np.percentile(bootstrap_scores, upper_percentile),
        'confidence_level': confidence_level
    }
