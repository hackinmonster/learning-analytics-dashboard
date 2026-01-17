"""Model calibration evaluation."""

import pandas as pd
import numpy as np
from typing import Dict, Tuple


def compute_calibration(
    predictions: pd.Series,
    actuals: pd.Series,
    n_bins: int = 10
) -> Dict:
    """
    Compute calibration metrics (predicted vs actual).
    
    Args:
        predictions: Series of predicted probabilities
        actuals: Series of actual binary outcomes
        n_bins: Number of bins for calibration curve
        
    Returns:
        Dictionary of calibration metrics
    """
    valid_mask = ~(predictions.isna() | actuals.isna())
    pred_clean = predictions[valid_mask]
    actual_clean = actuals[valid_mask]
    
    if len(pred_clean) == 0:
        return {
            'calibration_error': np.nan,
            'ece': np.nan,
            'bins': []
        }
    
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(pred_clean, bin_edges[1:])
    
    calibration_data = []
    ece = 0
    
    for i in range(n_bins):
        bin_mask = bin_indices == i
        if bin_mask.sum() > 0:
            bin_pred = pred_clean[bin_mask].mean()
            bin_actual = actual_clean[bin_mask].mean()
            bin_count = bin_mask.sum()
            bin_weight = bin_count / len(pred_clean)
            
            calibration_error = abs(bin_pred - bin_actual)
            ece += calibration_error * bin_weight
            
            calibration_data.append({
                'bin': i,
                'bin_start': bin_edges[i],
                'bin_end': bin_edges[i + 1],
                'predicted': bin_pred,
                'actual': bin_actual,
                'count': bin_count,
                'calibration_error': calibration_error
            })
    
    return {
        'calibration_error': ece,
        'ece': ece,
        'bins': calibration_data,
        'rmse': np.sqrt(((pred_clean - actual_clean) ** 2).mean())
    }


def compute_brier_score(
    predictions: pd.Series,
    actuals: pd.Series
) -> float:
    """
    Compute Brier score (mean squared error for probabilities).
    
    Args:
        predictions: Series of predicted probabilities
        actuals: Series of actual binary outcomes
        
    Returns:
        Brier score
    """
    valid_mask = ~(predictions.isna() | actuals.isna())
    pred_clean = predictions[valid_mask]
    actual_clean = actuals[valid_mask]
    
    if len(pred_clean) == 0:
        return np.nan
    
    return ((pred_clean - actual_clean) ** 2).mean()


def compute_reliability_diagram_data(
    predictions: pd.Series,
    actuals: pd.Series,
    n_bins: int = 10
) -> pd.DataFrame:
    """
    Compute data for reliability diagram (calibration plot).
    
    Args:
        predictions: Series of predicted probabilities
        actuals: Series of actual binary outcomes
        n_bins: Number of bins
        
    Returns:
        DataFrame with bin data for plotting
    """
    calibration = compute_calibration(predictions, actuals, n_bins)
    return pd.DataFrame(calibration['bins'])
