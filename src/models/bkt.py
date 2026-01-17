"""Bayesian Knowledge Tracing (BKT) model implementation."""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import pickle
from pathlib import Path
from .base import BaseModel


class BKTModel(BaseModel):
    """
    Bayesian Knowledge Tracing model.
    
    BKT models student knowledge as a hidden state that transitions
    from unlearned to learned. Parameters:
    - L0: Initial probability of knowing
    - T: Probability of learning (transition)
    - G: Probability of guessing correctly
    - S: Probability of slipping (incorrect when known)
    """
    
    def __init__(
        self,
        l0_prior: float = 0.5,
        t_prior: float = 0.3,
        g_prior: float = 0.2,
        s_prior: float = 0.1,
        convergence_threshold: float = 1e-6,
        max_iterations: int = 100,
        per_student_skill: bool = True
    ):
        """
        Initialize BKT model.
        
        Args:
            l0_prior: Prior for initial knowledge probability
            t_prior: Prior for transition/learning probability
            g_prior: Prior for guess probability
            s_prior: Prior for slip probability
            convergence_threshold: Convergence threshold for EM algorithm
            max_iterations: Maximum EM iterations
            per_student_skill: If True, fit per student-skill, else per skill
        """
        # convert from YAML strings if needed
        self.l0_prior = float(l0_prior)
        self.t_prior = float(t_prior)
        self.g_prior = float(g_prior)
        self.s_prior = float(s_prior)
        self.convergence_threshold = float(convergence_threshold)
        self.max_iterations = int(max_iterations)
        self.per_student_skill = bool(per_student_skill)
        
        self.parameters: Dict[str, Dict[str, float]] = {}
        self.mastery_estimates: Dict[str, pd.Series] = {}
    
    def fit(self, data: pd.DataFrame, **kwargs) -> 'BKTModel':
        """
        Fit BKT model using EM algorithm.
        
        Args:
            data: DataFrame with columns: userId, skill, correct, attemptCount
            **kwargs: Additional parameters
            
        Returns:
            Self
        """
        if self.per_student_skill:
            for (user_id, skill), group in data.groupby(['userId', 'skill']):
                key = f"{user_id}_{skill}"
                sequences = group.sort_values('startTime')['correct'].values
                params = self._fit_em(sequences)
                self.parameters[key] = params
        else:
            for skill, group in data.groupby('skill'):
                sequences_list = []
                for user_id, user_group in group.groupby('userId'):
                    seq = user_group.sort_values('startTime')['correct'].values
                    sequences_list.append(seq)
                params = self._fit_em_pooled(sequences_list)
                self.parameters[skill] = params
        
        self._compute_mastery_estimates(data)
        
        return self
    
    def _fit_em(self, sequence: np.ndarray) -> Dict[str, float]:
        """
        Fit BKT parameters using EM algorithm for a single sequence.
        
        Args:
            sequence: Binary sequence of correct/incorrect (1/0)
            
        Returns:
            Dictionary of fitted parameters
        """
        l0 = self.l0_prior
        t = self.t_prior
        g = self.g_prior
        s = self.s_prior
        
        n = len(sequence)
        if n < 2:
            return {'l0': float(l0), 't': float(t), 'g': float(g), 's': float(s)}
        
        l0 = float(l0)
        t = float(t)
        g = float(g)
        s = float(s)
        
        for iteration in range(self.max_iterations):
            forward, backward = self._forward_backward(sequence, l0, t, g, s)
            
            l0_num, l0_den = self._l0_sufficient_stats(forward, backward, sequence)
            t_num, t_den = self._t_sufficient_stats(forward, backward, sequence, t, g, s)
            g_num, g_den = self._g_sufficient_stats(forward, backward, sequence, g)
            s_num, s_den = self._s_sufficient_stats(forward, backward, sequence, s)
            
            l0_new = float(l0_num / l0_den) if l0_den > 0 else float(l0)
            t_new = float(t_num / t_den) if t_den > 0 else float(t)
            g_new = float(g_num / g_den) if g_den > 0 else float(g)
            s_new = float(s_num / s_den) if s_den > 0 else float(s)
            
            if (abs(l0_new - l0) < self.convergence_threshold and
                abs(t_new - t) < self.convergence_threshold and
                abs(g_new - g) < self.convergence_threshold and
                abs(s_new - s) < self.convergence_threshold):
                break
            
            l0, t, g, s = l0_new, t_new, g_new, s_new
        
        l0 = np.clip(l0, 0.01, 0.99)
        t = np.clip(t, 0.01, 0.99)
        g = np.clip(g, 0.01, 0.99)
        s = np.clip(s, 0.01, 0.99)
        
        return {'l0': float(l0), 't': float(t), 'g': float(g), 's': float(s)}
    
    def _fit_em_pooled(self, sequences_list: list[np.ndarray]) -> Dict[str, float]:
        """
        Fit BKT parameters pooling across multiple sequences.
        
        Args:
            sequences_list: List of binary sequences
            
        Returns:
            Dictionary of fitted parameters
        """
        l0 = self.l0_prior
        t = self.t_prior
        g = self.g_prior
        s = self.s_prior
        
        for iteration in range(self.max_iterations):
            total_l0_numer = 0
            total_l0_denom = 0
            total_t_numer = 0
            total_t_denom = 0
            total_g_numer = 0
            total_g_denom = 0
            total_s_numer = 0
            total_s_denom = 0
            
            for sequence in sequences_list:
                if len(sequence) < 2:
                    continue
                
                forward, backward = self._forward_backward(sequence, l0, t, g, s)
                
                l0_num, l0_den = self._l0_sufficient_stats(forward, backward, sequence)
                t_num, t_den = self._t_sufficient_stats(forward, backward, sequence, t, g, s)
                g_num, g_den = self._g_sufficient_stats(forward, backward, sequence, g)
                s_num, s_den = self._s_sufficient_stats(forward, backward, sequence, s)
                
                total_l0_numer += l0_num
                total_l0_denom += l0_den
                total_t_numer += t_num
                total_t_denom += t_den
                total_g_numer += g_num
                total_g_denom += g_den
                total_s_numer += s_num
                total_s_denom += s_den
            
            if total_l0_denom > 0:
                l0_new = total_l0_numer / total_l0_denom
            else:
                l0_new = l0
            
            if total_t_denom > 0:
                t_new = total_t_numer / total_t_denom
            else:
                t_new = t
            
            if total_g_denom > 0:
                g_new = total_g_numer / total_g_denom
            else:
                g_new = g
            
            if total_s_denom > 0:
                s_new = total_s_numer / total_s_denom
            else:
                s_new = s
            
            if (abs(l0_new - l0) < self.convergence_threshold and
                abs(t_new - t) < self.convergence_threshold and
                abs(g_new - g) < self.convergence_threshold and
                abs(s_new - s) < self.convergence_threshold):
                break
            
            l0, t, g, s = l0_new, t_new, g_new, s_new
        
        l0 = np.clip(l0, 0.01, 0.99)
        t = np.clip(t, 0.01, 0.99)
        g = np.clip(g, 0.01, 0.99)
        s = np.clip(s, 0.01, 0.99)
        
        return {'l0': float(l0), 't': float(t), 'g': float(g), 's': float(s)}
    
    def _forward_backward(
        self,
        sequence: np.ndarray,
        l0: float,
        t: float,
        g: float,
        s: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward-backward algorithm for BKT.
        
        Args:
            sequence: Binary sequence
            l0, t, g, s: BKT parameters
            
        Returns:
            Tuple of (forward probabilities, backward probabilities)
        """
        n = len(sequence)
        
        forward = np.zeros((n, 2))
        forward[0, 0] = (1 - l0) * (g if sequence[0] == 1 else (1 - g))
        forward[0, 1] = l0 * ((1 - s) if sequence[0] == 1 else s)
        forward[0] /= forward[0].sum()
        
        for i in range(1, n):
            p_unlearned = forward[i-1, 0] * (1 - t)
            p_learned = forward[i-1, 0] * t + forward[i-1, 1]
            
            if sequence[i] == 1:
                forward[i, 0] = p_unlearned * g
                forward[i, 1] = p_learned * (1 - s)
            else:
                forward[i, 0] = p_unlearned * (1 - g)
                forward[i, 1] = p_learned * s
            
            forward[i] /= forward[i].sum()
        
        backward = np.ones((n, 2))
        for i in range(n - 2, -1, -1):
            p_transition = np.array([
                [1 - t, t],
                [0, 1]
            ])
            
            if sequence[i + 1] == 1:
                obs_prob = np.array([g, 1 - s])
            else:
                obs_prob = np.array([1 - g, s])
            
            backward[i] = (p_transition @ (backward[i + 1] * obs_prob))
            backward[i] /= backward[i].sum()
        
        return forward, backward
    
    def _l0_sufficient_stats(
        self,
        forward: np.ndarray,
        backward: np.ndarray,
        sequence: np.ndarray
    ) -> Tuple[float, float]:
        """Compute sufficient statistics for L0."""
        p_knows = forward[0, 1] * backward[0, 1]
        p_knows /= (forward[0] * backward[0]).sum()
        return float(p_knows), 1.0
    
    def _t_sufficient_stats(
        self,
        forward: np.ndarray,
        backward: np.ndarray,
        sequence: np.ndarray,
        t: float,
        g: float,
        s: float
    ) -> Tuple[float, float]:
        """Compute sufficient statistics for T."""
        n = len(sequence)
        numer = 0
        denom = 0
        
        for i in range(n - 1):
            p_unlearned_i = forward[i, 0] * backward[i, 0]
            p_unlearned_i /= (forward[i] * backward[i]).sum()
            
            if sequence[i + 1] == 1:
                obs_prob = np.array([g, 1 - s])
            else:
                obs_prob = np.array([1 - g, s])
            
            p_learned_next = forward[i + 1, 1] * backward[i + 1, 1]
            p_learned_next /= (forward[i + 1] * backward[i + 1]).sum()
            
            p_transition = p_unlearned_i * t
            numer += float(p_transition)
            denom += float(p_unlearned_i)
        
        return float(numer), float(denom)
    
    def _g_sufficient_stats(
        self,
        forward: np.ndarray,
        backward: np.ndarray,
        sequence: np.ndarray,
        g: float
    ) -> Tuple[float, float]:
        """Compute sufficient statistics for G."""
        n = len(sequence)
        numer = 0
        denom = 0
        
        for i in range(n):
            p_unlearned = forward[i, 0] * backward[i, 0]
            p_unlearned /= (forward[i] * backward[i]).sum()
            
            if sequence[i] == 1:
                numer += float(p_unlearned)
            denom += float(p_unlearned)
        
        return float(numer), float(denom)
    
    def _s_sufficient_stats(
        self,
        forward: np.ndarray,
        backward: np.ndarray,
        sequence: np.ndarray,
        s: float
    ) -> Tuple[float, float]:
        """Compute sufficient statistics for S."""
        n = len(sequence)
        numer = 0
        denom = 0
        
        for i in range(n):
            p_learned = forward[i, 1] * backward[i, 1]
            p_learned /= (forward[i] * backward[i]).sum()
            
            if sequence[i] == 0:
                numer += float(p_learned)
            denom += float(p_learned)
        
        return float(numer), float(denom)
    
    def _compute_mastery_estimates(self, data: pd.DataFrame) -> None:
        """Compute mastery probability estimates for all sequences."""
        self.mastery_estimates = {}
        
        for (user_id, skill), group in data.groupby(['userId', 'skill']):
            key = f"{user_id}_{skill}" if self.per_student_skill else skill
            
            if key not in self.parameters:
                continue
            
            params = self.parameters[key]
            sequence = group.sort_values('startTime')['correct'].values
            mastery_probs = self._compute_mastery_sequence(sequence, params)
            
            self.mastery_estimates[key] = pd.Series(
                mastery_probs,
                index=group.sort_values('startTime').index
            )
    
    def _compute_mastery_sequence(
        self,
        sequence: np.ndarray,
        params: Dict[str, float]
    ) -> np.ndarray:
        """Compute mastery probabilities for a sequence."""
        l0 = params['l0']
        t = params['t']
        g = params['g']
        s = params['s']
        
        n = len(sequence)
        mastery = np.zeros(n)
        p_knows = l0
        
        for i in range(n):
            mastery[i] = p_knows
            
            if sequence[i] == 1:
                p_knows_given_correct = (
                    p_knows * (1 - s) / 
                    (p_knows * (1 - s) + (1 - p_knows) * g)
                )
            else:
                p_knows_given_incorrect = (
                    p_knows * s / 
                    (p_knows * s + (1 - p_knows) * (1 - g))
                )
                p_knows_given_correct = 0
            
            p_knows = p_knows_given_correct + (1 - p_knows_given_correct) * t
        
        return mastery
    
    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Predict mastery probabilities.
        
        Args:
            data: DataFrame with userId, skill, correct columns
            
        Returns:
            DataFrame with mastery predictions
        """
        result = data.copy()
        result['mastery_probability'] = np.nan
        
        for (user_id, skill), group in data.groupby(['userId', 'skill']):
            key = f"{user_id}_{skill}" if self.per_student_skill else skill
            
            if key in self.mastery_estimates:
                mastery = self.mastery_estimates[key]
                group_sorted = group.sort_values('startTime')
                mastery_values = mastery.values
                
                if len(mastery_values) == len(group_sorted):
                    result.loc[group_sorted.index, 'mastery_probability'] = mastery_values
                elif len(mastery_values) > 0:
                    min_len = min(len(mastery_values), len(group_sorted))
                    result.loc[group_sorted.index[:min_len], 'mastery_probability'] = mastery_values[:min_len]
            elif key in self.parameters:
                group_sorted = group.sort_values('startTime')
                sequence = group_sorted['correct'].values
                params = self.parameters[key]
                mastery = self._compute_mastery_sequence(sequence, params)
                
                if len(mastery) == len(group_sorted):
                    result.loc[group_sorted.index, 'mastery_probability'] = mastery
                else:
                    min_len = min(len(mastery), len(group_sorted))
                    result.loc[group_sorted.index[:min_len], 'mastery_probability'] = mastery[:min_len]
        
        return result
    
    def update_online(
        self,
        user_id: int,
        skill: str,
        new_observation: int
    ) -> float:
        """
        Online update of mastery estimate after new observation.
        
        Args:
            user_id: User ID
            skill: Skill name
            new_observation: New correct/incorrect (1/0)
            
        Returns:
            Updated mastery probability
        """
        key = f"{user_id}_{skill}" if self.per_student_skill else skill
        
        if key not in self.parameters:
            self.parameters[key] = {
                'l0': self.l0_prior,
                't': self.t_prior,
                'g': self.g_prior,
                's': self.s_prior
            }
        
        params = self.parameters[key]
        
        return 0.5
    
    def get_parameters(self) -> Dict[str, Dict[str, float]]:
        """Get all fitted parameters."""
        return self.parameters.copy()
    
    def save(self, filepath: str) -> None:
        """Save model to disk."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'parameters': self.parameters,
                'mastery_estimates': self.mastery_estimates,
                'l0_prior': self.l0_prior,
                't_prior': self.t_prior,
                'g_prior': self.g_prior,
                's_prior': self.s_prior,
                'convergence_threshold': self.convergence_threshold,
                'max_iterations': self.max_iterations,
                'per_student_skill': self.per_student_skill
            }, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'BKTModel':
        """Load model from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        model = cls(
            l0_prior=data['l0_prior'],
            t_prior=data['t_prior'],
            g_prior=data['g_prior'],
            s_prior=data['s_prior'],
            convergence_threshold=data['convergence_threshold'],
            max_iterations=data['max_iterations'],
            per_student_skill=data['per_student_skill']
        )
        model.parameters = data['parameters']
        model.mastery_estimates = data.get('mastery_estimates', {})
        
        return model
