"""
Module B: Regime Transition Predictor.

Enhances a static Markov transition matrix with a learned
workload-feature-modulated adjustment. A small GRU processes
the recent feature trajectory and outputs logit adjustments
to the base transition probabilities.

Multi-step prediction via recursive application.
General-purpose: K regimes, configurable feature dim.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MarkovTransitionPredictor(nn.Module):
    """Workload-modulated Markov transition predictor.

    Base: T_base (K×K) from training data statistics.
    Enhancement: GRU(features) → logit adjustments δ → T_adj = softmax(log(T) + δ)
    Multi-step: π(t+h) = π(t+h-1) · T_adj(t)
    """

    def __init__(self, n_regimes=4, n_features=6, hidden_dim=32,
                 gru_layers=1, dropout=0.1):
        super().__init__()
        self.n_regimes = n_regimes
        self.K = n_regimes

        # Learnable base log-transition matrix (initialized from data)
        self.log_T_base = nn.Parameter(
            torch.zeros(n_regimes, n_regimes))

        # GRU for processing workload feature sequence
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        # Output: adjustment logits for each (i,j) in transition matrix
        self.logit_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_regimes * n_regimes),
        )

        # Scale factor for adjustments (starts small, learned)
        self.adjust_scale = nn.Parameter(torch.tensor(0.1))

    def set_base_transition(self, T_numpy):
        """Initialize base transition matrix from data statistics.

        Args:
            T_numpy: (K, K) numpy array, row-stochastic
        """
        # Store as log-probabilities (with small epsilon for stability)
        T_safe = np.clip(T_numpy, 1e-6, 1.0)
        log_T = np.log(T_safe)
        with torch.no_grad():
            self.log_T_base.copy_(torch.from_numpy(log_T).float())

    def forward(self, x, gamma_t, horizon):
        """Predict future regime probabilities.

        Args:
            x: (batch, seq_len, n_features) workload feature lookback
            gamma_t: (batch, K) current regime probabilities
            horizon: int, number of future steps

        Returns:
            pi: (batch, horizon, K) predicted regime probs at each future step
        """
        batch = x.shape[0]

        # GRU encodes workload trajectory → adjustment logits
        gru_out, _ = self.gru(x)
        h_last = gru_out[:, -1, :]  # (batch, hidden)
        delta_logits = self.logit_head(h_last)  # (batch, K*K)
        delta_logits = delta_logits.view(batch, self.K, self.K)

        # Adjusted transition matrix per sample
        # T_adj = softmax(log(T_base) + scale * delta, dim=-1)
        log_T = self.log_T_base.unsqueeze(0) + self.adjust_scale * delta_logits
        T_adj = F.softmax(log_T, dim=-1)  # (batch, K, K) row-stochastic

        # Recursive multi-step prediction
        pi_list = []
        pi = gamma_t  # (batch, K)
        for h in range(horizon):
            # pi(t+h+1) = pi(t+h) @ T_adj
            pi = torch.bmm(pi.unsqueeze(1), T_adj).squeeze(1)  # (batch, K)
            pi_list.append(pi)

        return torch.stack(pi_list, dim=1)  # (batch, horizon, K)

    def get_adjusted_T(self, x):
        """Return per-sample adjusted transition matrix (for analysis).

        Args:
            x: (batch, seq_len, n_features)

        Returns:
            T_adj: (batch, K, K)
        """
        batch = x.shape[0]
        gru_out, _ = self.gru(x)
        h_last = gru_out[:, -1, :]
        delta_logits = self.logit_head(h_last).view(batch, self.K, self.K)
        log_T = self.log_T_base.unsqueeze(0) + self.adjust_scale * delta_logits
        return F.softmax(log_T, dim=-1)
