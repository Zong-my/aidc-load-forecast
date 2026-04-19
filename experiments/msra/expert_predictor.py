"""
Module C: Regime-Conditioned Expert Predictors.

Each regime has a dedicated lightweight forecasting expert
(CausalConv1d + GRU + Linear). Experts are specialized for
the dynamics within their regime during Phase 1 pretraining,
then jointly fine-tuned in Phase 3.

General-purpose: K experts, configurable architecture.
"""

import torch
import torch.nn as nn


class RegimeExpert(nn.Module):
    """Single regime expert: CausalConv1d → GRU → Linear head.

    Produces multi-step quantile predictions for one regime.
    """

    def __init__(self, input_dim, hidden_dim=64, gru_layers=2,
                 conv_kernel=3, horizon=16, n_quantiles=3,
                 dropout=0.1):
        super().__init__()
        self.horizon = horizon
        self.n_quantiles = n_quantiles

        # Causal convolution: left-padded so output length = input length
        self.causal_pad = conv_kernel - 1
        self.conv = nn.Conv1d(input_dim, hidden_dim, conv_kernel)
        self.conv_act = nn.GELU()
        self.conv_norm = nn.LayerNorm(hidden_dim)

        # GRU for temporal dependencies
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        # Output head: last hidden state → horizon × n_quantiles
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, horizon * n_quantiles)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            (batch, horizon, n_quantiles)
        """
        # Conv1d expects (batch, channels, seq_len)
        h = x.transpose(1, 2)
        # Causal padding: pad left only
        h = nn.functional.pad(h, (self.causal_pad, 0))
        h = self.conv_act(self.conv(h))
        # Back to (batch, seq_len, hidden)
        h = h.transpose(1, 2)
        h = self.conv_norm(h)

        # GRU
        h, _ = self.gru(h)

        # Use last hidden state
        h = self.dropout(h[:, -1, :])
        out = self.head(h)

        return out.view(-1, self.horizon, self.n_quantiles)


class ExpertEnsemble(nn.Module):
    """K experts, one per regime. Manages parallel execution."""

    def __init__(self, n_regimes, input_dim, hidden_dim=64, gru_layers=2,
                 conv_kernel=3, horizon=16, n_quantiles=3, dropout=0.1):
        super().__init__()
        self.n_regimes = n_regimes
        self.horizon = horizon
        self.n_quantiles = n_quantiles

        self.experts = nn.ModuleList([
            RegimeExpert(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                gru_layers=gru_layers,
                conv_kernel=conv_kernel,
                horizon=horizon,
                n_quantiles=n_quantiles,
                dropout=dropout,
            )
            for _ in range(n_regimes)
        ])

    def forward(self, x):
        """Run all experts in parallel.

        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            (batch, K, horizon, n_quantiles)
        """
        preds = [expert(x) for expert in self.experts]
        return torch.stack(preds, dim=1)

    def forward_expert(self, k, x):
        """Run single expert k.

        Args:
            k: regime index
            x: (batch, seq_len, input_dim)

        Returns:
            (batch, horizon, n_quantiles)
        """
        return self.experts[k](x)
