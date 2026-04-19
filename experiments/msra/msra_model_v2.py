"""
MSRAv2: Regime-Aware Forecaster with embedded regime conditioning.

Instead of separate expert models, uses a SINGLE model that receives
regime state as additional conditioning input. The regime transition
predictor supplies future regime weights, which modulate the prediction
at each future step via FiLM conditioning.

This avoids the expert data-sparsity problem while still leveraging
regime awareness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation.

    Transforms hidden features h using condition c:
      h_out = gamma(c) * h + beta(c)
    """

    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        self.gamma_net = nn.Linear(cond_dim, hidden_dim)
        self.beta_net = nn.Linear(cond_dim, hidden_dim)

        # Initialize near identity: gamma=1, beta=0
        nn.init.ones_(self.gamma_net.weight.data[:, :1])
        nn.init.zeros_(self.gamma_net.weight.data[:, 1:])
        nn.init.ones_(self.gamma_net.bias.data)
        nn.init.zeros_(self.beta_net.weight.data)
        nn.init.zeros_(self.beta_net.bias.data)

    def forward(self, h, cond):
        """
        Args:
            h: (batch, hidden_dim)
            cond: (batch, cond_dim)

        Returns:
            (batch, hidden_dim)
        """
        gamma = self.gamma_net(cond)
        beta = self.beta_net(cond)
        return gamma * h + beta


class RegimeAwareEncoder(nn.Module):
    """Temporal encoder with regime-conditioned output.

    Architecture: CausalConv1d → GRU → FiLM(regime) → output
    """

    def __init__(self, input_dim, hidden_dim=128, gru_layers=2,
                 conv_kernel=3, n_regimes=4, dropout=0.1):
        super().__init__()

        # Causal convolution
        self.causal_pad = conv_kernel - 1
        self.conv = nn.Conv1d(input_dim, hidden_dim, conv_kernel)
        self.conv_act = nn.GELU()
        self.conv_norm = nn.LayerNorm(hidden_dim)

        # GRU encoder
        self.gru = nn.GRU(
            hidden_dim, hidden_dim, gru_layers,
            batch_first=True, dropout=dropout if gru_layers > 1 else 0)

        # Regime conditioning via FiLM
        self.film = FiLMLayer(hidden_dim, n_regimes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, regime_cond):
        """
        Args:
            x: (batch, seq_len, input_dim)
            regime_cond: (batch, n_regimes) regime probability vector

        Returns:
            h: (batch, hidden_dim) regime-conditioned encoding
        """
        h = x.transpose(1, 2)
        h = nn.functional.pad(h, (self.causal_pad, 0))
        h = self.conv_act(self.conv(h))
        h = h.transpose(1, 2)
        h = self.conv_norm(h)

        h, _ = self.gru(h)
        h = self.dropout(h[:, -1, :])  # last hidden state

        # Regime conditioning
        h = self.film(h, regime_cond)

        return h


class MSRAv2Forecaster(nn.Module):
    """Regime-Aware Forecaster v2.

    Single model with regime conditioning instead of separate experts.
    Uses FiLM to modulate predictions based on current and future regime state.

    Forward pass:
      1. Module A: identify current regime (GMM, CPU) → γ(t)
      2. Module B: predict future regime weights → π(t+1:t+H)
      3. Encoder: process input sequence with regime conditioning
      4. Decoder: output per-step predictions conditioned on future regime
      5. Module D: apply physical constraints
    """

    def __init__(self, regime_identifier, n_features, hidden_dim=128,
                 gru_layers=2, conv_kernel=3, n_regimes=4,
                 horizon=16, n_quantiles=3, dropout=0.1,
                 regime_col_indices=None, norm_params=None,
                 p_min=0.0, p_max=50.0, max_slew_rate=None):
        super().__init__()

        self.regime_identifier = regime_identifier
        self.n_regimes = n_regimes
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.regime_col_indices = regime_col_indices or []
        self.norm_params = norm_params or {}

        # Encoder with regime conditioning
        self.encoder = RegimeAwareEncoder(
            input_dim=n_features,
            hidden_dim=hidden_dim,
            gru_layers=gru_layers,
            conv_kernel=conv_kernel,
            n_regimes=n_regimes,
            dropout=dropout,
        )

        # Transition predictor (Module B) — simplified: MLP on encoded state
        self.trans_predictor = nn.Sequential(
            nn.Linear(hidden_dim + n_regimes, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_regimes),
        )

        # Learnable base transition logits
        self.log_T_base = nn.Parameter(torch.zeros(n_regimes, n_regimes))

        # Multi-step decoder with per-step regime conditioning
        self.step_decoder = nn.GRU(
            input_size=hidden_dim + n_regimes,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.step_film = FiLMLayer(hidden_dim, n_regimes)
        self.output_head = nn.Linear(hidden_dim, n_quantiles)

        # Physical constraints
        self.register_buffer("p_min", torch.tensor(p_min, dtype=torch.float32))
        self.register_buffer("p_max", torch.tensor(p_max, dtype=torch.float32))
        if max_slew_rate is not None:
            self.register_buffer("max_slew",
                                 torch.tensor(max_slew_rate, dtype=torch.float32))
        else:
            self.max_slew = None

    def set_base_transition(self, T_numpy):
        """Initialize transition matrix from data."""
        T_safe = np.clip(T_numpy, 1e-6, 1.0)
        with torch.no_grad():
            self.log_T_base.copy_(torch.from_numpy(np.log(T_safe)).float())

    def forward(self, x, horizon=None):
        """
        Args:
            x: (batch, lookback, n_features) normalized

        Returns:
            pred: (batch, horizon, n_quantiles) normalized
        """
        if horizon is None:
            horizon = self.horizon

        batch = x.shape[0]
        device = x.device

        # Module A: current regime identification
        gamma_t = self._get_regime_probs(x)  # (batch, K)

        # Encode input with regime conditioning
        h_enc = self.encoder(x, gamma_t)  # (batch, hidden)

        # Module B: predict regime transitions
        trans_input = torch.cat([h_enc, gamma_t], dim=-1)
        trans_delta = self.trans_predictor(trans_input)  # (batch, K)

        # Generate future regime weights via recursive Markov
        pi_list = self._predict_future_regimes(gamma_t, trans_delta, horizon)
        pi = torch.stack(pi_list, dim=1)  # (batch, horizon, K)

        # Autoregressive decoder with per-step regime conditioning
        # Input to decoder: encoding replicated + regime weights at each step
        h_rep = h_enc.unsqueeze(1).expand(-1, horizon, -1)  # (batch, H, hidden)
        decoder_input = torch.cat([h_rep, pi], dim=-1)  # (batch, H, hidden+K)

        dec_out, _ = self.step_decoder(decoder_input)  # (batch, H, hidden)

        # Apply per-step FiLM conditioning
        preds = []
        for h in range(horizon):
            h_step = self.step_film(dec_out[:, h, :], pi[:, h, :])
            q = self.output_head(h_step)  # (batch, n_quantiles)
            preds.append(q)

        pred = torch.stack(preds, dim=1)  # (batch, horizon, n_quantiles)

        # Sort quantiles to prevent crossing
        pred = torch.sort(pred, dim=-1).values

        return pred

    def forward_with_details(self, x, horizon=None):
        """Forward pass returning intermediates for analysis."""
        if horizon is None:
            horizon = self.horizon

        device = x.device
        gamma_t = self._get_regime_probs(x)
        h_enc = self.encoder(x, gamma_t)

        trans_input = torch.cat([h_enc, gamma_t], dim=-1)
        trans_delta = self.trans_predictor(trans_input)
        pi_list = self._predict_future_regimes(gamma_t, trans_delta, horizon)
        pi = torch.stack(pi_list, dim=1)

        h_rep = h_enc.unsqueeze(1).expand(-1, horizon, -1)
        decoder_input = torch.cat([h_rep, pi], dim=-1)
        dec_out, _ = self.step_decoder(decoder_input)

        preds = []
        for h in range(horizon):
            h_step = self.step_film(dec_out[:, h, :], pi[:, h, :])
            q = self.output_head(h_step)
            preds.append(q)
        pred = torch.sort(torch.stack(preds, dim=1), dim=-1).values

        return {
            "pred": pred,
            "gamma_t": gamma_t,
            "pi": pi,
            "h_enc": h_enc,
        }

    def compute_physics_penalty(self, pred):
        """Compute physics constraint penalty on predictions.

        Args:
            pred: (batch, horizon, n_quantiles) NORMALIZED
        """
        t_mean = self.norm_params.get("target_mean", 0)
        t_std = self.norm_params.get("target_std", 1)
        pred_kw = pred * t_std + t_mean

        penalty = torch.tensor(0.0, device=pred.device)

        # Bound violation
        bound_viol = (torch.relu(pred_kw - self.p_max) +
                      torch.relu(self.p_min - pred_kw))
        penalty = penalty + 0.1 * bound_viol.mean()

        # Slew rate
        if self.max_slew is not None:
            diffs = torch.abs(pred_kw[:, 1:, :] - pred_kw[:, :-1, :])
            slew_viol = torch.relu(diffs - self.max_slew)
            penalty = penalty + 0.05 * slew_viol.mean()

        return penalty

    def _get_regime_probs(self, x):
        """Extract regime features and compute GMM posterior."""
        device = x.device
        regime_feats = x[:, -1, self.regime_col_indices].detach().cpu().numpy()
        means = np.array([self.norm_params["feature_means"][i]
                          for i in self.regime_col_indices])
        stds = np.array([self.norm_params["feature_stds"][i]
                         for i in self.regime_col_indices])
        regime_feats_orig = regime_feats * stds + means
        gamma = self.regime_identifier.predict_soft(regime_feats_orig)
        return torch.from_numpy(gamma).float().to(device)

    def _predict_future_regimes(self, gamma_t, trans_delta, horizon):
        """Predict future regime weights using modulated Markov."""
        # Adjusted transition matrix
        delta_logits = trans_delta.unsqueeze(1).expand(-1, self.n_regimes, -1)
        log_T = self.log_T_base.unsqueeze(0) + 0.1 * delta_logits
        T_adj = F.softmax(log_T, dim=-1)  # (batch, K, K)

        pi_list = []
        pi = gamma_t
        for h in range(horizon):
            pi = torch.bmm(pi.unsqueeze(1), T_adj).squeeze(1)
            pi_list.append(pi)

        return pi_list

    def apply_hard_constraints(self, pred_kw):
        """Apply hard physical constraints at inference (in kW scale)."""
        pred_kw = torch.clamp(pred_kw, self.p_min.item(), self.p_max.item())
        if self.max_slew is not None:
            sr = self.max_slew.item()
            for h in range(1, pred_kw.shape[1]):
                delta = pred_kw[:, h, :] - pred_kw[:, h - 1, :]
                delta = torch.clamp(delta, -sr, sr)
                pred_kw[:, h, :] = pred_kw[:, h - 1, :] + delta
            pred_kw = torch.clamp(pred_kw, self.p_min.item(), self.p_max.item())
        return pred_kw
