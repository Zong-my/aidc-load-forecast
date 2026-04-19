"""
MSRAForecaster: Top-level composite model.

Combines Module A (RegimeIdentifier, offline), Module B (TransitionPredictor),
Module C (ExpertEnsemble), and Module D (PhysicsConstraints + MixtureOutput)
into a single forward pass.

Interface: (batch, lookback, n_features) → (batch, horizon, n_quantiles)
"""

import torch
import torch.nn as nn
import numpy as np

from .transition_predictor import MarkovTransitionPredictor
from .expert_predictor import ExpertEnsemble
from .physics_constraints import PhysicsConstraintLayer, MixtureOutput


class MSRAForecaster(nn.Module):
    """Multi-Scale Regime-Aware Forecaster.

    Composed of:
      A: RegimeIdentifier (offline sklearn GMM, not nn.Module)
      B: MarkovTransitionPredictor (learned)
      C: ExpertEnsemble (K regime-conditioned experts)
      D: PhysicsConstraintLayer + MixtureOutput
    """

    def __init__(self, regime_identifier, transition_predictor,
                 expert_ensemble, physics_layer, mixture_output,
                 regime_col_indices, norm_params, horizon=16):
        """
        Args:
            regime_identifier: fitted RegimeIdentifier instance
            transition_predictor: MarkovTransitionPredictor module
            expert_ensemble: ExpertEnsemble module
            physics_layer: PhysicsConstraintLayer module
            mixture_output: MixtureOutput module
            regime_col_indices: list of int, column indices in input features
                                that correspond to regime_cols for Module A
            norm_params: dict with 'mean' and 'std' arrays for denormalization
            horizon: default prediction horizon
        """
        super().__init__()
        self.regime_identifier = regime_identifier  # not nn.Module
        self.transition_predictor = transition_predictor
        self.expert_ensemble = expert_ensemble
        self.physics_layer = physics_layer
        self.mixture_output = mixture_output

        self.regime_col_indices = regime_col_indices
        self.norm_params = norm_params
        self.default_horizon = horizon

    def forward(self, x, horizon=None):
        """Full forward pass.

        1. Extract regime features from last timestep → Module A (CPU)
        2. Predict future regime weights → Module B
        3. Run all experts → Module C
        4. Weighted mixture + constraints → Module D

        Args:
            x: (batch, lookback, n_features) normalized input
            horizon: override default horizon (must match expert's horizon)

        Returns:
            pred: (batch, horizon, n_quantiles) normalized predictions
        """
        if horizon is None:
            horizon = self.default_horizon

        batch = x.shape[0]
        device = x.device

        # ── Module A: Regime identification (CPU) ──
        # Extract regime features from last timestep
        regime_feats = x[:, -1, self.regime_col_indices]  # (batch, d_regime)

        # Denormalize regime features for GMM (which was fit on original scale)
        regime_feats_np = regime_feats.detach().cpu().numpy()
        regime_feats_denorm = self._denorm_regime_feats(regime_feats_np)

        # Get soft regime probabilities
        gamma_t = self.regime_identifier.predict_soft(regime_feats_denorm)
        gamma_t = torch.from_numpy(gamma_t).float().to(device)  # (batch, K)

        # ── Module B: Transition prediction ──
        pi = self.transition_predictor(x, gamma_t, horizon)  # (batch, horizon, K)

        # ── Module C: Expert predictions ──
        expert_preds = self.expert_ensemble(x)  # (batch, K, horizon, n_quantiles)

        # ── Module D: Mixture + constraints ──
        pred = self.mixture_output(expert_preds, pi)  # (batch, horizon, n_quantiles)

        return pred

    def forward_with_details(self, x, horizon=None):
        """Forward pass returning intermediate results for analysis.

        Returns:
            dict with keys: pred, gamma_t, pi, expert_preds, pred_constrained
        """
        if horizon is None:
            horizon = self.default_horizon

        device = x.device
        regime_feats = x[:, -1, self.regime_col_indices]
        regime_feats_np = regime_feats.detach().cpu().numpy()
        regime_feats_denorm = self._denorm_regime_feats(regime_feats_np)

        gamma_t = self.regime_identifier.predict_soft(regime_feats_denorm)
        gamma_t = torch.from_numpy(gamma_t).float().to(device)

        pi = self.transition_predictor(x, gamma_t, horizon)
        expert_preds = self.expert_ensemble(x)
        pred = self.mixture_output(expert_preds, pi)

        # Denormalize for physics constraints
        p_mean = self.norm_params["target_mean"]
        p_std = self.norm_params["target_std"]
        pred_kw = pred * p_std + p_mean
        pred_constrained = self.physics_layer.apply_hard_constraints(pred_kw)
        # Re-normalize
        pred_constrained_norm = (pred_constrained - p_mean) / p_std

        return {
            "pred": pred,
            "pred_constrained": pred_constrained_norm,
            "gamma_t": gamma_t,
            "pi": pi,
            "expert_preds": expert_preds,
        }

    def compute_physics_penalty(self, pred):
        """Compute physics constraint penalty on normalized predictions.

        Args:
            pred: (batch, horizon, n_quantiles) normalized

        Returns:
            Scalar penalty
        """
        p_mean = self.norm_params["target_mean"]
        p_std = self.norm_params["target_std"]
        pred_kw = pred * p_std + p_mean
        return self.physics_layer.compute_penalty(pred_kw)

    def _denorm_regime_feats(self, feats_np):
        """Denormalize regime features from model input space to original scale.

        Args:
            feats_np: (batch, d_regime) normalized

        Returns:
            (batch, d_regime) original scale
        """
        means = np.array([self.norm_params["feature_means"][i]
                          for i in self.regime_col_indices])
        stds = np.array([self.norm_params["feature_stds"][i]
                         for i in self.regime_col_indices])
        return feats_np * stds + means
