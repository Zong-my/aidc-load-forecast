"""
Module A: Regime Identifier.

Offline GMM-based clustering with online soft posterior inference.
Identifies K operational regimes from workload state features.
General-purpose: K and feature set are configurable.
"""

import os
import pickle

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


class RegimeIdentifier:
    """Gaussian Mixture Model regime identifier.

    Fits on training data, produces soft regime probability vectors
    at inference time. Not an nn.Module — runs on CPU/numpy.
    """

    def __init__(self, n_regimes=4, covariance_type="full", n_init=5,
                 random_state=42):
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.gmm = GaussianMixture(
            n_components=n_regimes,
            covariance_type=covariance_type,
            n_init=n_init,
            random_state=random_state,
        )
        self.transition_matrix = None
        self.regime_stats = None
        self._fitted = False

    def fit(self, features):
        """Fit GMM on (N, d) feature array from training data.

        Args:
            features: np.ndarray of shape (N, d), e.g. [power, gpus, running, queue]

        Returns:
            self
        """
        X = self.scaler.fit_transform(features)
        self.gmm.fit(X)
        self._fitted = True

        # Compute regime labels and transition matrix
        labels = self.gmm.predict(X)
        self.transition_matrix = self._compute_transition_matrix(labels)
        self.regime_stats = self._compute_regime_stats(features, labels)

        return self

    def predict_soft(self, features):
        """Return soft regime probabilities (N, K).

        Args:
            features: np.ndarray of shape (N, d)

        Returns:
            np.ndarray of shape (N, K) with row sums = 1
        """
        X = self.scaler.transform(features)
        return self.gmm.predict_proba(X).astype(np.float32)

    def predict_hard(self, features):
        """Return hard regime labels (N,) via argmax.

        Args:
            features: np.ndarray of shape (N, d)

        Returns:
            np.ndarray of shape (N,) with values in [0, K-1]
        """
        X = self.scaler.transform(features)
        return self.gmm.predict(X)

    def _compute_transition_matrix(self, labels):
        """Compute (K, K) row-stochastic transition matrix from label sequence."""
        K = self.n_regimes
        counts = np.zeros((K, K), dtype=np.float64)
        for i in range(len(labels) - 1):
            counts[labels[i], labels[i + 1]] += 1

        # Row-normalize (avoid division by zero)
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-8)
        return (counts / row_sums).astype(np.float32)

    def _compute_regime_stats(self, features, labels):
        """Compute per-regime statistics for interpretability."""
        stats = {}
        for k in range(self.n_regimes):
            mask = labels == k
            if mask.sum() == 0:
                continue
            sub = features[mask]
            stats[k] = {
                "count": int(mask.sum()),
                "fraction": round(float(mask.mean()), 4),
                "mean": sub.mean(axis=0).tolist(),
                "std": sub.std(axis=0).tolist(),
            }
        return stats

    def get_transition_matrix(self):
        """Return (K, K) transition matrix."""
        return self.transition_matrix

    def get_regime_stats(self):
        """Return per-regime statistics dict."""
        return self.regime_stats

    def save(self, path):
        """Save fitted identifier to disk."""
        state = {
            "n_regimes": self.n_regimes,
            "covariance_type": self.covariance_type,
            "scaler": self.scaler,
            "gmm": self.gmm,
            "transition_matrix": self.transition_matrix,
            "regime_stats": self.regime_stats,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path):
        """Load fitted identifier from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(n_regimes=state["n_regimes"],
                  covariance_type=state["covariance_type"])
        obj.scaler = state["scaler"]
        obj.gmm = state["gmm"]
        obj.transition_matrix = state["transition_matrix"]
        obj.regime_stats = state["regime_stats"]
        obj._fitted = True
        return obj
