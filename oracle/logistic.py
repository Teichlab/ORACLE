"""Large-sample logistic regression wrapper."""

from __future__ import annotations

import numpy as np
from scipy import sparse


class SGDLogisticClassifier:
    """Standardized SGD logistic regression with a small sklearn dependency surface."""

    def __init__(
        self,
        random_state: int = 100,
        alpha: float = 1e-5,
        max_iter: int = 1000,
        tol: float = 1e-4,
        n_jobs: int = -1,
    ):
        self.random_state = random_state
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.n_jobs = n_jobs
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.model_ = None

    def _standardize_fit(self, x: np.ndarray) -> np.ndarray:
        if sparse.issparse(x):
            self.mean_ = None
            self.scale_ = None
            return x
        x = np.asarray(x, dtype=np.float32)
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return (x - self.mean_) / self.scale_

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        if sparse.issparse(x):
            return x
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Classifier has not been fit")
        x = np.asarray(x, dtype=np.float32)
        return (x - self.mean_) / self.scale_

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SGDLogisticClassifier":
        from sklearn.linear_model import SGDClassifier

        x_scaled = self._standardize_fit(x)
        model = SGDClassifier(
            loss="log_loss",
            alpha=self.alpha,
            penalty="l2",
            class_weight="balanced",
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        model.fit(x_scaled, y)
        self.model_ = model
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Classifier has not been fit")
        x_scaled = self._standardize(x)
        scores = self.model_.decision_function(x_scaled)
        if scores.ndim == 1:
            scores = np.clip(scores, -80.0, 80.0)
            positive = 1.0 / (1.0 + np.exp(-scores))
            proba = np.column_stack([1.0 - positive, positive])
        else:
            scores = scores - np.nanmax(scores, axis=1, keepdims=True)
            exp_scores = np.exp(np.clip(scores, -80.0, 80.0))
            denom = exp_scores.sum(axis=1, keepdims=True)
            denom[denom == 0] = 1.0
            proba = exp_scores / denom
        return proba.astype(np.float32, copy=False)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)
