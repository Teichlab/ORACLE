"""Small nearest-centroid classifier used for smoke-test artifacts."""

from __future__ import annotations

import numpy as np


class CentroidClassifier:
    """Nearest-centroid classifier with softmax probabilities over distances."""

    def __init__(self, temperature: float | None = None):
        self.temperature = temperature
        self.classes_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None
        self.class_counts_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "CentroidClassifier":
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y)
        classes, inverse = np.unique(y, return_inverse=True)
        centroids = []
        counts = []
        for i, _class in enumerate(classes):
            mask = inverse == i
            centroids.append(x[mask].mean(axis=0))
            counts.append(int(mask.sum()))
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        self.classes_ = classes
        self.centroids_ = np.vstack(centroids).astype(np.float32)
        self.class_counts_ = np.asarray(counts, dtype=np.int64)
        self.scale_ = scale.astype(np.float32)
        if self.temperature is None:
            d = self._distance(x[: min(len(x), 5000)])
            nearest = d.min(axis=1)
            temp = float(np.nanmedian(nearest))
            self.temperature = temp if np.isfinite(temp) and temp > 0 else 1.0
        return self

    def _distance(self, x: np.ndarray) -> np.ndarray:
        if self.centroids_ is None or self.scale_ is None:
            raise RuntimeError("Classifier has not been fit")
        x = np.asarray(x, dtype=np.float32)
        x_scaled = x / self.scale_
        c_scaled = self.centroids_ / self.scale_
        x_norm = (x_scaled * x_scaled).sum(axis=1, keepdims=True)
        c_norm = (c_scaled * c_scaled).sum(axis=1)
        distances = x_norm + c_norm - 2.0 * x_scaled @ c_scaled.T
        return np.maximum(distances, 0.0)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Classifier has not been fit")
        distances = self._distance(x)
        logits = -distances / float(self.temperature or 1.0)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(x)
        return np.argmax(proba, axis=1)

