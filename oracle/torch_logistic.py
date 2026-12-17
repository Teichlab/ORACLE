"""GPU-capable linear softmax classifier.

This is multinomial logistic regression implemented in PyTorch. It is still a
linear classifier, but unlike sklearn's SGDClassifier it can use CUDA on GPU
nodes.
"""

from __future__ import annotations

import numpy as np


class TorchLogisticClassifier:
    """Standardized linear softmax classifier with batched torch training."""

    def __init__(
        self,
        random_state: int = 100,
        epochs: int = 40,
        batch_size: int = 16384,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
        class_weight_power: float = 1.0,
        device: str = "auto",
        cache_data_on_device: bool = True,
    ):
        self.random_state = random_state
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.class_weight_power = class_weight_power
        self.device = device
        self.cache_data_on_device = cache_data_on_device
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.weight_: np.ndarray | None = None
        self.bias_: np.ndarray | None = None
        self.n_classes_: int | None = None
        self.training_device_: str | None = None
        self.loss_history_: list[float] = []

    def _torch_device(self):
        import torch

        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _standardize_fit(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return (x - self.mean_) / self.scale_

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Classifier has not been fit")
        x = np.asarray(x, dtype=np.float32)
        return (x - self.mean_) / self.scale_

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TorchLogisticClassifier":
        import torch

        torch.manual_seed(self.random_state)
        x_scaled = self._standardize_fit(x)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(y.max()) + 1
        device = self._torch_device()
        self.training_device_ = str(device)

        if self.cache_data_on_device:
            x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32, device=device)
            y_tensor = torch.as_tensor(y, dtype=torch.long, device=device)
        else:
            x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32)
            y_tensor = torch.as_tensor(y, dtype=torch.long)
        counts = np.bincount(y, minlength=self.n_classes_).astype(np.float32)
        weights = (counts.sum() / np.maximum(counts, 1.0)) ** self.class_weight_power
        weights = weights / weights.mean()
        class_weights = torch.as_tensor(weights, dtype=torch.float32, device=device)

        model = torch.nn.Linear(x_scaled.shape[1], self.n_classes_).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
        n = x_tensor.shape[0]
        generator = torch.Generator()
        generator.manual_seed(self.random_state)

        model.train()
        for _epoch in range(self.epochs):
            perm = torch.randperm(n, generator=generator)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                if self.cache_data_on_device:
                    idx = idx.to(device)
                    xb = x_tensor[idx]
                    yb = y_tensor[idx]
                else:
                    xb = x_tensor[idx].to(device, non_blocking=True)
                    yb = y_tensor[idx].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimizer.step()
                batch_n = int(yb.shape[0])
                epoch_loss += float(loss.detach().cpu()) * batch_n
                seen += batch_n
            self.loss_history_.append(epoch_loss / max(seen, 1))

        self.weight_ = model.weight.detach().cpu().numpy().astype(np.float32)
        self.bias_ = model.bias.detach().cpu().numpy().astype(np.float32)
        return self

    def _logits(self, x: np.ndarray) -> np.ndarray:
        if self.weight_ is None or self.bias_ is None:
            raise RuntimeError("Classifier has not been fit")
        x_scaled = self._standardize(x)
        return x_scaled @ self.weight_.T + self.bias_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = self._logits(x)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)
