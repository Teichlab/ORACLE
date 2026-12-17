"""GPU-capable MLP classifier for dense cell embeddings."""

from __future__ import annotations

import numpy as np


class TorchMLPClassifier:
    """Standardized feed-forward classifier with numpy inference."""

    def __init__(
        self,
        random_state: int = 100,
        hidden_dims: tuple[int, ...] = (512,),
        dropout: float = 0.1,
        epochs: int = 80,
        batch_size: int = 16384,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        class_weight_power: float = 0.0,
        device: str = "auto",
        cache_data_on_device: bool = True,
    ):
        self.random_state = random_state
        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.class_weight_power = float(class_weight_power)
        self.device = device
        self.cache_data_on_device = bool(cache_data_on_device)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.weights_: list[np.ndarray] | None = None
        self.biases_: list[np.ndarray] | None = None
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

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TorchMLPClassifier":
        import torch

        torch.manual_seed(self.random_state)
        x_scaled = self._standardize_fit(x)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(y.max()) + 1
        device = self._torch_device()
        self.training_device_ = str(device)

        layers: list[torch.nn.Module] = []
        in_dim = int(x_scaled.shape[1])
        for hidden_dim in self.hidden_dims:
            layers.append(torch.nn.Linear(in_dim, hidden_dim))
            layers.append(torch.nn.ReLU())
            if self.dropout > 0:
                layers.append(torch.nn.Dropout(p=self.dropout))
            in_dim = hidden_dim
        layers.append(torch.nn.Linear(in_dim, self.n_classes_))
        model = torch.nn.Sequential(*layers).to(device)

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

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
        n = int(x_tensor.shape[0])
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

        self.weights_ = []
        self.biases_ = []
        for layer in model:
            if isinstance(layer, torch.nn.Linear):
                self.weights_.append(layer.weight.detach().cpu().numpy().astype(np.float32))
                self.biases_.append(layer.bias.detach().cpu().numpy().astype(np.float32))
        return self

    def _hidden(self, x: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.biases_ is None:
            raise RuntimeError("Classifier has not been fit")
        h = self._standardize(x)
        for weight, bias in zip(self.weights_[:-1], self.biases_[:-1]):
            h = h @ weight.T + bias
            h = np.maximum(h, 0.0)
        return h.astype(np.float32, copy=False)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Return the penultimate supervised embedding used by the classifier."""

        return self._hidden(x)

    def _logits(self, x: np.ndarray) -> np.ndarray:
        if self.weights_ is None or self.biases_ is None:
            raise RuntimeError("Classifier has not been fit")
        h = self._hidden(x)
        return h @ self.weights_[-1].T + self.biases_[-1]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = self._logits(x)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(np.clip(logits, -80.0, 80.0))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)
