"""Label-space policies for query annotation."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np


def load_label_policy(artifact_path: Path, policy: str | Path | None) -> dict[str, Any] | None:
    """Load a named query label policy.

    ``"tumor"`` keeps the full model label space. ``"non_tumor"`` masks
    tumor-source epithelial labels during prediction.
    """

    if policy is None:
        return None
    value = str(policy)
    if value.lower() in {"", "tumor", "none", "full"}:
        return None
    direct = Path(value)
    candidates = []
    if direct.exists():
        candidates.append(direct)
    candidates.append(artifact_path / "label_policies" / f"{value}.json")
    try:
        candidates.append(
            resources.files("oracle.resources.cap5000").joinpath(
                f"classifier/label_policies/{value}.json"
            )
        )
    except Exception:
        pass

    for candidate in candidates:
        try:
            if candidate.is_file():
                with candidate.open(encoding="utf-8") as handle:
                    payload = json.load(handle)
                payload["_path"] = str(candidate)
                return payload
        except AttributeError:
            if candidate.is_file():  # type: ignore[attr-defined]
                return json.loads(candidate.read_text(encoding="utf-8"))  # type: ignore[attr-defined]

    raise FileNotFoundError(f"Could not resolve label policy: {value}")


def excluded_labels_for_level(
    policy: dict[str, Any] | None,
    level: str,
    classes: np.ndarray,
) -> list[str]:
    if policy is None:
        return []
    levels = policy.get("levels", {})
    labels = levels.get(level, {}).get("exclude_labels", [])
    class_set = set(classes.astype(str).tolist())
    return [str(label) for label in labels if str(label) in class_set]


def restrict_probabilities(
    proba: np.ndarray,
    classes: np.ndarray,
    excluded_labels: list[str],
) -> np.ndarray:
    """Zero excluded class probabilities and renormalize each row."""

    if not excluded_labels:
        return proba
    restricted = proba.copy()
    excluded = np.isin(classes.astype(str), np.array(excluded_labels, dtype=str))
    restricted[:, excluded] = 0.0
    row_sum = restricted.sum(axis=1, keepdims=True)
    empty = row_sum[:, 0] <= 0
    if empty.any():
        restricted[empty] = proba[empty]
        row_sum = restricted.sum(axis=1, keepdims=True)
    return restricted / np.maximum(row_sum, 1e-12)
