"""Filtering and sampling rules for oral scGPT references."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import ModeSchema

PLACEHOLDER_VALUES = {
    "",
    "na",
    "nan",
    "none",
    "null",
    "<na>",
    "unknown",
    "unannotated",
    "not annotated",
}


def _norm(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def is_placeholder_label(value: object) -> bool:
    return _norm(value).casefold() in PLACEHOLDER_VALUES


def is_low_quality_or_doublet(value: object) -> bool:
    text = _norm(value).casefold()
    if not text:
        return False
    return (
        "lowq" in text
        or "low quality" in text
        or "low-quality" in text
        or "doublet" in text
    )


def valid_label_mask(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.casefold().fillna("")
    placeholder = text.isin(PLACEHOLDER_VALUES)
    lowq_or_doublet = (
        text.str.contains("lowq", regex=False)
        | text.str.contains("low quality", regex=False)
        | text.str.contains("low-quality", regex=False)
        | text.str.contains("doublet", regex=False)
    )
    return ~(placeholder | lowq_or_doublet)


def filter_reference_obs(obs: pd.DataFrame, schema: ModeSchema) -> tuple[pd.Series, pd.DataFrame]:
    required = list(schema.label_columns.values())
    missing = [col for col in required if col not in obs.columns]
    if missing:
        raise KeyError(f"Missing required label columns for mode {schema.mode}: {missing}")

    keep = pd.Series(True, index=obs.index)
    reasons = []
    for level, column in schema.label_columns.items():
        mask = valid_label_mask(obs[column])
        reasons.append(
            {
                "filter": f"valid_{level}_{column}",
                "removed": int((~mask).sum()),
                "remaining_if_applied_alone": int(mask.sum()),
            }
        )
        keep &= mask

    if schema.exclude_disease_level5 and "Disease_level5" in obs.columns:
        excluded = obs["Disease_level5"].astype(str).isin(schema.exclude_disease_level5)
        reasons.append(
            {
                "filter": "exclude_Disease_level5",
                "removed": int(excluded.sum()),
                "remaining_if_applied_alone": int((~excluded).sum()),
            }
        )
        keep &= ~excluded

    summary = pd.DataFrame(reasons)
    summary.loc[len(summary)] = {
        "filter": "combined",
        "removed": int((~keep).sum()),
        "remaining_if_applied_alone": int(keep.sum()),
    }
    return keep, summary


def label_support(obs: pd.DataFrame, schema: ModeSchema, keep: pd.Series) -> pd.DataFrame:
    rows = []
    kept = obs.loc[keep]
    for level, column in schema.label_columns.items():
        counts = kept[column].astype(str).value_counts(dropna=False)
        for label, count in counts.items():
            rows.append(
                {
                    "level": level,
                    "column": column,
                    "label": label,
                    "n_cells": int(count),
                    "support_flag": "extreme_low_support"
                    if count < 20
                    else "low_support"
                    if count < 50
                    else "ok",
                }
            )
    return pd.DataFrame(rows)


def balanced_sample_indices(
    obs: pd.DataFrame,
    keep: pd.Series,
    label_column: str,
    max_cells_per_class: int | None,
    random_state: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    kept_indices = np.flatnonzero(keep.to_numpy())
    if max_cells_per_class is None or max_cells_per_class <= 0:
        return kept_indices

    chosen: list[np.ndarray] = []
    labels = obs.iloc[kept_indices][label_column].astype(str).to_numpy()
    for label in np.unique(labels):
        label_rows = kept_indices[labels == label]
        if len(label_rows) > max_cells_per_class:
            label_rows = rng.choice(label_rows, size=max_cells_per_class, replace=False)
        chosen.append(np.sort(label_rows))
    if not chosen:
        return np.array([], dtype=np.int64)
    out = np.concatenate(chosen).astype(np.int64)
    rng.shuffle(out)
    return out
