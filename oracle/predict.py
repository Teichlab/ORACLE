"""Prediction helpers for initial oral scGPT artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd

from .features import matrix_path_from_layer, read_expression_features
from .h5ad_io import (
    h5ad_shape,
    obsm_shape,
    read_csr_rows,
    read_index,
    read_obsm_rows,
    read_obs_column,
    read_var_names,
)
from .label_policy import excluded_labels_for_level, load_label_policy, restrict_probabilities
from .scgpt_backend import embed_sparse_matrix
from .train import _prototype_distance, _safe_entropy, _top2_margin


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_prototypes(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    labels = data["labels"].astype(str)
    values = data["values"]
    return {label: values[i] for i, label in enumerate(labels)}


def _query_matrix_layer(h5ad: str, matrix_layer: str) -> str:
    """Use X when an artifact expects counts but a query stores counts in X."""

    matrix_path = matrix_path_from_layer(matrix_layer)
    with h5py.File(h5ad, "r") as handle:
        if matrix_path == "X" or matrix_path in handle:
            return matrix_layer
        if matrix_path == "layers/counts" and "X" in handle:
            return "X"
    return matrix_layer


def _unknown_score(
    confidence: np.ndarray,
    entropy: np.ndarray,
    margin: np.ndarray,
    distance: np.ndarray,
    calibration: dict,
) -> np.ndarray:
    components = {
        "one_minus_confidence": 1.0 - confidence,
        "entropy": entropy,
        "negative_margin": -margin,
        "prototype_distance": distance,
    }
    weights = calibration.get("weights", {})
    stats = calibration.get("component_stats", {})
    parts = []
    for name, values in components.items():
        stat = stats.get(name, {"mean": 0.0, "std": 1.0})
        std = stat.get("std", 1.0) or 1.0
        parts.append(weights.get(name, 1.0) * ((values - stat.get("mean", 0.0)) / std))
    return np.nanmean(np.vstack(parts), axis=0)


def build_annotation_table(
    h5ad: str,
    artifact: str,
    embedding_key: str | None = None,
    max_cells: int | None = None,
    obs_filter_column: str | None = None,
    obs_filter_value: str | None = None,
    label_policy: str | None = None,
) -> pd.DataFrame:
    artifact_path = Path(artifact)
    manifest = _load_json(artifact_path / "manifest.json")
    policy_config = load_label_policy(artifact_path, label_policy)
    feature_backend = manifest.get("feature_backend")
    if feature_backend is None:
        feature_backend = "expression" if manifest.get("expression_backend") else "obsm"

    if feature_backend == "obsm" and embedding_key is None:
        embedding_source = manifest.get("embedding_source", "obsm/X_scVI")
        embedding_key = str(embedding_source).split("/", 1)[-1]

    obsm_available = False
    if feature_backend == "obsm":
        try:
            n_cells = obsm_shape(h5ad, embedding_key)[0]  # type: ignore[arg-type]
            obsm_available = True
        except KeyError:
            if manifest.get("embedding_backend") != "scgpt_sparse":
                raise
            n_cells = h5ad_shape(h5ad)[0]
    elif feature_backend == "expression":
        matrix_layer = str(manifest.get("expression_source") or "layers/counts")
        matrix_layer = matrix_layer.split("/", 1)[1] if matrix_layer.startswith("layers/") else matrix_layer
        matrix_layer = _query_matrix_layer(h5ad, matrix_layer)
        n_cells = h5ad_shape(h5ad)[0]
    else:
        raise ValueError(f"Unsupported feature backend in artifact: {feature_backend!r}")

    if obs_filter_column:
        values = read_obs_column(h5ad, obs_filter_column).astype(str)
        if obs_filter_value is None:
            raise ValueError("--obs-filter-value is required with --obs-filter-column")
        rows = np.flatnonzero(values == str(obs_filter_value)).astype(np.int64)
    else:
        rows = np.arange(n_cells, dtype=np.int64)
    if max_cells is not None and max_cells > 0 and max_cells < len(rows):
        rows = rows[:max_cells]

    feature_stats: dict[str, int]
    if feature_backend == "obsm":
        if obsm_available:
            x = read_obsm_rows(h5ad, embedding_key, rows).astype(np.float32)  # type: ignore[arg-type]
            feature_stats = {
                "n_source_genes": int(manifest.get("n_reference_genes", 0) or 0),
                "n_target_genes": int(manifest.get("n_reference_genes", 0) or 0),
                "n_matched_genes": int(manifest.get("n_reference_genes", 0) or 0),
            }
        else:
            matrix_layer = _query_matrix_layer(
                h5ad, str(manifest.get("scgpt_query_matrix_layer", "counts"))
            )
            var_names = read_var_names(h5ad)
            sparse_x = read_csr_rows(h5ad, matrix_path_from_layer(matrix_layer), rows)
            x, scgpt_stats = embed_sparse_matrix(
                sparse_x,
                var_names,
                model_dir=manifest.get("scgpt_model_dir", "models/scGPT-human"),
                batch_size=int(manifest.get("scgpt_batch_size", 128)),
                max_length=int(manifest.get("scgpt_max_length", 1200)),
                device=str(manifest.get("scgpt_device", "cuda")),
                use_fast_transformer=bool(manifest.get("scgpt_use_fast_transformer", False)),
            )
            feature_stats = {
                "n_source_genes": int(scgpt_stats["n_input_genes"]),
                "n_target_genes": int(scgpt_stats["vocab_size"]),
                "n_matched_genes": int(scgpt_stats["n_vocab_matched_genes"]),
            }
    else:
        gene_order = pd.read_csv(artifact_path / "gene_order.tsv", sep="\t")["gene"].astype(str).tolist()
        x, feature_stats = read_expression_features(
            h5ad,
            rows,
            target_genes=gene_order,
            matrix_layer=matrix_layer,
            normalize_total=manifest.get("normalize_total", 10000.0),
            log1p=bool(manifest.get("log1p", True)),
        )
    obs_names = read_index(h5ad)[rows]

    output = pd.DataFrame(
        {
            "obs_name": obs_names,
            "oral_scgpt_model_id": manifest.get("model_id", artifact_path.name),
            "oral_scgpt_model_mode": manifest.get("model_mode"),
            "oral_scgpt_reference_version": manifest.get("reference_version"),
            "oral_scgpt_input_layer": manifest.get("input_layer", "counts"),
            "oral_scgpt_feature_backend": feature_backend,
            "oral_scgpt_n_genes_input": feature_stats["n_source_genes"],
            "oral_scgpt_n_genes_matched": feature_stats["n_matched_genes"],
        }
    )

    for level_file in sorted((artifact_path / "label_maps").glob("level*.json")):
        level = level_file.stem
        label_map = _load_json(level_file)
        classes = np.array(label_map["classes"], dtype=object)
        model = joblib.load(artifact_path / "classifiers" / f"{level}.joblib")
        proba = model.predict_proba(x)
        excluded_labels = excluded_labels_for_level(policy_config, level, classes)
        proba = restrict_probabilities(proba, classes, excluded_labels)
        pred_idx = np.argmax(proba, axis=1)
        pred = classes[pred_idx]
        confidence = proba.max(axis=1)
        entropy = _safe_entropy(proba)
        margin = _top2_margin(proba)
        top2_idx = np.argsort(proba, axis=1)[:, -2] if proba.shape[1] > 1 else pred_idx
        top2 = classes[top2_idx]
        prototypes = _load_prototypes(artifact_path / "prototypes" / f"{level}_prototypes.npz")
        distance = _prototype_distance(x, pred, prototypes)
        calibration = _load_json(artifact_path / "calibration" / f"{level}_unknown_calibration.json")
        unknown_score = _unknown_score(confidence, entropy, margin, distance, calibration)
        threshold = calibration["unknown_threshold_global"]

        output[f"oral_scgpt_pred_{level}"] = pred
        output[f"oral_scgpt_confidence_{level}"] = confidence
        output[f"oral_scgpt_unknown_score_{level}"] = unknown_score
        output[f"oral_scgpt_unknown_flag_{level}"] = unknown_score >= threshold
        output[f"oral_scgpt_top2_{level}"] = top2
        output[f"oral_scgpt_margin_{level}"] = margin
        output[f"oral_scgpt_entropy_{level}"] = entropy
        output[f"oral_scgpt_prototype_distance_{level}"] = distance

    return output


def annotate_table(
    h5ad: str,
    artifact: str,
    out_csv: str,
    embedding_key: str | None = None,
    max_cells: int | None = None,
    obs_filter_column: str | None = None,
    obs_filter_value: str | None = None,
    label_policy: str | None = None,
) -> Path:
    output = build_annotation_table(
        h5ad=h5ad,
        artifact=artifact,
        embedding_key=embedding_key,
        max_cells=max_cells,
        obs_filter_column=obs_filter_column,
        obs_filter_value=obs_filter_value,
        label_policy=label_policy,
    )
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(out_path, index=False)
    return out_path


def annotate_h5ad(
    h5ad: str,
    artifact: str,
    out_h5ad: str,
    embedding_key: str | None = None,
    max_cells: int | None = None,
    obs_filter_column: str | None = None,
    obs_filter_value: str | None = None,
    label_policy: str | None = None,
) -> Path:
    import anndata as ad

    output = build_annotation_table(
        h5ad=h5ad,
        artifact=artifact,
        embedding_key=embedding_key,
        max_cells=max_cells,
        obs_filter_column=obs_filter_column,
        obs_filter_value=obs_filter_value,
        label_policy=label_policy,
    )
    adata = ad.read_h5ad(h5ad)
    indexed = output.set_index("obs_name")
    for column in indexed.columns:
        aligned = indexed[column].reindex(adata.obs_names)
        if pd.api.types.is_bool_dtype(indexed[column]):
            adata.obs[column] = np.array(
                [bool(value) if pd.notna(value) else False for value in aligned],
                dtype=bool,
            )
        elif pd.api.types.is_numeric_dtype(indexed[column]):
            adata.obs[column] = aligned.to_numpy()
        else:
            adata.obs[column] = aligned.fillna("NA").astype(str).to_numpy()

    out_path = Path(out_h5ad)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)
    return out_path
