"""Training utilities for the initial oral scGPT package."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from .centroid import CentroidClassifier
from .features import read_expression_features
from .filtering import balanced_sample_indices, filter_reference_obs, label_support
from .h5ad_io import (
    h5ad_shape,
    list_group_keys,
    obsm_shape,
    read_obsm_rows,
    read_obs_columns,
    read_var_names,
)
from .schema import get_schema
from .logistic import SGDLogisticClassifier
from .torch_logistic import TorchLogisticClassifier
from .torch_mlp import TorchMLPClassifier


def _json_dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _safe_entropy(proba: np.ndarray) -> np.ndarray:
    clipped = np.clip(proba, 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=1)


def _top2_margin(proba: np.ndarray) -> np.ndarray:
    if proba.shape[1] == 1:
        return np.ones(proba.shape[0])
    part = np.partition(proba, -2, axis=1)[:, -2:]
    top = part[:, 1]
    second = part[:, 0]
    return top - second


def _split_indices(
    labels: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    train_parts = []
    val_parts = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        rng.shuffle(rows)
        if len(rows) < 2:
            train_parts.append(rows)
            continue
        n_val = max(1, int(round(len(rows) * test_size)))
        n_val = min(n_val, len(rows) - 1)
        val_parts.append(rows[:n_val])
        train_parts.append(rows[n_val:])
    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def _classification_metrics(
    true: np.ndarray, pred: np.ndarray, classes: np.ndarray
) -> tuple[float, float, float, pd.DataFrame]:
    accuracy = float((true == pred).mean()) if len(true) else float("nan")
    rows = []
    f1_values = []
    weighted_f1_num = 0.0
    total_support = 0
    for label in classes:
        tp = int(((true == label) & (pred == label)).sum())
        fp = int(((true != label) & (pred == label)).sum())
        fn = int(((true == label) & (pred != label)).sum())
        support = int((true == label).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "validation_support": support,
            }
        )
        f1_values.append(f1)
        weighted_f1_num += f1 * support
        total_support += support
    macro_f1 = float(np.mean(f1_values)) if f1_values else float("nan")
    weighted_f1 = weighted_f1_num / total_support if total_support else float("nan")
    return accuracy, macro_f1, float(weighted_f1), pd.DataFrame(rows)


def _compute_prototypes(x: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    prototypes = {}
    for label in np.unique(labels):
        mean = x[labels == label].mean(axis=0)
        if sparse.issparse(mean):
            mean = mean.A
        prototypes[str(label)] = np.asarray(mean).ravel().astype(np.float32)
    return prototypes


def _prototype_distance(
    x: np.ndarray,
    pred_labels: np.ndarray,
    prototypes: dict[str, np.ndarray],
) -> np.ndarray:
    out = np.empty(x.shape[0], dtype=float)
    if sparse.issparse(x):
        row_norm2 = np.asarray(x.multiply(x).sum(axis=1)).ravel()
        for label in np.unique(pred_labels):
            mask = pred_labels == label
            proto = prototypes.get(str(label))
            if proto is None:
                out[mask] = np.nan
                continue
            proto = np.asarray(proto, dtype=np.float32)
            dot = np.asarray(x[mask].dot(proto)).ravel()
            dist2 = np.maximum(row_norm2[mask] + float(np.dot(proto, proto)) - 2.0 * dot, 0.0)
            out[mask] = np.sqrt(dist2)
        return out
    for i, label in enumerate(pred_labels):
        proto = prototypes.get(str(label))
        if proto is None:
            out[i] = np.nan
        else:
            out[i] = float(np.linalg.norm(x[i] - proto))
    return out


def _unknown_calibration(
    confidence: np.ndarray,
    entropy: np.ndarray,
    margin: np.ndarray,
    distance: np.ndarray,
    quantile: float,
) -> dict[str, object]:
    components = {
        "one_minus_confidence": 1.0 - confidence,
        "entropy": entropy,
        "negative_margin": -margin,
        "prototype_distance": distance,
    }
    stats: dict[str, dict[str, float]] = {}
    z_parts = []
    for name, values in components.items():
        values = np.asarray(values, dtype=float)
        mean = float(np.nanmean(values))
        std = float(np.nanstd(values))
        if not np.isfinite(std) or std == 0:
            std = 1.0
        stats[name] = {"mean": mean, "std": std}
        z_parts.append((values - mean) / std)
    unknown_score = np.nanmean(np.vstack(z_parts), axis=0)
    return {
        "component_stats": stats,
        "weights": {
            "one_minus_confidence": 1.0,
            "entropy": 1.0,
            "negative_margin": 1.0,
            "prototype_distance": 1.0,
        },
        "unknown_threshold_global": float(np.nanquantile(unknown_score, quantile)),
        "unknown_quantile": float(quantile),
        "validation_unknown_score_mean": float(np.nanmean(unknown_score)),
        "validation_unknown_score_std": float(np.nanstd(unknown_score)),
    }


def train_artifact(
    h5ad: str,
    mode: str,
    outdir: str,
    feature_backend: str = "obsm",
    embedding_key: str = "X_scVI",
    matrix_layer: str = "counts",
    normalize_total: float | None = 10000.0,
    log1p: bool = True,
    max_cells_per_class: int | None = None,
    balance_level: str = "level4",
    classifier: str = "torch-logistic",
    logistic_alpha: float = 1e-5,
    logistic_max_iter: int = 1000,
    logistic_tol: float = 1e-4,
    logistic_n_jobs: int = -1,
    torch_epochs: int = 40,
    torch_batch_size: int = 16384,
    torch_lr: float = 1e-2,
    torch_weight_decay: float = 1e-4,
    torch_class_weight_power: float = 1.0,
    torch_device: str = "auto",
    torch_cache_data_on_device: bool = True,
    mlp_hidden_dims: tuple[int, ...] = (512,),
    mlp_dropout: float = 0.1,
    test_size: float = 0.2,
    random_state: int = 100,
    unknown_quantile: float = 0.95,
) -> Path:
    schema = get_schema(mode)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    available_obs = set(list_group_keys(h5ad, "obs"))
    columns = list(schema.label_columns.values())
    if schema.exclude_disease_level5 and "Disease_level5" in available_obs:
        columns.append("Disease_level5")
    obs = read_obs_columns(h5ad, columns)
    keep, filtering_summary = filter_reference_obs(obs, schema)
    support = label_support(obs, schema, keep)

    balance_column = schema.label_columns[balance_level]
    selected_rows = balanced_sample_indices(
        obs,
        keep,
        balance_column,
        max_cells_per_class=max_cells_per_class,
        random_state=random_state,
    )
    if len(selected_rows) < 10:
        raise ValueError("Too few cells selected for training")
    cap_label = (
        f"{max_cells_per_class}/class cap"
        if max_cells_per_class and max_cells_per_class > 0
        else "all cells"
    )
    print(
        f"Selected {len(selected_rows)} cells for {mode} ({cap_label} at {balance_level}).",
        flush=True,
    )

    genes = read_var_names(h5ad)
    expression_match: dict[str, int] = {
        "n_source_genes": int(len(genes)),
        "n_target_genes": int(len(genes)),
        "n_matched_genes": int(len(genes)),
    }
    if feature_backend == "obsm":
        x = read_obsm_rows(h5ad, embedding_key, selected_rows).astype(np.float32)
    elif feature_backend == "expression":
        print(
            f"Reading sparse expression features from {matrix_layer} with {len(genes)} target genes.",
            flush=True,
        )
        x, expression_match = read_expression_features(
            h5ad,
            selected_rows,
            target_genes=genes,
            matrix_layer=matrix_layer,
            normalize_total=normalize_total,
            log1p=log1p,
        )
        print(
            f"Read expression matrix {x.shape} with {x.nnz} non-zero values.",
            flush=True,
        )
    else:
        raise ValueError(f"Unsupported feature_backend {feature_backend!r}")
    if sparse.issparse(x) and classifier in {"torch-logistic", "torch-mlp"}:
        raise ValueError(
            f"{classifier} does not support sparse expression features; use --classifier logistic"
        )
    selected_obs = obs.iloc[selected_rows].reset_index(drop=True)
    split_labels = selected_obs[balance_column].astype(str).to_numpy()
    train_idx, val_idx = _split_indices(split_labels, test_size, random_state)

    (out / "label_maps").mkdir(exist_ok=True)
    (out / "classifiers").mkdir(exist_ok=True)
    (out / "calibration").mkdir(exist_ok=True)
    (out / "prototypes").mkdir(exist_ok=True)
    (out / "reports").mkdir(exist_ok=True)

    if classifier == "logistic":
        classifier_params: dict[str, object] = {
            "logistic_alpha": float(logistic_alpha),
            "logistic_max_iter": int(logistic_max_iter),
            "logistic_tol": float(logistic_tol),
            "logistic_n_jobs": int(logistic_n_jobs),
        }
    elif classifier == "torch-logistic":
        classifier_params = {
            "torch_epochs": int(torch_epochs),
            "torch_batch_size": int(torch_batch_size),
            "torch_lr": float(torch_lr),
            "torch_weight_decay": float(torch_weight_decay),
            "torch_class_weight_power": float(torch_class_weight_power),
            "torch_device": torch_device,
            "torch_cache_data_on_device": bool(torch_cache_data_on_device),
        }
    elif classifier == "torch-mlp":
        classifier_params = {
            "torch_epochs": int(torch_epochs),
            "torch_batch_size": int(torch_batch_size),
            "torch_lr": float(torch_lr),
            "torch_weight_decay": float(torch_weight_decay),
            "torch_class_weight_power": float(torch_class_weight_power),
            "torch_device": torch_device,
            "torch_cache_data_on_device": bool(torch_cache_data_on_device),
            "mlp_hidden_dims": [int(dim) for dim in mlp_hidden_dims],
            "mlp_dropout": float(mlp_dropout),
        }
    else:
        classifier_params = {}

    metrics: dict[str, object] = {
        "mode": mode,
        "feature_backend": feature_backend,
        "embedding_key": embedding_key,
        "matrix_layer": matrix_layer,
        "normalize_total": normalize_total,
        "log1p": bool(log1p),
        "classifier": classifier,
        "classifier_params": classifier_params,
        "n_selected_cells": int(len(selected_rows)),
        "n_train_cells": int(len(train_idx)),
        "n_validation_cells": int(len(val_idx)),
        "levels": {},
    }

    per_class_frames = []
    for level, column in schema.label_columns.items():
        labels = selected_obs[column].astype(str).to_numpy()
        print(f"Training {classifier} classifier for {level} ({column}).", flush=True)
        if classifier == "centroid":
            model = CentroidClassifier()
        elif classifier == "logistic":
            model = SGDLogisticClassifier(
                random_state=random_state,
                alpha=logistic_alpha,
                max_iter=logistic_max_iter,
                tol=logistic_tol,
                n_jobs=logistic_n_jobs,
            )
        elif classifier == "torch-logistic":
            model = TorchLogisticClassifier(
                random_state=random_state,
                epochs=torch_epochs,
                batch_size=torch_batch_size,
                lr=torch_lr,
                weight_decay=torch_weight_decay,
                class_weight_power=torch_class_weight_power,
                device=torch_device,
                cache_data_on_device=torch_cache_data_on_device,
            )
        elif classifier == "torch-mlp":
            model = TorchMLPClassifier(
                random_state=random_state,
                hidden_dims=mlp_hidden_dims,
                dropout=mlp_dropout,
                epochs=torch_epochs,
                batch_size=torch_batch_size,
                lr=torch_lr,
                weight_decay=torch_weight_decay,
                class_weight_power=torch_class_weight_power,
                device=torch_device,
                cache_data_on_device=torch_cache_data_on_device,
            )
        else:
            raise ValueError(f"Unsupported classifier {classifier!r}")
        classes, y = np.unique(labels, return_inverse=True)
        model.fit(x[train_idx], y[train_idx])

        val_pred = model.predict(x[val_idx])
        val_proba = model.predict_proba(x[val_idx])
        val_labels = classes[y[val_idx]]
        pred_labels = classes[val_pred]
        confidence = val_proba.max(axis=1)
        entropy = _safe_entropy(val_proba)
        margin = _top2_margin(val_proba)

        train_labels = labels[train_idx]
        prototypes = _compute_prototypes(x[train_idx], train_labels)
        distance = _prototype_distance(x[val_idx], pred_labels, prototypes)
        calibration = _unknown_calibration(
            confidence, entropy, margin, distance, unknown_quantile
        )

        accuracy, macro_f1, weighted_f1, per_class = _classification_metrics(
            val_labels, pred_labels, classes
        )
        per_class.insert(0, "level", level)
        per_class.to_csv(out / "reports" / f"per_class_metrics_{level}.tsv", sep="\t", index=False)
        per_class_frames.append(per_class)

        joblib.dump(model, out / "classifiers" / f"{level}.joblib")
        _json_dump(
            out / "label_maps" / f"{level}.json",
            {"classes": classes.tolist(), "column": column},
        )
        _json_dump(out / "calibration" / f"{level}_unknown_calibration.json", calibration)
        np.savez_compressed(
            out / "prototypes" / f"{level}_prototypes.npz",
            labels=np.array(list(prototypes.keys()), dtype=object),
            values=np.vstack([prototypes[k] for k in prototypes]),
        )

        metrics["levels"][level] = {
            "column": column,
            "n_classes": int(len(classes)),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "unknown_threshold_global": calibration["unknown_threshold_global"],
        }
        if classifier in {"torch-logistic", "torch-mlp"}:
            metrics["levels"][level]["training_device"] = getattr(
                model, "training_device_", None
            )
            metrics["levels"][level]["final_training_loss"] = (
                getattr(model, "loss_history_", [None])[-1]
            )

    filtering_summary.to_csv(out / "reports" / "filtering_summary.tsv", sep="\t", index=False)
    support.to_csv(out / "reports" / "label_support.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"split": "train", "n_cells": len(train_idx)},
            {"split": "validation", "n_cells": len(val_idx)},
        ]
    ).to_csv(out / "reports" / "split_summary.tsv", sep="\t", index=False)
    if per_class_frames:
        pd.concat(per_class_frames, ignore_index=True).to_csv(
            out / "reports" / "per_class_metrics_all.tsv", sep="\t", index=False
        )

    pd.Series(genes, name="gene").to_csv(out / "gene_order.tsv", sep="\t", index=False)

    shape = h5ad_shape(h5ad)
    emb_shape = obsm_shape(h5ad, embedding_key) if feature_backend == "obsm" else None
    embedding_source = f"obsm/{embedding_key}" if feature_backend == "obsm" else None
    expression_source = f"layers/{matrix_layer}" if matrix_layer not in {"X", ".X"} else "X"
    manifest = {
        "model_id": out.name,
        "model_mode": mode,
        "reference_h5ad": str(h5ad),
        "reference_version": schema.reference_version,
        "label_columns": schema.label_columns,
        "lowq_removed": True,
        "doublet_removed": True,
        "input_layer": "counts",
        "feature_backend": feature_backend,
        "embedding_source": embedding_source,
        "embedding_backend": "precomputed_obsm" if feature_backend == "obsm" else None,
        "expression_source": expression_source if feature_backend == "expression" else None,
        "expression_backend": "sparse_lognorm_expression" if feature_backend == "expression" else None,
        "normalize_total": normalize_total,
        "log1p": bool(log1p),
        "gene_id_type": "gene_symbol",
        "n_reference_cells": shape[0],
        "n_reference_genes": shape[1],
        "n_feature_genes": len(genes),
        "n_feature_genes_matched_in_reference": expression_match["n_matched_genes"],
        "embedding_shape": list(emb_shape) if emb_shape is not None else None,
        "max_cells_per_class": max_cells_per_class,
        "balance_level": balance_level,
        "supports_unknown_score": True,
        "supports_reference_mapping": feature_backend == "expression",
        "hierarchy_consistency_enforced": False,
        "classifier": classifier,
        "classifier_params": metrics.get("classifier_params", {}),
    }
    _json_dump(out / "manifest.json", manifest)
    _json_dump(out / "schema.json", {"mode": mode, "label_columns": schema.label_columns})
    _json_dump(
        out / "preprocess_config.json",
        {
            "feature_backend": feature_backend,
            "embedding_source": embedding_source,
            "expression_source": expression_source if feature_backend == "expression" else None,
            "normalize_total": normalize_total,
            "log1p": bool(log1p),
            "query_gene_matching": "artifact_gene_order_zero_fill_missing"
            if feature_backend == "expression"
            else "precomputed_obsm",
            "hierarchy_consistency_enforced": False,
        },
    )
    _json_dump(
        out / "training_filter_config.json",
        {
            "remove_lowq": True,
            "remove_doublet": True,
            "remove_unknown_placeholder": True,
            "exclude_Disease_level5": list(schema.exclude_disease_level5),
            "rare_real_labels_retained": True,
        },
    )
    _json_dump(out / "metrics.json", metrics)
    _json_dump(
        out / "training_summary.json",
        {
            "n_cells_before_filtering": int(len(obs)),
            "n_cells_after_filtering": int(keep.sum()),
            "n_cells_selected": int(len(selected_rows)),
            "feature_backend": feature_backend,
            "embedding_key": embedding_key,
            "matrix_layer": matrix_layer,
            "n_feature_genes": int(len(genes)),
            "notes": [
                "Expression artifacts use sparse library-size normalized log1p counts."
                if feature_backend == "expression"
                else "Artifact uses precomputed obsm embeddings.",
                "No disease prediction is trained.",
            ],
        },
    )
    return out
