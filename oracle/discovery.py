"""Unknown-state discovery utilities for oral scGPT query annotations."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib import colormaps
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans


MARKER_PROGRAMS: dict[str, list[str]] = {
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT5", "KRT14", "KRT17", "TP63"],
    "basal": ["KRT5", "KRT14", "KRT15", "TP63", "COL17A1", "ITGA6"],
    "squamous_diff": ["KRT4", "KRT13", "IVL", "SPRR1B", "SPRR2A", "KRT10"],
    "lesion_squamous": ["MUC1", "KRT17", "KRT19", "S100A2", "SERPINB3", "SERPINB4", "SOX2"],
    "cycling": ["MKI67", "TOP2A", "UBE2C", "PCNA", "TYMS", "HMGB2", "STMN1"],
    "neuroepithelial": [
        "SOX2",
        "SOX11",
        "NCAM1",
        "NGFR",
        "MPZ",
        "PLP1",
        "S100B",
        "NRXN1",
        "NRXN3",
        "NEFL",
        "NEFM",
        "STMN2",
        "ELAVL4",
        "TUBB3",
        "RET",
    ],
    "emt_invasion": ["VIM", "LAMC2", "ITGA6", "ITGB4", "MMP1", "MMP3", "MMP10", "TGFBI"],
    "immune": ["PTPRC", "CD3D", "CD3E", "MS4A1", "CD79A", "LYZ", "NKG7", "LST1"],
    "stromal": ["COL1A1", "COL1A2", "DCN", "LUM", "ACTA2", "TAGLN", "RGS5"],
    "endothelial": ["PECAM1", "VWF", "KDR", "PLVAP", "PROX1", "LYVE1"],
    "erythroid": ["HBA1", "HBA2", "HBB", "ALAS2"],
}


def _json_dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _detect_rep_key(adata: ad.AnnData, rep_key: str | None) -> str:
    if rep_key:
        if rep_key not in adata.obsm:
            raise KeyError(f"{rep_key!r} was not found in adata.obsm")
        return rep_key
    preferred = [
        "X_oracle",
        "X_oral_scgpt",
        "X_scGPT_human",
        "X_scVI",
    ]
    for key in preferred:
        if key in adata.obsm:
            return key
    for key in adata.obsm:
        if "scgpt" in key.lower():
            return str(key)
    raise KeyError("Could not infer an embedding key from adata.obsm; pass --rep-key")


def _merge_prediction_table(adata: ad.AnnData, prediction_table: str | None) -> None:
    if not prediction_table:
        return
    table = pd.read_csv(prediction_table, dtype={"obs_name": str}).set_index("obs_name")
    table = table.reindex(adata.obs_names.astype(str))
    for column in table.columns:
        if column not in adata.obs:
            adata.obs[column] = table[column].to_numpy()


def _ensure_cluster_key(
    adata: ad.AnnData,
    *,
    rep_key: str,
    cluster_key: str | None,
    n_neighbors: int,
    resolution: float,
    metric: str,
    random_state: int,
) -> str:
    if cluster_key and cluster_key in adata.obs:
        return cluster_key
    if cluster_key and cluster_key not in adata.obs:
        raise KeyError(f"{cluster_key!r} was not found in adata.obs")

    key = f"oral_scgpt_unknown_leiden_r{str(resolution).replace('.', 'p')}"
    try:
        sc.pp.neighbors(
            adata,
            n_neighbors=n_neighbors,
            use_rep=rep_key,
            metric=metric,
            random_state=random_state,
            key_added="neighbors_oral_scgpt_unknown",
        )
        sc.tl.leiden(
            adata,
            resolution=resolution,
            random_state=random_state,
            key_added=key,
            neighbors_key="neighbors_oral_scgpt_unknown",
        )
        return key
    except Exception as exc:  # pragma: no cover - fallback for lean environments
        fallback = "oral_scgpt_unknown_kmeans"
        n_clusters = min(max(8, adata.n_obs // 600), 80)
        model = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            batch_size=8192,
            n_init=10,
        )
        adata.obs[fallback] = model.fit_predict(np.asarray(adata.obsm[rep_key])).astype(str)
        adata.uns[f"{fallback}_fallback_reason"] = repr(exc)
        return fallback


def _ensure_umap(adata: ad.AnnData, *, rep_key: str, random_state: int) -> None:
    if "X_umap" in adata.obsm:
        return
    if "neighbors_oral_scgpt_unknown" not in adata.uns:
        sc.pp.neighbors(
            adata,
            n_neighbors=25,
            use_rep=rep_key,
            metric="cosine",
            random_state=random_state,
            key_added="neighbors_oral_scgpt_unknown",
        )
    sc.tl.umap(adata, neighbors_key="neighbors_oral_scgpt_unknown", random_state=random_state)


def _as_bool(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values.fillna(False)
    return values.astype(str).str.lower().isin({"true", "1", "yes", "y"})


def _top_value(values: pd.Series) -> str:
    values = values.dropna().astype(str)
    if values.empty:
        return "NA"
    return str(values.value_counts().index[0])


def _top_fraction(values: pd.Series) -> float:
    values = values.dropna().astype(str)
    if values.empty:
        return float("nan")
    counts = values.value_counts()
    return float(counts.iloc[0] / counts.sum())


def _gene_lookup(adata: ad.AnnData) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for i, gene in enumerate(map(str, adata.var_names)):
        lookup.setdefault(gene.upper(), i)
    for column in ["gene_symbols", "gene_symbol", "gene_name", "feature_name", "gene_ids"]:
        if column in adata.var:
            for i, gene in enumerate(adata.var[column].astype(str)):
                lookup.setdefault(gene.upper(), i)
    return lookup


def _sample_nonzero_values(x: sparse.spmatrix | np.ndarray, n: int = 20000) -> np.ndarray:
    if sparse.issparse(x):
        return np.asarray(x.data[:n], dtype=float)
    return np.asarray(x).ravel()[:n].astype(float, copy=False)


def _prepare_lognorm_matrix(adata: ad.AnnData, *, assume_lognorm: bool = False):
    x = adata.X
    values = _sample_nonzero_values(x)
    non_integer = bool(values.size and not np.allclose(values, np.round(values), atol=1e-3))
    low_dynamic_range = bool(values.size and np.nanmax(values) < 50.0)
    use_as_is = assume_lognorm or (non_integer and low_dynamic_range)

    if sparse.issparse(x):
        out = x.tocsr().astype(np.float32, copy=True)
        if not use_as_is:
            sums = np.asarray(out.sum(axis=1)).ravel()
            scale = np.zeros_like(sums, dtype=np.float32)
            nonzero = sums > 0
            scale[nonzero] = 10000.0 / sums[nonzero]
            out = out.multiply(scale[:, None]).tocsr()
            out.data = np.log1p(out.data)
        return out, {"assumed_lognorm": bool(use_as_is), "sparse": True}

    out = np.asarray(x, dtype=np.float32).copy()
    if not use_as_is:
        sums = out.sum(axis=1)
        nonzero = sums > 0
        out[nonzero] = out[nonzero] / sums[nonzero, None] * 10000.0
        out = np.log1p(out)
    return out, {"assumed_lognorm": bool(use_as_is), "sparse": False}


def _add_marker_program_scores(
    adata: ad.AnnData,
    *,
    assume_lognorm: bool = False,
) -> tuple[object, pd.DataFrame]:
    x_lognorm, matrix_info = _prepare_lognorm_matrix(adata, assume_lognorm=assume_lognorm)
    lookup = _gene_lookup(adata)
    score_table = pd.DataFrame(index=adata.obs_names.astype(str))
    for program, genes in MARKER_PROGRAMS.items():
        idx = [lookup[gene.upper()] for gene in genes if gene.upper() in lookup]
        score_table[f"marker_score_{program}"] = 0.0
        score_table[f"marker_n_{program}"] = len(idx)
        if not idx:
            continue
        values = x_lognorm[:, idx]
        if sparse.issparse(values):
            score = np.asarray(values.mean(axis=1)).ravel()
        else:
            score = values.mean(axis=1)
        score_table[f"marker_score_{program}"] = np.asarray(score, dtype=np.float32)
    for column in score_table.columns:
        adata.obs[column] = score_table[column].to_numpy()
    adata.uns["oral_scgpt_discovery_expression_matrix"] = matrix_info
    return x_lognorm, score_table


def _label_like_fraction(values: pd.Series, pattern: str) -> float:
    values = values.dropna().astype(str)
    if values.empty:
        return float("nan")
    return float(values.str.contains(pattern, case=False, regex=True).mean())


def _safe_mean_bool(values: pd.Series) -> float:
    return float(_as_bool(values).mean())


def _cluster_summary(
    adata: ad.AnnData,
    *,
    cluster_key: str,
    sample_column: str,
    level: str,
) -> pd.DataFrame:
    obs = adata.obs.copy()
    score_col = f"oral_scgpt_unknown_score_{level}"
    flag_col = f"oral_scgpt_unknown_flag_{level}"
    conf_col = f"oral_scgpt_confidence_{level}"
    pred_level2 = "oral_scgpt_pred_level2"
    pred_level3 = "oral_scgpt_pred_level3"
    pred_level4 = "oral_scgpt_pred_level4"

    group = obs.groupby(cluster_key, observed=True)
    summary = pd.DataFrame({"n_cells": group.size()})
    if sample_column in obs:
        summary["top_sample"] = group[sample_column].agg(_top_value)
        summary["top_sample_fraction"] = group[sample_column].agg(_top_fraction)
    else:
        summary["top_sample"] = "NA"
        summary["top_sample_fraction"] = np.nan

    for pred_col in [pred_level2, pred_level3, pred_level4]:
        if pred_col in obs:
            short = pred_col.replace("oral_scgpt_pred_", "")
            summary[f"top_{short}"] = group[pred_col].agg(_top_value)
            summary[f"top_{short}_fraction"] = group[pred_col].agg(_top_fraction)

    if score_col in obs:
        summary[f"mean_unknown_score_{level}"] = group[score_col].mean()
        summary[f"median_unknown_score_{level}"] = group[score_col].median()
        summary[f"q90_unknown_score_{level}"] = group[score_col].quantile(0.9)
    if flag_col in obs:
        summary[f"unknown_fraction_{level}"] = group[flag_col].agg(_safe_mean_bool)
    if conf_col in obs:
        summary[f"median_confidence_{level}"] = group[conf_col].median()
        summary[f"mean_confidence_{level}"] = group[conf_col].mean()

    if pred_level2 in obs:
        summary["pred_epithelial_fraction"] = group[pred_level2].agg(
            lambda x: _label_like_fraction(x, r"epithelial|epi")
        )
    if pred_level3 in obs:
        summary["pred_basal_squamous_fraction"] = group[pred_level3].agg(
            lambda x: _label_like_fraction(x, r"basal|squamous|keratin|epi")
        )
    if pred_level4 in obs:
        summary["pred_malignant_or_basal_fraction"] = group[pred_level4].agg(
            lambda x: _label_like_fraction(x, r"malignant|basal|squamous|keratin")
        )

    marker_cols = [c for c in obs.columns if c.startswith("marker_score_")]
    for col in marker_cols:
        summary[f"mean_{col}"] = group[col].mean()

    return summary


def _zscore(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce")
    std = float(np.nanstd(x))
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0
    return (x - float(np.nanmean(x))) / std


def _percentile_rank(values: pd.Series, eligible: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=values.index, dtype=float)
    out.loc[eligible] = pd.to_numeric(values.loc[eligible], errors="coerce").rank(pct=True)
    return out


def _add_embedding_unknown_priority(
    adata: ad.AnnData,
    summary: pd.DataFrame,
    *,
    cluster_key: str,
    rep_key: str,
    level: str,
    min_cells: int,
) -> pd.DataFrame:
    """Add a multiplicative out-of-reference priority index.

    The score is intentionally objective and embedding-based. It uses no marker
    program weights and no UMAP coordinates.
    """

    if rep_key not in adata.obsm:
        return summary
    unknown_score_col = f"median_unknown_score_{level}"
    unknown_fraction_col = f"unknown_fraction_{level}"
    if unknown_score_col not in summary or unknown_fraction_col not in summary:
        return summary

    out = summary.copy()
    embedding = np.asarray(adata.obsm[rep_key], dtype=np.float32)
    mean = embedding.mean(axis=0, keepdims=True)
    std = embedding.std(axis=0, keepdims=True)
    std[std <= 0] = 1.0
    z = (embedding - mean) / std

    labels = adata.obs[cluster_key].astype(str).to_numpy()
    clusters = out.index.astype(str).to_numpy()
    centroids = []
    radii = []
    for cluster in clusters:
        mask = labels == cluster
        if not np.any(mask):
            centroids.append(np.full(z.shape[1], np.nan, dtype=np.float32))
            radii.append(np.nan)
            continue
        points = z[mask]
        centroid = points.mean(axis=0)
        radius = float(np.median(np.linalg.norm(points - centroid, axis=1)))
        centroids.append(centroid)
        radii.append(radius)

    centroid_matrix = np.vstack(centroids)
    radius_vector = np.asarray(radii, dtype=float)
    distances = np.sqrt(
        ((centroid_matrix[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2)
    )
    np.fill_diagonal(distances, np.inf)
    eligible = (out["n_cells"] >= min_cells) & np.isfinite(radius_vector)
    major = eligible.to_numpy()
    major_distances = distances.copy()
    major_distances[:, ~major] = np.inf
    np.fill_diagonal(major_distances, np.inf)
    nearest_idx = major_distances.argmin(axis=1)
    nearest_distance = major_distances[np.arange(out.shape[0]), nearest_idx]
    valid = np.isfinite(nearest_distance)

    nearest_cluster = np.array(["NA"] * out.shape[0], dtype=object)
    nearest_cluster[valid] = clusters[nearest_idx[valid]]
    gap_ratio = np.full(out.shape[0], np.nan, dtype=float)
    gap_ratio[valid] = nearest_distance[valid] / (
        radius_vector[valid] + radius_vector[nearest_idx[valid]] + 1e-9
    )

    out["embedding_median_radius"] = radius_vector
    out["embedding_compactness_inverse_radius"] = 1.0 / (radius_vector + 1e-9)
    out["embedding_nearest_major_cluster"] = nearest_cluster
    out["embedding_nearest_major_distance"] = nearest_distance
    out["embedding_gap_ratio"] = gap_ratio
    out["priority_pct_unknown_fraction"] = _percentile_rank(out[unknown_fraction_col], eligible)
    out["priority_pct_median_unknown"] = _percentile_rank(out[unknown_score_col], eligible)
    out["priority_pct_embedding_gap"] = _percentile_rank(out["embedding_gap_ratio"], eligible)
    out["priority_pct_embedding_compactness"] = _percentile_rank(
        out["embedding_compactness_inverse_radius"], eligible
    )
    parts = [
        "priority_pct_unknown_fraction",
        "priority_pct_median_unknown",
        "priority_pct_embedding_gap",
        "priority_pct_embedding_compactness",
    ]
    product = out[parts].prod(axis=1, skipna=False)
    out["unknown_priority_index"] = product ** (1.0 / len(parts))
    out.loc[~eligible, "unknown_priority_index"] = np.nan
    out["unknown_priority_rank"] = out["unknown_priority_index"].rank(
        method="min", ascending=False
    )
    q75 = out.loc[eligible, "unknown_priority_index"].quantile(0.75)
    out["candidate_embedding_unknown_priority_state"] = (
        eligible
        & (out[unknown_fraction_col] >= 0.5)
        & (out["unknown_priority_index"] >= q75)
    )
    out["unknown_priority_formula"] = (
        "geometric_mean(percentile unknown fraction, percentile median unknown score, "
        "percentile embedding gap ratio, percentile embedding compactness)"
    )
    return out.sort_values(
        ["unknown_priority_index", "candidate_priority_score", unknown_score_col, "n_cells"],
        ascending=[False, False, False, False],
        na_position="last",
    )


def _prioritize_clusters(summary: pd.DataFrame, *, level: str, min_cells: int) -> pd.DataFrame:
    out = summary.copy()
    unknown_col = f"median_unknown_score_{level}"
    unknown_fraction_col = f"unknown_fraction_{level}"
    epithelial = out.get("pred_epithelial_fraction", pd.Series(0.0, index=out.index)).fillna(0)
    basal = out.get("pred_basal_squamous_fraction", pd.Series(0.0, index=out.index)).fillna(0)
    malignant = out.get("pred_malignant_or_basal_fraction", pd.Series(0.0, index=out.index)).fillna(0)
    sample_enrichment = out.get("top_sample_fraction", pd.Series(0.0, index=out.index)).fillna(0)
    immune = out.get("mean_marker_score_immune", pd.Series(0.0, index=out.index)).fillna(0)
    stromal = out.get("mean_marker_score_stromal", pd.Series(0.0, index=out.index)).fillna(0)
    endothelial = out.get("mean_marker_score_endothelial", pd.Series(0.0, index=out.index)).fillna(0)
    neural = out.get("mean_marker_score_neuroepithelial", pd.Series(0.0, index=out.index)).fillna(0)
    marker_epi = out.get("mean_marker_score_epithelial", pd.Series(0.0, index=out.index)).fillna(0)
    lesion = out.get("mean_marker_score_lesion_squamous", pd.Series(0.0, index=out.index)).fillna(0)
    cycling = out.get("mean_marker_score_cycling", pd.Series(0.0, index=out.index)).fillna(0)

    out["epithelial_like_score"] = np.maximum.reduce(
        [epithelial.to_numpy(), basal.to_numpy(), malignant.to_numpy()]
    )
    out["candidate_priority_score"] = (
        _zscore(out.get(unknown_col, pd.Series(0.0, index=out.index))).fillna(0) * 1.6
        + out.get(unknown_fraction_col, pd.Series(0.0, index=out.index)).fillna(0) * 2.2
        + out["epithelial_like_score"].fillna(0) * 1.4
        + _zscore(marker_epi).fillna(0) * 0.5
        + _zscore(lesion).fillna(0) * 0.4
        + _zscore(neural).fillna(0) * 0.6
        + _zscore(cycling).fillna(0) * 0.2
        + sample_enrichment * 0.3
        - _zscore(immune).fillna(0) * 0.6
        - _zscore(stromal).fillna(0) * 0.4
        - _zscore(endothelial).fillna(0) * 0.4
    )

    unknown_q75 = out[unknown_col].quantile(0.75) if unknown_col in out else np.nan
    unknown_frac_q75 = (
        out[unknown_fraction_col].quantile(0.75) if unknown_fraction_col in out else np.nan
    )
    neural_q75 = (
        out["mean_marker_score_neuroepithelial"].quantile(0.75)
        if "mean_marker_score_neuroepithelial" in out
        else np.nan
    )
    epithelial_marker_median = (
        out["mean_marker_score_epithelial"].median()
        if "mean_marker_score_epithelial" in out
        else np.nan
    )

    enough_cells = out["n_cells"] >= min_cells
    high_unknown = out.get(unknown_col, pd.Series(-np.inf, index=out.index)) >= unknown_q75
    high_unknown_fraction = (
        out.get(unknown_fraction_col, pd.Series(0.0, index=out.index)) >= unknown_frac_q75
    )
    epithelial_like = out["epithelial_like_score"] >= 0.5
    epithelial_marker = out.get(
        "mean_marker_score_epithelial", pd.Series(0.0, index=out.index)
    ) >= epithelial_marker_median
    neural_high = out.get(
        "mean_marker_score_neuroepithelial", pd.Series(0.0, index=out.index)
    ) >= neural_q75
    lesion_marker = out.get(
        "mean_marker_score_lesion_squamous", pd.Series(0.0, index=out.index)
    ) >= out.get(
        "mean_marker_score_lesion_squamous", pd.Series(0.0, index=out.index)
    ).median()

    out["candidate_unknown_epithelial_state"] = (
        enough_cells
        & epithelial_like
        & (epithelial_marker | lesion_marker | neural_high)
        & (high_unknown | high_unknown_fraction)
    )
    out["candidate_neuroepithelial_like_state"] = (
        enough_cells & epithelial_like & neural_high & (high_unknown | high_unknown_fraction)
    )
    out["candidate_reason"] = np.where(
        out["candidate_neuroepithelial_like_state"],
        "high unknown, epithelial-like, neuroepithelial marker enriched",
        np.where(
            out["candidate_unknown_epithelial_state"],
            "high unknown, epithelial-like",
            "lower priority",
        ),
    )
    return out.sort_values(
        ["candidate_priority_score", unknown_col, "n_cells"],
        ascending=[False, False, False],
        na_position="last",
    )


def _mean_vector(x, mask: np.ndarray) -> np.ndarray:
    values = x[mask]
    if values.shape[0] == 0:
        return np.zeros(x.shape[1], dtype=np.float32)
    mean = values.mean(axis=0)
    if sparse.issparse(mean):
        mean = mean.A1
    else:
        mean = np.asarray(mean).ravel()
    return mean.astype(np.float32, copy=False)


def _pct_vector(x, mask: np.ndarray) -> np.ndarray:
    values = x[mask]
    if values.shape[0] == 0:
        return np.zeros(x.shape[1], dtype=np.float32)
    if sparse.issparse(values):
        pct = np.asarray((values > 0).mean(axis=0)).ravel()
    else:
        pct = (values > 0).mean(axis=0)
    return pct.astype(np.float32, copy=False)


def _rank_candidate_markers(
    adata: ad.AnnData,
    x_lognorm,
    prioritized: pd.DataFrame,
    *,
    cluster_key: str,
    max_candidate_clusters: int,
    n_top_markers: int,
) -> pd.DataFrame:
    candidate = prioritized[
        prioritized["candidate_unknown_epithelial_state"]
        | prioritized["candidate_neuroepithelial_like_state"]
    ]
    if candidate.empty:
        candidate = prioritized.head(max_candidate_clusters)
    else:
        candidate = candidate.head(max_candidate_clusters)

    clusters = adata.obs[cluster_key].astype(str).to_numpy()
    genes = np.asarray(adata.var_names.astype(str))
    rows = []
    for cluster in candidate.index.astype(str):
        mask = clusters == cluster
        if mask.sum() < 3 or (~mask).sum() < 3:
            continue
        mean_in = _mean_vector(x_lognorm, mask)
        mean_rest = _mean_vector(x_lognorm, ~mask)
        pct_in = _pct_vector(x_lognorm, mask)
        pct_rest = _pct_vector(x_lognorm, ~mask)
        delta = mean_in - mean_rest
        score = delta * np.maximum(pct_in, 1e-6)
        order = np.argsort(score)[::-1]
        kept = 0
        for idx in order:
            gene = str(genes[idx])
            gene_upper = gene.upper()
            if gene_upper.startswith(("MT-", "RPL", "RPS")):
                continue
            if pct_in[idx] < 0.05 and mean_in[idx] < 0.05:
                continue
            rows.append(
                {
                    "cluster": cluster,
                    "gene": gene,
                    "score": float(score[idx]),
                    "mean_log1p_in": float(mean_in[idx]),
                    "mean_log1p_rest": float(mean_rest[idx]),
                    "delta_mean_log1p": float(delta[idx]),
                    "pct_in": float(pct_in[idx]),
                    "pct_rest": float(pct_rest[idx]),
                }
            )
            kept += 1
            if kept >= n_top_markers:
                break
    return pd.DataFrame(rows)


def _palette(labels: list[str], other_label: str | None = None) -> list[str]:
    if set(labels).issubset({"False", "True"}) and labels:
        return ["#d0d0d0" if label == "False" else "#e41a1c" for label in labels]
    cmap = colormaps["hsv"].resampled(max(len(labels), 2))
    colors = [cmap(i) for i in range(len(labels))]
    hex_colors = [
        "#{:02x}{:02x}{:02x}".format(int(255 * c[0]), int(255 * c[1]), int(255 * c[2]))
        for c in colors
    ]
    if other_label and other_label in labels:
        hex_colors[labels.index(other_label)] = "#bdbdbd"
    return hex_colors


def _plot_categorical(
    adata: ad.AnnData,
    column: str,
    out_prefix: Path,
    *,
    top_n: int,
    point_size: float,
    font_size: float,
) -> None:
    if column not in adata.obs or "X_umap" not in adata.obsm:
        return
    values = adata.obs[column].astype("string").fillna("NA")
    counts = values.value_counts()
    plot_col = column
    categories = list(counts.index)
    if top_n > 0 and len(counts) > top_n:
        top = set(counts.head(top_n).index)
        plot_col = f"{column}_top{top_n}"
        values = pd.Series(np.where(values.isin(top), values.astype(str), "Other"), index=adata.obs_names)
        categories = list(counts.head(top_n).index) + ["Other"]
    adata.obs[plot_col] = pd.Categorical(values.astype(str), categories=categories)
    adata.uns[f"{plot_col}_colors"] = _palette(categories, other_label="Other")
    with plt.rc_context({"figure.figsize": (22, 20), "figure.dpi": 160}):
        ax = sc.pl.umap(
            adata,
            color=plot_col,
            legend_loc="on data",
            legend_fontsize=font_size,
            legend_fontoutline=2,
            size=point_size,
            frameon=False,
            title=plot_col,
            show=False,
        )
        fig = ax.figure
        fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


def _plot_continuous(
    adata: ad.AnnData,
    column: str,
    out_prefix: Path,
    *,
    point_size: float,
) -> None:
    if column not in adata.obs or "X_umap" not in adata.obsm:
        return
    with plt.rc_context({"figure.figsize": (12, 10), "figure.dpi": 160}):
        ax = sc.pl.umap(
            adata,
            color=column,
            cmap="magma",
            size=point_size,
            frameon=False,
            title=column,
            show=False,
        )
        fig = ax.figure
        fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


def _plot_marker_dotplot(
    adata: ad.AnnData,
    x_lognorm,
    cluster_key: str,
    out_prefix: Path,
    *,
    max_cells: int,
    random_state: int,
) -> None:
    lookup = _gene_lookup(adata)
    marker_dict: dict[str, list[str]] = {}
    for program, genes in MARKER_PROGRAMS.items():
        present = [str(adata.var_names[lookup[g.upper()]]) for g in genes if g.upper() in lookup]
        if present:
            marker_dict[program] = list(dict.fromkeys(present))
    if not marker_dict:
        return
    plot_adata = ad.AnnData(X=x_lognorm, obs=adata.obs[[cluster_key]].copy(), var=adata.var.copy())
    if max_cells and plot_adata.n_obs > max_cells:
        sc.pp.subsample(plot_adata, n_obs=max_cells, random_state=random_state)
    with plt.rc_context({"figure.figsize": (18, 8), "figure.dpi": 160}):
        dp = sc.pl.dotplot(
            plot_adata,
            var_names=marker_dict,
            groupby=cluster_key,
            standard_scale="var",
            dendrogram=False,
            show=False,
        )
        fig = dp["mainplot_ax"].figure if isinstance(dp, dict) else plt.gcf()
        fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    out = df.copy()
    for column in out.columns:
        if pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
        else:
            out[column] = out[column].map(lambda x: "" if pd.isna(x) else str(x))
    headers = [str(c) for c in out.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in out.iterrows():
        values = [str(row[c]).replace("|", "\\|") for c in out.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _write_report(
    out_path: Path,
    *,
    h5ad: str,
    rep_key: str,
    cluster_key: str,
    level: str,
    prioritized: pd.DataFrame,
    marker_table: pd.DataFrame,
    outputs: dict[str, str],
) -> None:
    top = prioritized.head(12).reset_index()
    top_cluster_col = top.columns[0]
    top = top.rename(columns={top_cluster_col: "cluster"})
    candidate = prioritized[
        prioritized["candidate_unknown_epithelial_state"]
        | prioritized["candidate_neuroepithelial_like_state"]
    ].head(12)
    lines = [
        "# Oral scGPT Unknown Discovery Report",
        "",
        f"- Input h5ad: `{h5ad}`",
        f"- Embedding key: `{rep_key}`",
        f"- Cluster key: `{cluster_key}`",
        f"- Unknown level: `{level}`",
        "",
        "## Top Priority Clusters",
        "",
        top[
            [
                col
                for col in [
                    "cluster",
                    "n_cells",
                    "top_sample",
                    "top_sample_fraction",
                    "unknown_priority_index",
                    "unknown_priority_rank",
                    f"median_unknown_score_{level}",
                    f"unknown_fraction_{level}",
                    "embedding_gap_ratio",
                    "embedding_median_radius",
                    "top_level2",
                    "top_level3",
                    "top_level4",
                    "candidate_reason",
                ]
                if col in top.columns
            ]
        ].pipe(_markdown_table),
        "",
        "## Candidate Unknown Epithelial States",
        "",
    ]
    if candidate.empty:
        lines.append("No cluster passed the candidate unknown epithelial state heuristic.")
    else:
        candidate_table = candidate.reset_index()
        candidate_cluster_col = candidate_table.columns[0]
        candidate_table = candidate_table.rename(columns={candidate_cluster_col: "cluster"})
        lines.append(
            candidate_table[
                [
                    "cluster",
                    "n_cells",
                    "top_sample",
                    f"median_unknown_score_{level}",
                    f"unknown_fraction_{level}",
                    "top_level4",
                    "candidate_reason",
                ]
            ]
            .pipe(_markdown_table)
        )
    if not marker_table.empty:
        lines.extend(
            [
                "",
                "## Candidate Top Markers",
                "",
                marker_table.groupby("cluster", observed=True)
                .head(8)[["cluster", "gene", "delta_mean_log1p", "pct_in", "pct_rest"]]
                .pipe(_markdown_table),
            ]
        )
    lines.extend(["", "## Output Files", ""])
    for name, value in outputs.items():
        lines.append(f"- {name}: `{value}`")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def discover_unknown_states(
    *,
    h5ad: str,
    outdir: str,
    prediction_table: str | None = None,
    rep_key: str | None = None,
    cluster_key: str | None = None,
    level: str = "level4",
    sample_column: str = "sample_id_raw",
    n_neighbors: int = 25,
    resolution: float = 1.0,
    metric: str = "cosine",
    random_state: int = 0,
    min_cells: int = 20,
    top_n_labels: int = 35,
    max_candidate_clusters: int = 12,
    n_top_markers: int = 30,
    point_size: float = 7.0,
    font_size: float = 7.0,
    assume_lognorm: bool = False,
    write_annotated_h5ad: bool = True,
) -> Path:
    out = Path(outdir)
    figures = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(h5ad)
    _merge_prediction_table(adata, prediction_table)
    rep = _detect_rep_key(adata, rep_key)
    cluster = _ensure_cluster_key(
        adata,
        rep_key=rep,
        cluster_key=cluster_key,
        n_neighbors=n_neighbors,
        resolution=resolution,
        metric=metric,
        random_state=random_state,
    )
    _ensure_umap(adata, rep_key=rep, random_state=random_state)
    x_lognorm, marker_scores = _add_marker_program_scores(adata, assume_lognorm=assume_lognorm)

    summary = _cluster_summary(adata, cluster_key=cluster, sample_column=sample_column, level=level)
    prioritized = _prioritize_clusters(summary, level=level, min_cells=min_cells)
    prioritized = _add_embedding_unknown_priority(
        adata,
        prioritized,
        cluster_key=cluster,
        rep_key=rep,
        level=level,
        min_cells=min_cells,
    )
    marker_table = _rank_candidate_markers(
        adata,
        x_lognorm,
        prioritized,
        cluster_key=cluster,
        max_candidate_clusters=max_candidate_clusters,
        n_top_markers=n_top_markers,
    )

    cluster_summary_path = out / "unknown_discovery_cluster_summary.tsv"
    candidate_cluster_path = out / "unknown_discovery_candidate_clusters.tsv"
    marker_path = out / "unknown_discovery_candidate_markers.tsv"
    marker_score_path = out / "unknown_discovery_marker_scores.csv"
    report_path = out / "unknown_discovery_report.md"

    adata.obs["oral_scgpt_candidate_unknown_epithelial_state"] = adata.obs[cluster].astype(str).isin(
        prioritized.index[
            prioritized["candidate_unknown_epithelial_state"]
        ].astype(str)
    )
    adata.obs["oral_scgpt_candidate_neuroepithelial_like_state"] = adata.obs[
        cluster
    ].astype(str).isin(
        prioritized.index[
            prioritized["candidate_neuroepithelial_like_state"]
        ].astype(str)
    )
    if "unknown_priority_index" in prioritized:
        priority = prioritized["unknown_priority_index"].to_dict()
        priority_rank = prioritized["unknown_priority_rank"].to_dict()
        priority_candidate = prioritized["candidate_embedding_unknown_priority_state"].to_dict()
        cluster_values = adata.obs[cluster].astype(str)
        adata.obs[f"oral_scgpt_unknown_priority_index_{level}"] = (
            cluster_values.map(priority).astype(float).to_numpy()
        )
        adata.obs[f"oral_scgpt_unknown_priority_rank_{level}"] = (
            cluster_values.map(priority_rank).astype(float).to_numpy()
        )
        adata.obs[f"oral_scgpt_candidate_embedding_unknown_priority_state_{level}"] = (
            cluster_values.map(priority_candidate).fillna(False).astype(bool).to_numpy()
        )

    cell_table = adata.obs.copy()
    cell_table.insert(0, "obs_name", adata.obs_names.astype(str))
    cell_table_path = out / "unknown_discovery_cell_table.csv"
    cell_table.to_csv(cell_table_path, index=False)
    prioritized.to_csv(cluster_summary_path, sep="\t")
    prioritized[
        prioritized["candidate_unknown_epithelial_state"]
        | prioritized["candidate_neuroepithelial_like_state"]
    ].to_csv(candidate_cluster_path, sep="\t")
    marker_table.to_csv(marker_path, sep="\t", index=False)
    marker_scores.reset_index(names="obs_name").to_csv(marker_score_path, index=False)

    _plot_categorical(
        adata,
        cluster,
        figures / "umap_unknown_discovery_clusters",
        top_n=0,
        point_size=point_size,
        font_size=font_size,
    )
    for col in [
        sample_column,
        "oral_scgpt_pred_level2",
        "oral_scgpt_pred_level3",
        "oral_scgpt_pred_level4",
        f"oral_scgpt_unknown_flag_{level}",
        "oral_scgpt_candidate_unknown_epithelial_state",
        "oral_scgpt_candidate_neuroepithelial_like_state",
        f"oral_scgpt_candidate_embedding_unknown_priority_state_{level}",
    ]:
        _plot_categorical(
            adata,
            col,
            figures / f"umap_{col}",
            top_n=top_n_labels,
            point_size=point_size,
            font_size=font_size,
        )
    for col in [
        f"oral_scgpt_unknown_score_{level}",
        f"oral_scgpt_confidence_{level}",
        "marker_score_epithelial",
        "marker_score_basal",
        "marker_score_lesion_squamous",
        "marker_score_neuroepithelial",
        "marker_score_cycling",
        "marker_score_immune",
        "marker_score_stromal",
        f"oral_scgpt_unknown_priority_index_{level}",
    ]:
        _plot_continuous(adata, col, figures / f"umap_{col}", point_size=point_size)
    _plot_marker_dotplot(
        adata,
        x_lognorm,
        cluster,
        figures / "unknown_discovery_marker_program_dotplot",
        max_cells=12000,
        random_state=random_state,
    )

    annotated_path = out / "unknown_discovery_annotated.h5ad"
    if write_annotated_h5ad:
        adata.write_h5ad(annotated_path, compression="gzip")

    outputs = {
        "cell_table": str(cell_table_path),
        "cluster_summary": str(cluster_summary_path),
        "candidate_clusters": str(candidate_cluster_path),
        "candidate_markers": str(marker_path),
        "marker_scores": str(marker_score_path),
        "figures": str(figures),
    }
    if write_annotated_h5ad:
        outputs["annotated_h5ad"] = str(annotated_path)
    _write_report(
        report_path,
        h5ad=h5ad,
        rep_key=rep,
        cluster_key=cluster,
        level=level,
        prioritized=prioritized,
        marker_table=marker_table,
        outputs=outputs,
    )
    _json_dump(
        out / "unknown_discovery_config.json",
        {
            "h5ad": h5ad,
            "prediction_table": prediction_table,
            "rep_key": rep,
            "cluster_key": cluster,
            "level": level,
            "sample_column": sample_column,
            "n_neighbors": n_neighbors,
            "resolution": resolution,
            "metric": metric,
            "random_state": random_state,
            "min_cells": min_cells,
            "top_n_labels": top_n_labels,
            "max_candidate_clusters": max_candidate_clusters,
            "n_top_markers": n_top_markers,
            "assume_lognorm": assume_lognorm,
        },
    )
    print(report_path)
    return report_path
