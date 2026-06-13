"""Feature builders for oral annotation artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

from .h5ad_io import matrix_shape, read_csr_rows, read_var_names


def matrix_path_from_layer(matrix_layer: str) -> str:
    if matrix_layer in {"X", ".X"}:
        return "X"
    if matrix_layer.startswith("layers/"):
        return matrix_layer
    return f"layers/{matrix_layer}"


def normalize_log1p_csr(
    x: sparse.csr_matrix,
    *,
    normalize_total: float | None = 10000.0,
    log1p: bool = True,
) -> sparse.csr_matrix:
    x = x.astype(np.float32, copy=False).tocsr(copy=True)
    if normalize_total is not None and normalize_total > 0:
        row_sums = np.asarray(x.sum(axis=1)).ravel()
        scale = np.zeros_like(row_sums, dtype=np.float32)
        nonzero = row_sums > 0
        scale[nonzero] = float(normalize_total) / row_sums[nonzero]
        x = x.multiply(scale[:, None]).tocsr()
    if log1p:
        x.data = np.log1p(x.data, dtype=np.float32)
    return x


def read_expression_features(
    h5ad: str | Path,
    rows: np.ndarray,
    *,
    target_genes: list[str] | None = None,
    matrix_layer: str = "counts",
    normalize_total: float | None = 10000.0,
    log1p: bool = True,
) -> tuple[sparse.csr_matrix, dict[str, int]]:
    matrix_path = matrix_path_from_layer(matrix_layer)
    source_genes = read_var_names(h5ad)
    source_shape = matrix_shape(h5ad, matrix_path)
    if len(source_genes) != source_shape[1]:
        raise ValueError(
            f"var gene count ({len(source_genes)}) does not match {matrix_path} columns ({source_shape[1]})"
        )

    source_to_target = None
    n_target_cols = source_shape[1]
    n_matched = source_shape[1]
    if target_genes is not None:
        source_lookup = {gene: i for i, gene in enumerate(source_genes)}
        source_to_target = np.full(source_shape[1], -1, dtype=np.int64)
        n_matched = 0
        for target_i, gene in enumerate(target_genes):
            source_i = source_lookup.get(gene)
            if source_i is not None:
                source_to_target[source_i] = target_i
                n_matched += 1
        n_target_cols = len(target_genes)

    x = read_csr_rows(
        h5ad,
        matrix_path,
        rows,
        source_to_target=source_to_target,
        n_target_cols=n_target_cols,
        dtype=np.float32,
    )
    x = normalize_log1p_csr(x, normalize_total=normalize_total, log1p=log1p)
    return x, {
        "n_source_genes": int(source_shape[1]),
        "n_target_genes": int(n_target_cols),
        "n_matched_genes": int(n_matched),
    }
