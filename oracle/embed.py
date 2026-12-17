"""Query embedding helpers for oral-adapted scGPT models."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scanpy as sc
from scipy import sparse

from .features import matrix_path_from_layer
from .h5ad_io import h5ad_shape, read_csr_rows, read_var_names
from .scgpt_backend import embed_sparse_matrix


def _json_dump(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _query_matrix_layer(h5ad: str, matrix_layer: str) -> str:
    matrix_path = matrix_path_from_layer(matrix_layer)
    with h5py.File(h5ad, "r") as handle:
        if matrix_path == "X" or matrix_path in handle:
            return matrix_layer
        if matrix_path == "layers/counts" and "X" in handle:
            return "X"
    return matrix_layer


def _read_matrix_rows(h5ad: str, matrix_layer: str, rows: np.ndarray) -> sparse.csr_matrix:
    matrix_path = matrix_path_from_layer(matrix_layer)
    try:
        return read_csr_rows(h5ad, matrix_path, rows)
    except TypeError:
        adata = ad.read_h5ad(h5ad)
        if matrix_layer in {"X", ".X"}:
            x = adata.X[rows]
        elif matrix_layer.startswith("layers/"):
            x = adata.layers[matrix_layer.split("/", 1)[1]][rows]
        else:
            x = adata.layers[matrix_layer][rows]
        if sparse.issparse(x):
            return x.tocsr().astype(np.float32)
        return sparse.csr_matrix(np.asarray(x, dtype=np.float32))


def embed_query_h5ad(
    *,
    h5ad: str,
    out_h5ad: str,
    model_dir: str,
    embedding_key: str = "X_oracle",
    matrix_layer: str = "counts",
    batch_size: int = 128,
    max_length: int = 1200,
    device: str = "cuda",
    use_fast_transformer: bool = False,
    num_workers: int = 0,
    compute_umap: bool = True,
    neighbors: int = 25,
    metric: str = "cosine",
    min_dist: float = 0.35,
    random_state: int = 100,
    max_cells: int | None = None,
    make_obs_names_unique: bool = False,
    out_stats_json: str | None = None,
) -> Path:
    matrix_layer = _query_matrix_layer(h5ad, matrix_layer)
    n_cells = h5ad_shape(h5ad)[0]
    rows = np.arange(n_cells, dtype=np.int64)
    if max_cells is not None and max_cells > 0:
        rows = rows[:max_cells]

    x = _read_matrix_rows(h5ad, matrix_layer, rows)
    var_names = read_var_names(h5ad)
    embedding, stats = embed_sparse_matrix(
        x,
        var_names,
        model_dir=model_dir,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        use_fast_transformer=use_fast_transformer,
        num_workers=num_workers,
    )

    adata = ad.read_h5ad(h5ad)
    if max_cells is not None and max_cells > 0:
        adata = adata[:max_cells].copy()
    if make_obs_names_unique:
        adata.obs_names_make_unique()
    adata.obsm[embedding_key] = embedding.astype(np.float32, copy=False)
    if compute_umap:
        sc.pp.neighbors(
            adata,
            n_neighbors=neighbors,
            use_rep=embedding_key,
            metric=metric,
            random_state=random_state,
            key_added=f"neighbors_{embedding_key}",
        )
        sc.tl.umap(
            adata,
            neighbors_key=f"neighbors_{embedding_key}",
            min_dist=min_dist,
            random_state=random_state,
        )

    stats.update(
        {
            "h5ad": h5ad,
            "out_h5ad": out_h5ad,
            "model_dir": model_dir,
            "embedding_key": embedding_key,
            "matrix_layer": matrix_layer,
            "batch_size": batch_size,
            "max_length": max_length,
            "device": device,
            "use_fast_transformer": use_fast_transformer,
            "compute_umap": compute_umap,
            "neighbors": neighbors,
            "metric": metric,
            "min_dist": min_dist,
            "random_state": random_state,
            "max_cells": max_cells,
            "make_obs_names_unique": make_obs_names_unique,
        }
    )
    adata.uns[f"{embedding_key}_oral_scgpt_embedding"] = stats

    out_path = Path(out_h5ad)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path, compression="gzip")
    stats_path = Path(out_stats_json) if out_stats_json else out_path.with_suffix(".stats.json")
    _json_dump(stats_path, stats)
    print(out_path)
    print(stats_path)
    return out_path
