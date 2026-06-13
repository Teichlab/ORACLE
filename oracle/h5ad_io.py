"""Small H5AD readers optimized for metadata, embeddings, and sparse counts."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


def decode_value(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def h5ad_shape(path: str | Path) -> tuple[int, int]:
    with h5py.File(path, "r") as handle:
        x = handle["X"]
        if isinstance(x, h5py.Dataset):
            return tuple(int(v) for v in x.shape)  # type: ignore[return-value]
        shape = x.attrs.get("shape")
        if shape is None:
            raise ValueError(f"Could not determine X shape for {path}")
        return tuple(int(v) for v in shape)  # type: ignore[return-value]


def _matrix_object(handle: h5py.File, matrix_path: str) -> h5py.Dataset | h5py.Group:
    if matrix_path == "X":
        return handle["X"]
    if matrix_path.startswith("layers/"):
        return handle[matrix_path]
    raise ValueError(f"Unsupported matrix path {matrix_path!r}; use 'X' or 'layers/<name>'")


def matrix_shape(path: str | Path, matrix_path: str = "X") -> tuple[int, int]:
    with h5py.File(path, "r") as handle:
        obj = _matrix_object(handle, matrix_path)
        if isinstance(obj, h5py.Dataset):
            return tuple(int(v) for v in obj.shape)  # type: ignore[return-value]
        shape = obj.attrs.get("shape")
        if shape is None:
            raise ValueError(f"Could not determine shape for {matrix_path} in {path}")
        return tuple(int(v) for v in shape)  # type: ignore[return-value]


def read_csr_rows(
    path: str | Path,
    matrix_path: str,
    rows: np.ndarray,
    *,
    source_to_target: np.ndarray | None = None,
    n_target_cols: int | None = None,
    dtype: np.dtype | type = np.float32,
) -> sparse.csr_matrix:
    """Read selected rows from an AnnData CSR matrix.

    AnnData stores large sparse matrices as HDF5 groups. Backed fancy indexing can
    be very slow for random rows, so this reads the CSR row slices directly.
    ``source_to_target`` optionally remaps source gene indices into an artifact's
    target gene order, leaving missing genes as all-zero columns.
    """

    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1:
        raise ValueError("rows must be one-dimensional")
    order = np.argsort(rows)
    sorted_rows = rows[order]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))

    with h5py.File(path, "r") as handle:
        obj = _matrix_object(handle, matrix_path)
        if not isinstance(obj, h5py.Group) or obj.attrs.get("encoding-type") != "csr_matrix":
            raise TypeError(f"{matrix_path!r} is not an AnnData CSR matrix")

        shape = tuple(int(v) for v in obj.attrs["shape"])
        n_cols = int(n_target_cols if n_target_cols is not None else shape[1])
        data_ds = obj["data"]
        indices_ds = obj["indices"]
        indptr = np.asarray(obj["indptr"][:], dtype=np.int64)
        starts = indptr[sorted_rows]
        ends = indptr[sorted_rows + 1]

        if source_to_target is None:
            lengths = ends - starts
            out_indptr = np.empty(len(sorted_rows) + 1, dtype=np.int64)
            out_indptr[0] = 0
            np.cumsum(lengths, out=out_indptr[1:])
            nnz = int(out_indptr[-1])
            data = np.empty(nnz, dtype=dtype)
            indices = np.empty(nnz, dtype=np.int32)
            if len(sorted_rows) > 100:
                row_blocks = sorted_rows // 2048
                group_starts = np.r_[0, np.flatnonzero(np.diff(row_blocks)) + 1]
                group_ends = np.r_[group_starts[1:], len(sorted_rows)]
                for group_start, group_end in zip(group_starts, group_ends, strict=True):
                    span_start = int(starts[group_start])
                    span_end = int(ends[group_end - 1])
                    data_block = np.asarray(data_ds[span_start:span_end], dtype=dtype)
                    index_block = np.asarray(indices_ds[span_start:span_end], dtype=np.int32)
                    for i in range(group_start, group_end):
                        row = sorted_rows[i]
                        if row < 0 or row >= shape[0]:
                            raise IndexError(
                                f"Row {row} out of bounds for matrix with {shape[0]} rows"
                            )
                        src_start = int(starts[i] - span_start)
                        src_end = int(ends[i] - span_start)
                        dst_start = int(out_indptr[i])
                        dst_end = int(out_indptr[i + 1])
                        data[dst_start:dst_end] = data_block[src_start:src_end]
                        indices[dst_start:dst_end] = index_block[src_start:src_end]
            else:
                write_at = 0
                for i, (row, start, end) in enumerate(zip(sorted_rows, starts, ends, strict=True)):
                    if row < 0 or row >= shape[0]:
                        raise IndexError(
                            f"Row {row} out of bounds for matrix with {shape[0]} rows"
                        )
                    length = int(end - start)
                    next_at = write_at + length
                    data[write_at:next_at] = data_ds[int(start) : int(end)]
                    indices[write_at:next_at] = indices_ds[int(start) : int(end)]
                    write_at = next_at
        else:
            data_parts: list[np.ndarray] = []
            index_parts: list[np.ndarray] = []
            out_indptr = np.empty(len(sorted_rows) + 1, dtype=np.int64)
            out_indptr[0] = 0
            nnz = 0
            for i, (row, start, end) in enumerate(zip(sorted_rows, starts, ends, strict=True)):
                if row < 0 or row >= shape[0]:
                    raise IndexError(f"Row {row} out of bounds for matrix with {shape[0]} rows")
                row_data = np.asarray(data_ds[int(start) : int(end)], dtype=dtype)
                row_indices = np.asarray(indices_ds[int(start) : int(end)], dtype=np.int64)
                mapped = source_to_target[row_indices]
                keep = mapped >= 0
                row_data = row_data[keep]
                row_indices = mapped[keep].astype(np.int32, copy=False)
                data_parts.append(row_data)
                index_parts.append(row_indices)
                nnz += len(row_indices)
                out_indptr[i + 1] = nnz

            if nnz:
                data = np.concatenate(data_parts).astype(dtype, copy=False)
                indices = np.concatenate(index_parts).astype(np.int32, copy=False)
            else:
                data = np.array([], dtype=dtype)
                indices = np.array([], dtype=np.int32)
    x = sparse.csr_matrix((data, indices, out_indptr), shape=(len(sorted_rows), n_cols))
    return x[inverse]


def list_group_keys(path: str | Path, group: str) -> list[str]:
    with h5py.File(path, "r") as handle:
        return list(handle[group].keys()) if group in handle else []


def read_var_names(path: str | Path) -> list[str]:
    with h5py.File(path, "r") as handle:
        var = handle["var"]
        index_key = decode_value(var.attrs.get("_index", "_index"))
        if index_key in var:
            values = var[index_key][:]
        elif "_index" in var:
            values = var["_index"][:]
        else:
            return np.arange(h5ad_shape(path)[1]).astype(str).tolist()
    return [decode_value(value) for value in values]


def read_obs_column(path: str | Path, column: str) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        if column not in handle["obs"]:
            raise KeyError(f"Column {column!r} not found in obs")
        obj = handle["obs"][column]
        if isinstance(obj, h5py.Group) and "codes" in obj and "categories" in obj:
            codes = obj["codes"][:]
            categories = np.array([decode_value(v) for v in obj["categories"][:]], dtype=object)
            out = np.empty(codes.shape[0], dtype=object)
            valid = (codes >= 0) & (codes < len(categories))
            out[valid] = categories[codes[valid]]
            out[~valid] = None
            return out
        if isinstance(obj, h5py.Dataset):
            return np.array([decode_value(v) for v in obj[:]], dtype=object)
        raise TypeError(f"Unsupported obs storage for column {column!r}: {type(obj)!r}")


def read_obs_columns(path: str | Path, columns: Iterable[str]) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as handle:
        available = set(handle["obs"].keys())
    for column in columns:
        if column in available:
            data[column] = read_obs_column(path, column)
    return pd.DataFrame(data)


def read_index(path: str | Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        index_key = decode_value(obs.attrs.get("_index", "_index"))
        if index_key in obs:
            values = obs[index_key][:]
        elif "_index" in obs:
            values = obs["_index"][:]
        else:
            return np.arange(h5ad_shape(path)[0]).astype(str)
    return np.array([decode_value(value) for value in values], dtype=object)


def obsm_shape(path: str | Path, key: str) -> tuple[int, int]:
    with h5py.File(path, "r") as handle:
        obj = handle["obsm"][key]
        if isinstance(obj, h5py.Dataset):
            return tuple(int(v) for v in obj.shape)  # type: ignore[return-value]
        if isinstance(obj, h5py.Group) and "data" in obj:
            data = obj["data"]
            return tuple(int(v) for v in data.shape)  # type: ignore[return-value]
        raise TypeError(f"Unsupported obsm storage for {key!r}: {type(obj)!r}")


def read_obsm_rows(path: str | Path, key: str, rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1:
        raise ValueError("rows must be one-dimensional")
    order = np.argsort(rows)
    sorted_rows = rows[order]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    with h5py.File(path, "r") as handle:
        obj = handle["obsm"][key]
        if isinstance(obj, h5py.Dataset):
            data = obj[sorted_rows, :]
        elif isinstance(obj, h5py.Group) and "data" in obj:
            data = obj["data"][sorted_rows, :]
        else:
            raise TypeError(f"Unsupported obsm storage for {key!r}: {type(obj)!r}")
    return np.asarray(data)[inverse]
