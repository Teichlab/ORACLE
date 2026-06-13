"""Reference inspection command."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .filtering import filter_reference_obs, label_support
from .h5ad_io import h5ad_shape, list_group_keys, obsm_shape, read_obs_columns
from .schema import CONTEXT_COLUMNS, PROVENANCE_COLUMNS, get_schema


def inspect_reference(h5ad: str, mode: str, outdir: str) -> Path:
    schema = get_schema(mode)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    obs_cols = list_group_keys(h5ad, "obs")
    var_cols = list_group_keys(h5ad, "var")
    obsm_keys = list_group_keys(h5ad, "obsm")
    layer_keys = list_group_keys(h5ad, "layers")
    columns = list(schema.label_columns.values())
    columns += [c for c in CONTEXT_COLUMNS + PROVENANCE_COLUMNS if c in obs_cols]
    obs = read_obs_columns(h5ad, columns)
    keep, filtering_summary = filter_reference_obs(obs, schema)
    support = label_support(obs, schema, keep)

    summary = {
        "h5ad": h5ad,
        "mode": mode,
        "shape": list(h5ad_shape(h5ad)),
        "obs_columns": obs_cols,
        "var_columns": var_cols,
        "obsm_keys": obsm_keys,
        "layers": layer_keys,
        "label_columns": schema.label_columns,
        "n_cells_after_filtering": int(keep.sum()),
        "obsm_shapes": {
            key: list(obsm_shape(h5ad, key))
            for key in obsm_keys
            if key.startswith("X_")
        },
        "top_values": {},
    }
    for column in columns:
        counts = Counter(obs[column].astype(str))
        summary["top_values"][column] = counts.most_common(25)

    (out / "inspect_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    filtering_summary.to_csv(out / "filtering_summary.tsv", sep="\t", index=False)
    support.to_csv(out / "label_support.tsv", sep="\t", index=False)
    return out

