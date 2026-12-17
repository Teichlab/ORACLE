# ORACLE

ORACLE (Oral Reference Atlas for Cell Learning and Embedding) is research software for oral and craniofacial single-cell analysis trained on the Human Oral and Craniofacial Atlas ([HOCA](https://github.com/Teichlab/HOCA)).

ORACLE provides an oral-adapted scGPT model trained across all 154 Level-4 HOCA cell types, generating 512-dimensional `X_oracle` cell embeddings, hierarchical Level 1–4 annotations (`tumor` and `non_tumor` label policies), and calibrated `1 - MSP` (one minus maximum softmax probability) uncertainty scores.

Pretrained model weights are distributed as a GitHub Release asset. Processed reference H5ADs are hosted on [CZ CELLxGENE](https://cellxgene.cziscience.com/collections/0893e923-e586-48d2-a5df-28a86adde693), and manuscript validation and application notebooks (`Figure 6`, `Supplementary Figures 14–15`) are in [`Teichlab/HOCA/notebooks/07_oracle`](https://github.com/Teichlab/HOCA/tree/main/notebooks/07_oracle).

> Status: research software. ORACLE is not a clinical or diagnostic tool, and outputs should be interpreted with appropriate biological validation.

## Features

- **512-dimensional oral-adapted scGPT embeddings (`X_oracle`)** from raw non-negative integer counts.
- **Hierarchical Level 1–4 annotation** across 154 HOCA Level-4 cell types (`tumor` policy) or 137 non-tumour cell types (`non_tumor` policy).
- **Calibrated `1 - MSP` uncertainty scoring** (`oral_scgpt_uncertainty_score_level4` / `oral_scgpt_uncertainty_flag_level4`) with mode- and level-specific thresholds calibrated on the internal 90/10 validation split.
- **Training and evaluation scripts** under `scripts/training/`.

## Installation

Use Python 3.10–3.13 with PyTorch and `scgpt`.

```bash
git clone https://github.com/Teichlab/ORACLE.git
cd ORACLE
python -m pip install -e .
```

Download and verify the pretrained model bundle:

```bash
oracle download-model
```

By default this installs the bundle into `~/.cache/oracle/models/oracle`. You can also set `ORACLE_MODEL_DIR=/path/to/bundle` or pass `--bundle /path/to/bundle` directly.

## Quick Start

Inspect the installed model bundle:

```bash
oracle info
```

Run ORACLE on a query AnnData file (raw integer UMI counts in `.X` or `.layers["counts"]`):

```bash
oracle run-query \
  --h5ad query.h5ad \
  --outdir oracle_query_output \
  --label-policy tumor \
  --matrix-layer X
```

Use `--label-policy non_tumor` for non-malignant oral/salivary tissues. Outputs include `ORACLE_predictions.tsv.gz`, `query_oracle_annotated.h5ad` (with `obsm["X_oracle"]` and hierarchical L1–L4 predictions, confidences and uncertainty scores), and optional high-uncertainty cluster discovery under `unknown_discovery/` (disable with `--skip-discovery`).

## Python API

```python
import anndata as ad
from oracle.bundle import HOCAClassifier

adata = ad.read_h5ad("query.h5ad")
clf = HOCAClassifier("~/.cache/oracle/models/oracle", device="cuda")
predictions, probabilities, embeddings = clf.predict(
    counts=adata.X,
    gene_names=adata.var_names.to_numpy(),
    mode="non_tumor",
    seed=100,
)
```

## Development & Tests

```bash
python -m pip install -e ".[dev]"
pytest
```

## License

Apache License 2.0. See [LICENSE.md](LICENSE.md).
