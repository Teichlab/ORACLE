"""ORACLE scGPT bundle inference with hierarchical L1-L4 labels and calibrated 1-MSP uncertainty."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp


class HOCAClassifier:
    """Fixed ORACLE scGPT encoder + classification decoder with hierarchical L1-L4 outputs and 1-MSP uncertainty."""

    def __init__(self, bundle: str | Path, device: str = "cuda") -> None:
        import torch
        from scgpt.model import TransformerModel
        from scgpt.tokenizer import GeneVocab

        self.bundle = Path(bundle).expanduser().resolve()
        self.device = device
        self.manifest = json.loads((self.bundle / "MODEL_MANIFEST.json").read_text(encoding="utf-8"))
        for name, expected in self.manifest["sha256"].items():
            observed = hashlib.sha256((self.bundle / name).read_bytes()).hexdigest()
            if observed != expected:
                raise ValueError(f"Checksum mismatch for bundle asset {name}: expected {expected}, got {observed}")

        torch.set_num_threads(4)
        torch.backends.mha.set_fastpath_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = False

        settings = json.loads((self.bundle / "scgpt_args.json").read_text(encoding="utf-8"))
        self.vocab = GeneVocab.from_file(self.bundle / "scgpt_vocab.json")
        for token in ["<pad>", "<cls>", "<eoc>"]:
            if token not in self.vocab:
                self.vocab.append_token(token)
        self.vocab.set_default_index(self.vocab["<pad>"])

        self.classes = np.asarray(
            json.loads((self.bundle / "scgpt_label_map.json").read_text(encoding="utf-8"))["classes"]
        )
        self.hierarchy = pd.read_csv(
            self.bundle / "current_label_hierarchy.tsv", sep="\t"
        ).set_index("celltype_level4")
        self.excluded = pd.read_csv(
            self.bundle / "non_tumor_scope.tsv", sep="\t"
        ).current_level4.to_numpy()
        self.gene_order = np.load(self.bundle / "encoder_gene_order.npy", allow_pickle=False)

        self.scgpt = TransformerModel(
            ntoken=len(self.vocab),
            d_model=settings["embsize"],
            nhead=settings["nheads"],
            d_hid=settings["d_hid"],
            nlayers=settings["nlayers"],
            nlayers_cls=settings["n_layers_cls"],
            n_cls=len(self.classes),
            vocab=self.vocab,
            dropout=settings["dropout"],
            pad_token=settings["pad_token"],
            pad_value=settings["pad_value"],
            do_mvc=True,
            do_dab=False,
            use_batch_labels=False,
            domain_spec_batchnorm=False,
            explicit_zero_prob=False,
            use_fast_transformer=False,
            pre_norm=False,
        )
        state = torch.load(self.bundle / "scgpt_best_model.pt", map_location="cpu", weights_only=False)
        self.scgpt.load_state_dict(state, strict=True)
        self.scgpt.to(device).eval()

        self.calibration: dict[tuple[str, int], dict[str, Any]] = {}
        for mode in ["tumor", "non_tumor"]:
            for level in range(1, 5):
                self.calibration[(mode, level)] = json.loads(
                    (self.bundle / f"calibration/{mode}/level{level}.json").read_text(encoding="utf-8")
                )

    def encode_logits(
        self,
        counts: Any,
        gene_names: np.ndarray | list[str],
        seed: int = 100,
        chunk_size: int = 5000,
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from scgpt.data_collator import DataCollator
        from scgpt.preprocess import binning

        counts = sp.csr_matrix(counts, dtype=np.float32)
        counts.sum_duplicates()
        counts.sort_indices()
        gene_names = np.asarray(gene_names, dtype=str)
        if counts.shape[1] != len(gene_names) or not pd.Index(gene_names).is_unique:
            raise ValueError("Count matrix columns must match unique gene symbols.")
        if not (np.isfinite(counts.data).all() and (counts.data >= 0).all() and np.equal(counts.data, np.floor(counts.data)).all()):
            raise ValueError("Raw non-negative integer counts are required.")
        if not (np.asarray(counts.sum(axis=1)).ravel() > 0).all():
            raise ValueError("All query cells must have positive total UMI counts.")

        positions = pd.Index(gene_names).get_indexer(self.gene_order)
        known = np.asarray([gene in self.vocab for gene in self.gene_order])
        keep = (positions >= 0) & known
        gene_ids = np.asarray([self.vocab[gene] for gene in self.gene_order[keep]], dtype=np.int64)
        pad = self.vocab["<pad>"]
        collator = DataCollator(
            do_padding=True,
            pad_token_id=pad,
            pad_value=-2,
            do_mlm=False,
            do_binning=True,
            max_length=1200,
            sampling=True,
            keep_first_n_tokens=1,
        )

        embeddings = []
        logits_parts = []
        for offset in range(0, counts.shape[0], chunk_size):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            block = counts[offset : offset + chunk_size, positions[keep]].tocsr()
            block.sort_indices()
            genes = []
            values = []
            lengths = []
            for row in range(block.shape[0]):
                low, high = block.indptr[row : row + 2]
                raw = block.data[low:high]
                indices = block.indices[low:high]
                positive = raw > 0
                raw = raw[positive]
                indices = indices[positive]
                binned = binning(raw, n_bins=51) if len(raw) else np.empty(0, dtype=np.float32)
                gene = torch.from_numpy(np.concatenate([[self.vocab["<cls>"]], gene_ids[indices]]))
                value = torch.from_numpy(np.concatenate([[-2], binned]).astype(np.float32))
                lengths.append(min(len(gene), 1200))
                gene, value = collator._sample_or_truncate_plus_pad(gene, value, 1200)
                genes.append(gene)
                values.append(value)
            with torch.no_grad():
                for start in range(0, len(genes), batch_size):
                    maximum = max(lengths[start : start + batch_size])
                    gene = torch.stack(genes[start : start + batch_size])[:, :maximum].to(self.device)
                    value = torch.stack(values[start : start + batch_size])[:, :maximum].to(self.device)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                        raw_cls = self.scgpt._encode(gene, value, src_key_padding_mask=gene.eq(pad))[:, 0]
                    cls_features = torch.nn.functional.normalize(raw_cls.float(), dim=1)
                    logits = self.scgpt.cls_decoder(cls_features)
                    embeddings.append(cls_features.cpu().numpy())
                    logits_parts.append(logits.float().cpu().numpy())
        return np.concatenate(embeddings), np.concatenate(logits_parts)

    def classify_logits(
        self,
        logits: np.ndarray,
        embedding: np.ndarray | None = None,
        mode: str = "non_tumor",
    ) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
        if mode not in ("tumor", "non_tumor"):
            raise ValueError(f"Unsupported label policy: {mode!r}")
        keep = (
            np.ones(len(self.classes), dtype=bool)
            if mode == "tumor"
            else ~np.isin(self.classes, self.excluded)
        )
        classes = self.classes[keep]
        selected = np.asarray(logits, dtype=np.float32)[:, keep]
        probability = np.exp(selected - selected.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        labels4 = classes[probability.argmax(axis=1)]

        output: dict[str, Any] = {"celltype_level4": labels4}
        probabilities: dict[str, np.ndarray] = {"celltype_level4": probability}
        level_classes: dict[int, np.ndarray] = {4: classes}

        for level in [1, 2, 3]:
            column = f"celltype_level{level}"
            parents = self.hierarchy.loc[classes, column]
            names = np.asarray(sorted(parents.unique()))
            aggregation = np.column_stack(
                [parents.eq(name).to_numpy(dtype=np.float32) for name in names]
            )
            probabilities[column] = probability @ aggregation
            level_classes[level] = names
            output[column] = self.hierarchy.loc[labels4, column].to_numpy()

        for level in [1, 2, 3, 4]:
            column = f"celltype_level{level}"
            values = probabilities[column]
            assigned = pd.Index(level_classes[level]).get_indexer(output[column])
            confidence = np.clip(values[np.arange(len(values)), assigned], 0.0, 1.0)
            entropy = -(np.clip(values, 1e-12, 1.0) * np.log(np.clip(values, 1e-12, 1.0))).sum(axis=1)
            top = np.sort(values, axis=1)[:, -2:]
            margin = top[:, 1] - top[:, 0]
            calibration = self.calibration[(mode, level)]
            score = 1.0 - confidence
            flag = score >= calibration["unknown_threshold_global"]
            alternative = values.copy()
            alternative[np.arange(len(values)), assigned] = -1
            output[column + "_assigned_probability"] = confidence
            output[f"oral_scgpt_pred_level{level}"] = output[column]
            output[f"oral_scgpt_confidence_level{level}"] = confidence
            output[f"oral_scgpt_uncertainty_score_level{level}"] = score
            output[f"oral_scgpt_uncertainty_flag_level{level}"] = flag
            output[f"oral_scgpt_unknown_score_level{level}"] = score
            output[f"oral_scgpt_unknown_flag_level{level}"] = flag
            output[f"oral_scgpt_top2_level{level}"] = level_classes[level][alternative.argmax(axis=1)]
            output[f"oral_scgpt_margin_level{level}"] = margin
            output[f"oral_scgpt_entropy_level{level}"] = entropy

        result = pd.DataFrame(output)
        result["celltype_level4_with_unknown"] = np.where(
            result["oral_scgpt_uncertainty_flag_level4"], "Unknown", result["celltype_level4"]
        )
        return result, probabilities

    def predict(
        self,
        counts: Any,
        gene_names: np.ndarray | list[str],
        mode: str = "non_tumor",
        seed: int = 100,
    ) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
        embeddings, logits = self.encode_logits(counts, gene_names, seed=seed)
        result, probabilities = self.classify_logits(logits, embeddings, mode=mode)
        return result, probabilities, embeddings


def run_bundle_query(
    h5ad: str | Path,
    bundle_dir: str | Path,
    outdir: str | Path,
    label_policy: str = "tumor",
    matrix_layer: str = "counts",
    embedding_key: str = "X_oracle",
    device: str = "cuda",
    compute_umap: bool = True,
    n_neighbors: int = 30,
    metric: str = "cosine",
    random_state: int = 100,
    max_cells: int | None = None,
    make_obs_names_unique: bool = False,
) -> Path:
    """Run ORACLE embedding, L1-L4 annotation, calibrated 1-MSP uncertainty, and optional UMAP."""
    import anndata as ad
    import scanpy as sc

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(h5ad)
    if make_obs_names_unique:
        adata.obs_names_make_unique()
    if max_cells is not None and adata.n_obs > max_cells:
        adata = adata[:max_cells].copy()

    if matrix_layer == "X" or matrix_layer not in adata.layers:
        counts = adata.X
    else:
        counts = adata.layers[matrix_layer]

    gene_names = (
        adata.var["gene_symbol"].astype(str).to_numpy()
        if "gene_symbol" in adata.var.columns
        else adata.var_names.astype(str).to_numpy()
    )

    predictor = HOCAClassifier(bundle_dir, device=device)
    predictions, _, embeddings = predictor.predict(
        counts=counts,
        gene_names=gene_names,
        mode=label_policy,
        seed=random_state,
    )
    predictions.index = adata.obs_names

    adata.obsm[embedding_key] = embeddings.astype(np.float32)
    for col in predictions.columns:
        adata.obs[col] = predictions[col].to_numpy()

    if compute_umap and adata.n_obs > n_neighbors:
        sc.pp.neighbors(
            adata,
            use_rep=embedding_key,
            n_neighbors=n_neighbors,
            metric=metric,
            random_state=random_state,
        )
        sc.tl.umap(adata, random_state=random_state)

    pred_tsv = out / "ORACLE_predictions.tsv.gz"
    predictions.to_csv(pred_tsv, sep="\t", index_label="cell_id")
    annotated_h5ad = out / "query_oracle_annotated.h5ad"
    adata.write_h5ad(annotated_h5ad)
    (out / "run_summary.json").write_text(
        json.dumps(
            {
                "bundle_cap": predictor.manifest.get("cap"),
                "n_classes": predictor.manifest.get("n_classes"),
                "label_policy": label_policy,
                "n_cells": int(adata.n_obs),
                "embedding_key": embedding_key,
                "random_state": random_state,
                "predictions_tsv": str(pred_tsv.name),
                "annotated_h5ad": str(annotated_h5ad.name),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return annotated_h5ad
