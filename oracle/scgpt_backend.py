"""Sparse scGPT embedding helpers.

This module keeps the official scGPT model/vocabulary path, but avoids the
reference implementation's full-matrix dense conversion so larger oral
references can be embedded in chunks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader, SequentialSampler
from tqdm import tqdm


def load_scgpt_model(
    model_dir: str | Path,
    *,
    device: str = "cuda",
    use_fast_transformer: bool = False,
):
    from scgpt.model import TransformerModel
    from scgpt.tokenizer import GeneVocab
    from scgpt.utils import load_pretrained

    model_path = Path(model_dir)
    vocab_file = model_path / "vocab.json"
    model_config_file = model_path / "args.json"
    model_file = model_path / "best_model.pt"
    if not vocab_file.exists() or not model_config_file.exists() or not model_file.exists():
        raise FileNotFoundError(
            f"Expected vocab.json, args.json, and best_model.pt under {model_path}"
        )

    if device == "cuda":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    vocab = GeneVocab.from_file(vocab_file)
    for token in ["<pad>", "<cls>", "<eoc>"]:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab["<pad>"])

    with model_config_file.open() as handle:
        configs = json.load(handle)

    model = TransformerModel(
        ntoken=len(vocab),
        d_model=configs["embsize"],
        nhead=configs["nheads"],
        d_hid=configs["d_hid"],
        nlayers=configs["nlayers"],
        nlayers_cls=configs["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=configs["dropout"],
        pad_token=configs["pad_token"],
        pad_value=configs["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        explicit_zero_prob=False,
        use_fast_transformer=use_fast_transformer,
        fast_transformer_backend="flash",
        pre_norm=False,
    )
    load_pretrained(model, torch.load(model_file, map_location=torch_device), verbose=False)
    model.to(torch_device)
    model.eval()
    return model, vocab, configs


def map_genes_to_vocab(var_names: list[str], vocab) -> tuple[np.ndarray, int]:
    source_to_vocab = np.full(len(var_names), -1, dtype=np.int64)
    matched = 0
    for i, gene in enumerate(var_names):
        if gene in vocab:
            source_to_vocab[i] = vocab[gene]
            matched += 1
    return source_to_vocab, matched


class SparseCellDataset(torch.utils.data.Dataset):
    def __init__(self, x: sparse.csr_matrix, source_to_vocab: np.ndarray, vocab, pad_value: float):
        self.x = x.tocsr()
        self.source_to_vocab = source_to_vocab
        self.vocab = vocab
        self.pad_value = pad_value

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = self.x.indptr[idx]
        end = self.x.indptr[idx + 1]
        source_idx = self.x.indices[start:end]
        values = self.x.data[start:end].astype(np.float32, copy=False)
        genes = self.source_to_vocab[source_idx]
        keep = genes >= 0
        genes = genes[keep]
        values = values[keep]
        genes = np.insert(genes, 0, self.vocab["<cls>"])
        values = np.insert(values, 0, self.pad_value)
        return {
            "id": idx,
            "genes": torch.from_numpy(genes).long(),
            "expressions": torch.from_numpy(values).float(),
        }


def embed_sparse_matrix(
    x: sparse.csr_matrix,
    var_names: list[str],
    *,
    model_dir: str | Path,
    batch_size: int = 64,
    max_length: int = 1200,
    device: str = "cuda",
    use_fast_transformer: bool = False,
    num_workers: int = 0,
) -> tuple[np.ndarray, dict[str, int]]:
    from scgpt.data_collator import DataCollator

    model, vocab, configs = load_scgpt_model(
        model_dir, device=device, use_fast_transformer=use_fast_transformer
    )
    source_to_vocab, matched = map_genes_to_vocab(var_names, vocab)
    dataset = SparseCellDataset(
        x,
        source_to_vocab,
        vocab,
        pad_value=float(configs["pad_value"]),
    )
    collator = DataCollator(
        do_padding=True,
        pad_token_id=vocab[configs["pad_token"]],
        pad_value=configs["pad_value"],
        do_mlm=False,
        do_binning=True,
        max_length=max_length,
        sampling=True,
        keep_first_n_tokens=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=SequentialSampler(dataset),
        collate_fn=collator,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available() and str(device).startswith("cuda"),
    )

    torch_device = next(model.parameters()).device
    embeddings = np.zeros((len(dataset), int(configs["embsize"])), dtype=np.float32)
    write_at = 0
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=torch_device.type == "cuda"):
        for batch in tqdm(loader, desc="Embedding cells with sparse scGPT"):
            input_gene_ids = batch["gene"].to(torch_device)
            src_key_padding_mask = input_gene_ids.eq(vocab[configs["pad_token"]])
            encoded = model._encode(
                input_gene_ids,
                batch["expr"].to(torch_device),
                src_key_padding_mask=src_key_padding_mask,
                batch_labels=None,
            )
            cell_emb = encoded[:, 0, :].detach().cpu().numpy()
            embeddings[write_at : write_at + len(cell_emb)] = cell_emb
            write_at += len(cell_emb)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    return embeddings, {
        "n_cells": int(x.shape[0]),
        "n_input_genes": int(x.shape[1]),
        "n_vocab_matched_genes": int(matched),
        "vocab_size": int(len(vocab)),
        "embedding_dim": int(configs["embsize"]),
    }
