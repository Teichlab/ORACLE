"""Prepare a fixed class-stratified reference split and nested training budgets."""
from pathlib import Path
import hashlib
import json
import os

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem

root = Path(os.environ['HOCA_CAP_ROOT'])
reference = Path(os.environ['HOCA_REFERENCE'])
cache = Path(os.environ['HOCA_TOKEN_CACHE'])
metadata = Path(os.environ['HOCA_TRAINING_METADATA'])
expected = json.loads((metadata / 'reference_contract.json').read_text())
classes = json.loads((metadata / 'classes.json').read_text())
contract = root / 'execution_contract'
contract.mkdir(parents=True, exist_ok=True)
assert not (contract / 'EXECUTION_PROTOCOL.json').exists(), 'EXECUTION_PROTOCOL.json already exists.'
with h5py.File(reference, 'r') as handle:
    group = handle['obs']
    index = read_elem(group[group.attrs['_index']])
    obs = pd.DataFrame({column: read_elem(group[column]) for column in ['celltype_level4', 'study', 'donor_id']}, index=index)
    genes = handle['var/gene_symbol'].asstr()[:]
    shape = list(map(int, handle['X'].attrs['shape']))
    assert shape == expected['raw_matrix_shape']
    cell_hash = hashlib.sha256('\n'.join(obs.index.astype(str)).encode()).hexdigest()
    gene_hash = hashlib.sha256('\n'.join(genes).encode()).hexdigest()
    assert cell_hash == expected['cell_order_sha256']
    assert gene_hash == expected['gene_order_sha256']
    buffers = {}
    for name in ['indptr', 'indices', 'data']:
        digest = hashlib.sha256()
        values = handle['X'][name]
        for start in range(0, len(values), 8_000_000):
            block = values[start:start + 8_000_000]
            if name == 'data':
                assert np.isfinite(block).all() and (block >= 0).all()
                assert np.equal(block, np.floor(block)).all()
            digest.update(block.tobytes())
        buffers[name] = {'sha256': digest.hexdigest(), 'entries': len(values), 'dtype': str(values.dtype)}
        assert buffers[name] == expected['raw_csr_buffers'][name]
labels = pd.Categorical(obs.celltype_level4.astype(str), categories=classes).codes.astype(np.int64)
assert (labels >= 0).all()
assert hashlib.sha256(labels.tobytes()).hexdigest() == expected['label_assignment_sha256']
np.save(contract / 'labels.npy', labels)
(contract / 'classes.json').write_text(json.dumps(classes, indent=2))
donors = pd.Categorical(obs.study.astype(str) + ':' + obs.donor_id.astype(str)).codes
np.save(contract / 'donor_codes.npy', donors)
rng = np.random.default_rng(100)
validation_parts = []
training_by_class = []
records = []
for code, name in enumerate(classes):
    rows = np.flatnonzero(labels == code)
    order = rng.permutation(rows)
    n_validation = max(2, int(np.ceil(len(rows) * 0.1)))
    validation_parts.append(order[:n_validation])
    training = np.concatenate([order[2 * n_validation:], order[n_validation:2 * n_validation]])
    training_by_class.append(training)
    records.append({'class_index': code, 'class_name': name, 'reference_cells': len(rows), 'validation_cells': n_validation, 'training_pool_cells': len(training)})
validation = np.concatenate(validation_parts)
training = np.concatenate(training_by_class)
assert len(training) + len(validation) == len(labels)
assert not np.intersect1d(training, validation).size
assert len(training) == expected['n_training_pool']
assert len(validation) == expected['n_validation']
np.save(contract / 'validation_rows.npy', validation)
np.save(contract / 'training_pool_rows.npy', training)
for cap in ['50', '100', '250', '500', '1000', '2500', '5000', 'all']:
    selected = np.concatenate([rows if cap == 'all' else rows[:int(cap)] for rows in training_by_class])
    assert not np.intersect1d(selected, validation).size
    np.save(contract / f'train_cap{cap}.npy', selected)
for name, expected_sha in expected['partition_array_sha256'].items():
    assert hashlib.sha256(np.load(contract / name).tobytes()).hexdigest() == expected_sha
pd.DataFrame(records).to_csv(contract / 'class_support.tsv', sep='\t', index=False)
protocol = {
    'seed': 100, 'source_h5ad': str(reference), 'token_cache': str(cache),
    'n_cells': len(labels), 'n_classes': len(classes),
    'raw_matrix_shape': shape, 'raw_csr_buffers': buffers,
    'cell_order_sha256': cell_hash, 'gene_order_sha256': gene_hash,
    'split': 'class-stratified approximately 90/10; shared validation across all training caps',
    'n_training_pool': len(training), 'n_validation': len(validation), 'n_test': 0,
    'checkpoint_selection': 'validation Macro-F1',
    'encoder': {'epochs': 10, 'last_trainable_transformer_layers': 4, 'train_embeddings': True, 'microbatch': 8, 'effective_batch': 256, 'learning_rate': 2e-5, 'weight_decay': 1e-4},
    'decoder': {'type': 'native scGPT ClsDecoder', 'dimensions': 512, 'layers': 3, 'epochs': 80, 'batch_size': 2048, 'learning_rate': 3e-4, 'weight_decay': 1e-3},
    'loss_class_weights': 'inverse square root training support, normalized to mean one',
}
(contract / 'EXECUTION_PROTOCOL.json').write_text(json.dumps(protocol, indent=2))
print('Prepared shared reference split:', len(training), len(validation), flush=True)
