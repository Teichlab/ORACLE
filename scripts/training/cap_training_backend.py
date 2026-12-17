"""Shared-split CLS-only encoder fitting with explicit checkpoint provenance."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(os.environ.get('HOCA_CAP_ROOT', Path(__file__).resolve().parents[1]))
CACHE = Path(os.environ.get('HOCA_TOKEN_CACHE', json.loads((ROOT / 'execution_contract/EXECUTION_PROTOCOL.json').read_text())['token_cache']))
PUBLIC = Path(os.environ.get('HOCA_PRETRAINED_MODEL', ROOT / 'inputs/scgpt_public'))
from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.utils import load_pretrained


def _load_model(model_dir, n_cls, device, use_fast_transformer):
    model_path = Path(model_dir)
    configuration = json.loads((model_path / 'args.json').read_text())
    vocab = GeneVocab.from_file(model_path / 'vocab.json')
    for token in ['<pad>', '<cls>', '<eoc>']:
        if token not in vocab:
            vocab.append_token(token)
    vocab.set_default_index(vocab['<pad>'])
    model = TransformerModel(
        ntoken=len(vocab),
        d_model=configuration['embsize'],
        nhead=configuration['nheads'],
        d_hid=configuration['d_hid'],
        nlayers=configuration['nlayers'],
        nlayers_cls=configuration['n_layers_cls'],
        n_cls=n_cls,
        vocab=vocab,
        dropout=configuration['dropout'],
        pad_token=configuration['pad_token'],
        pad_value=configuration['pad_value'],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        explicit_zero_prob=False,
        use_fast_transformer=use_fast_transformer,
        fast_transformer_backend='flash',
        pre_norm=False,
    )
    load_pretrained(model, torch.load(model_path / 'best_model.pt', map_location=device),
        strict=False, verbose=False)
    return model.to(device), vocab, configuration


def _set_trainable(model, unfreeze_last_n_layers, train_embeddings):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.cls_decoder.parameters():
        parameter.requires_grad = True
    for layer in model.transformer_encoder.layers[-unfreeze_last_n_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    if train_embeddings:
        for module in [model.encoder, model.value_encoder]:
            for parameter in module.parameters():
                parameter.requires_grad = True
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def seed_all():
    random.seed(100)
    np.random.seed(100)
    torch.manual_seed(100)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(100)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2)


def load_registry(arm, cap):
    labels = np.load(ROOT / 'execution_contract/labels.npy')
    donors = np.load(ROOT / 'execution_contract/donor_codes.npy')
    categories = {'celltype_level4': json.loads((ROOT / 'execution_contract/classes.json').read_text())}
    registry = {'celltype_level4': labels, 'donor_group': donors}
    train_rows = np.load(ROOT / 'execution_contract' / f'train_cap{cap}.npy')
    validation_rows = np.load(ROOT / 'execution_contract/validation_rows.npy')
    registry['cell_train_mask'] = np.zeros(len(labels), dtype=bool)
    registry['cell_selection_mask'] = np.zeros(len(labels), dtype=bool)
    registry['cell_train_mask'][train_rows] = True
    registry['cell_selection_mask'][validation_rows] = True
    assert not (registry['cell_train_mask'] & registry['cell_selection_mask']).any()
    return registry, categories


def physical_model_receipt():
    assert torch.cuda.is_available(), 'Model fitting requires a permitted GPU.'
    return {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'device_name': torch.cuda.get_device_name(0), 'accelerator': 'cuda',
            'cuda': torch.version.cuda, 'torch': torch.__version__,
            'versions': {name: importlib.metadata.version(name) for name in ['scgpt', 'numpy', 'pandas', 'scanpy']}}


class CachedTokenCells(Dataset):
    def __init__(self, rows, encoded_labels=None):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.genes = np.load(CACHE / 'gene_tokens.npy', mmap_mode='r')
        self.values = np.load(CACHE / 'value_tokens.npy', mmap_mode='r')
        self.lengths = np.load(CACHE / 'token_lengths.npy', mmap_mode='r')
        self.labels = encoded_labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        row = self.rows[position]
        return (torch.from_numpy(self.genes[row].astype(np.int64)),
                torch.from_numpy(self.values[row].astype(np.float32)),
                int(self.lengths[row]), int(row),
                -1 if self.labels is None else int(self.labels[row]))


def token_batches(rows, labels=None, shuffle=False, batch_size=32):
    generator = torch.Generator()
    generator.manual_seed(100)
    return DataLoader(CachedTokenCells(rows, labels), batch_size=batch_size,
                      shuffle=shuffle, generator=generator, num_workers=0,
                      pin_memory=True, drop_last=False)


def tensors_to_device(batch):
    genes, values, lengths, rows, labels = batch
    maximum = int(lengths.max())
    return (genes[:, :maximum].to('cuda', non_blocking=True),
            values[:, :maximum].to('cuda', non_blocking=True),
            rows.numpy(), labels.to('cuda', non_blocking=True))


def cell_class_table(true, predicted, rows, n_classes, donor_codes):
    """Ordinary cell counts; donor support remains descriptive."""
    row_groups = donor_codes[rows]
    groups, inverse, group_counts = np.unique(row_groups, return_inverse=True, return_counts=True)
    weights = np.ones(len(rows), dtype=np.float64)
    correct = true == predicted
    known = true >= 0
    true_mass = np.bincount(true[known], weights=weights[known], minlength=n_classes)
    predicted_mass = np.bincount(predicted, weights=weights, minlength=n_classes)
    correct_mass = np.bincount(predicted[correct], weights=weights[correct], minlength=n_classes)
    support_counts = np.bincount(true[known], minlength=n_classes)
    distinct_support = np.unique(np.column_stack([true[known], row_groups[known]]), axis=0)
    donor_support = np.bincount(distinct_support[:, 0], minlength=n_classes)
    records = []
    for label in range(n_classes):
        tp = float(correct_mass[label])
        fp = float(predicted_mass[label] - correct_mass[label])
        fn = float(true_mass[label] - correct_mass[label])
        support = int(support_counts[label])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * tp / (2 * tp + fp + fn) if support and (2 * tp + fp + fn) else np.nan
        records.append({'class_index': label, 'TP_cells': tp, 'FP_cells': fp,
                        'FN_cells': fn, 'n_truth_cells': support,
                        'n_truth_donor_groups': int(donor_support[label]),
                        'precision': precision, 'recall': recall, 'f1': f1})
    table = pd.DataFrame(records)
    valid = true >= 0
    accuracy = float(weights[valid & (true == predicted)].sum() / weights[valid].sum()) if valid.any() else np.nan
    assert table['n_truth_cells'].gt(0).all(), 'Every declared class must have validation support'
    return table, {'cell_accuracy_seen_truth': accuracy, 'cell_macro_F1_supported_truth': float(table.f1.mean()),
                   'n_rows': len(rows), 'n_truth_absent_from_TRAIN': int((true < 0).sum())}


def encoder_predictions(model, rows, labels, pad_id):
    model.eval()
    probabilities = []
    truth = []
    with torch.no_grad():
        for batch in token_batches(rows, labels, batch_size=16):
            genes, values, batch_rows, targets = tensors_to_device(batch)
            with torch.autocast('cuda', dtype=torch.float16):
                outputs = model(genes, values, src_key_padding_mask=genes.eq(pad_id),
                                CLS=True, CCE=False, MVC=False, ECS=False)
            probabilities.append(outputs['cls_output'].float().softmax(1).cpu().numpy())
            truth.append(targets.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(truth)


def assert_backbone_initializer(model):
    original = torch.load(PUBLIC / 'best_model.pt', map_location='cpu')
    translated = {key.replace('Wqkv.', 'in_proj_'): value for key, value in original.items()}
    current = model.state_dict()
    prefixes = ('encoder.', 'value_encoder.', 'transformer_encoder.')
    for key, value in current.items():
        if key.startswith(prefixes):
            assert key in translated and translated[key].shape == value.shape, key
            assert torch.equal(value.detach().cpu(), translated[key]), key
    return {'all_backbone_weights_loaded': True,
            'public_initializer_sha256': hashlib.sha256((PUBLIC / 'best_model.pt').read_bytes()).hexdigest(),
            'public_vocab_sha256': hashlib.sha256((PUBLIC / 'vocab.json').read_bytes()).hexdigest()}



def update_early_stopping(score, reference, stale_epochs, epoch, patience, min_delta, minimum_epochs):
    """Count consecutive non-improving validation epochs without replacing the best checkpoint."""
    if patience is None:
        return reference, 0, False
    if score > reference + min_delta:
        reference = score
        stale_epochs = 0
    else:
        stale_epochs += 1
    should_stop = epoch >= minimum_epochs and stale_epochs >= patience
    return reference, stale_epochs, should_stop


def train_encoder(arm, cap, max_epochs=20, microbatch_size=32, effective_batch_size=256, patience=3, min_delta=0.001):
    destination = ROOT / 'models' / arm / f'cap{cap}' / 'encoder'
    destination.mkdir(parents=True, exist_ok=True)
    completed = destination / 'TRAINING_COMPLETE.json'
    if completed.exists():
        receipt = json.loads(completed.read_text())
        assert receipt['protocol_sha256'] == hashlib.sha256((ROOT / 'execution_contract/EXECUTION_PROTOCOL.json').read_bytes()).hexdigest()
        return destination
    seed_all()
    registry, categories = load_registry(arm, cap)
    train_rows = np.load(ROOT / 'execution_contract' / f'train_cap{cap}.npy')
    selection_rows = np.load(ROOT / 'execution_contract/validation_rows.npy')
    assert registry[f'{arm}_train_mask'][train_rows].all()
    assert not registry[f'{arm}_train_mask'][selection_rows].any()
    class_codes = np.unique(registry['celltype_level4'][train_rows])
    labels = np.full(len(registry['celltype_level4']), -1, dtype=np.int64)
    for position, code in enumerate(class_codes):
        labels[registry['celltype_level4'] == code] = position
    class_names = [categories['celltype_level4'][code] for code in class_codes]
    model, vocab, configuration = _load_model(PUBLIC, len(class_codes), 'cuda', False)
    initializer_receipt = assert_backbone_initializer(model)
    trainable_count = _set_trainable(model, unfreeze_last_n_layers=4, train_embeddings=True)
    counts = np.bincount(labels[train_rows], minlength=len(class_codes)).astype(np.float32)
    class_weights = (counts.sum() / counts) ** 0.5
    class_weights /= class_weights.mean()
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device='cuda')
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, reduction='sum')
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                 lr=2e-5, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    history = []
    first_epoch = 1
    best_score = -np.inf
    early_stop_reference = -np.inf
    consecutive_stale_epochs = 0
    optimizer_step_attempts = 0
    resume_path = destination / 'resume_state.pt'
    if resume_path.exists():
        state = torch.load(resume_path, map_location='cpu')
        assert state['protocol_sha256'] == hashlib.sha256(
            (ROOT / 'execution_contract/EXECUTION_PROTOCOL.json').read_bytes()).hexdigest()
        assert state['selected_rows_sha256'] == hashlib.sha256(
            (ROOT / 'execution_contract' / f'train_cap{cap}.npy').read_bytes()).hexdigest()
        assert state['validation_rows_sha256'] == hashlib.sha256(
            (ROOT / 'execution_contract/validation_rows.npy').read_bytes()).hexdigest()
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        first_epoch = state['next_epoch']
        history = state['history']
        best_score = state['best_score']
        early_stop_reference = state['early_stop_reference']
        consecutive_stale_epochs = state['consecutive_stale_epochs']
        optimizer_step_attempts = state['optimizer_step_attempts']
    epoch = history[-1]['epoch'] if history else 0
    should_stop = patience is not None and epoch >= 3 and consecutive_stale_epochs >= patience
    if should_stop:
        first_epoch = max_epochs + 1
    started = time.monotonic()
    loader = token_batches(train_rows, labels, shuffle=False, batch_size=effective_batch_size)
    for epoch in range(first_epoch, max_epochs + 1):
        order = torch.randperm(len(train_rows)).numpy()
        loader = token_batches(train_rows[order], labels, batch_size=effective_batch_size)
        model.train()
        loss_total = 0.0
        seen = 0
        for batch_number, batch in enumerate(loader):
            all_genes, all_values, lengths, row_ids, target_labels = batch
            denominator = class_weights[target_labels.to('cuda')].sum()
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for start in range(0, len(target_labels), microbatch_size):
                end = min(start + microbatch_size, len(target_labels))
                microbatch = (all_genes[start:end], all_values[start:end], lengths[start:end],
                              row_ids[start:end], target_labels[start:end])
                genes, values, batch_rows, targets = tensors_to_device(microbatch)
                with torch.autocast('cuda', dtype=torch.float16):
                    outputs = model(genes, values, src_key_padding_mask=genes.eq(vocab['<pad>']),
                                    CLS=True, CCE=False, MVC=False, ECS=False)
                    numerator = loss_fn(outputs['cls_output'], targets)
                    loss = numerator / denominator
                assert torch.isfinite(loss)
                scaler.scale(loss).backward()
                batch_loss += float(numerator.detach().cpu())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer_step_attempts += 1
            loss_total += batch_loss
            seen += len(target_labels)
            if batch_number % 50 == 0:
                write_json(destination / 'progress.json', {'arm': arm, 'cap': str(cap), 'epoch': epoch,
                          'training_cells_seen_epoch': seen, 'training_cells_epoch': len(train_rows),
                          'elapsed_seconds_this_run': time.monotonic() - started})
                print(f'{arm} cap{cap} encoder epoch{epoch}: {seen}/{len(train_rows)} TRAIN cells', flush=True)
        probabilities, true = encoder_predictions(model, selection_rows, labels, vocab['<pad>'])
        per_class, metrics = cell_class_table(true, probabilities.argmax(1), selection_rows,
                                                  len(class_names), registry['donor_group'])
        score = metrics['cell_macro_F1_supported_truth']
        row = {'epoch': epoch, 'train_weighted_loss_sum_per_cell': loss_total / seen,
               'selection_macro_F1': score, 'elapsed_seconds_this_run': time.monotonic() - started, **metrics}
        history.append(row)
        if score > best_score:
            best_score = score
            torch.save({key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}, destination / 'best_model.pt')
            np.save(destination / 'best_selection_probabilities.npy', probabilities)
            per_class['class_name'] = class_names
            per_class.to_csv(destination / 'best_selection_per_class.tsv', sep='\t', index=False)
        early_stop_reference, consecutive_stale_epochs, should_stop = update_early_stopping(
            score, early_stop_reference, consecutive_stale_epochs, epoch,
            patience=patience, min_delta=min_delta, minimum_epochs=3)
        row['optimizer_step_attempts'] = optimizer_step_attempts
        row['consecutive_stale_epochs'] = consecutive_stale_epochs
        pd.DataFrame(history).to_csv(destination / 'history.tsv', sep='\t', index=False)
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                    'next_epoch': epoch + 1, 'best_score': best_score, 'history': history,
                    'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                    'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
                    'early_stop_reference': early_stop_reference, 'consecutive_stale_epochs': consecutive_stale_epochs,
                    'optimizer_step_attempts': optimizer_step_attempts,
                    'protocol_sha256': hashlib.sha256((ROOT / 'execution_contract/EXECUTION_PROTOCOL.json').read_bytes()).hexdigest(),
                    'selected_rows_sha256': hashlib.sha256((ROOT / 'execution_contract' / f'train_cap{cap}.npy').read_bytes()).hexdigest(),
                    'validation_rows_sha256': hashlib.sha256((ROOT / 'execution_contract/validation_rows.npy').read_bytes()).hexdigest()}, resume_path)
        if should_stop:
            print(f'{arm} cap{cap}: encoder early stopping at epoch{epoch}', flush=True)
            break
    for name in ['args.json', 'vocab.json']:
        (destination / name).write_bytes((PUBLIC / name).read_bytes())
    write_json(destination / 'label_map.json', {'level': 'celltype_level4', 'classes': class_names, 'seed': 100})
    receipt = {'status': 'COMPLETE', 'arm': arm, 'cap': str(cap), 'seed': 100,
               'n_train': len(train_rows), 'n_selection': len(selection_rows), 'n_classes': len(class_names),
               'trainable_parameters': trainable_count, 'epochs': epoch, 'max_epochs': max_epochs,
               'early_stopping_patience': patience, 'early_stopping_min_delta': min_delta,
               'early_stopping_triggered': should_stop, 'optimizer_step_attempts': optimizer_step_attempts, 'microbatch_size': microbatch_size,
               'effective_batch_size': effective_batch_size, 'lr': 2e-5, 'weight_decay': 1e-4,
               'history': history, 'best_selection_score': best_score, 'physical_GPU': physical_model_receipt(),
               'initializer': initializer_receipt,
               'protocol_sha256': hashlib.sha256((ROOT / 'execution_contract/EXECUTION_PROTOCOL.json').read_bytes()).hexdigest(),
               'selected_rows_sha256': hashlib.sha256((ROOT / 'execution_contract' / f'train_cap{cap}.npy').read_bytes()).hexdigest(),
               'checkpoint_sha256': hashlib.sha256((destination / 'best_model.pt').read_bytes()).hexdigest(),
               'token_cache_receipt_sha256': hashlib.sha256((CACHE / 'TOKEN_CACHE_RECEIPT.json').read_bytes()).hexdigest(),
               'test_accessed': False, 'external_query_accessed': False}
    write_json(completed, receipt)
    del model
    torch.cuda.empty_cache()
    return destination


def embed_for_heads(arm, cap):
    """Extract only TRAIN and model-selection features before common-cap selection."""
    destination = ROOT / 'models' / arm / f'cap{cap}'
    receipt_path = destination / 'HEAD_FEATURES_COMPLETE.json'
    if receipt_path.exists():
        return destination
    seed_all()
    registry, categories = load_registry(arm, cap)
    train_rows = np.load(ROOT / 'execution_contract' / f'train_cap{cap}.npy')
    selection_rows = np.load(ROOT / 'execution_contract/validation_rows.npy')
    class_names = json.loads((destination / 'encoder/label_map.json').read_text())['classes']
    model, vocab, configuration = _load_model(destination / 'encoder', len(class_names), 'cuda', False)
    saved_state = torch.load(destination / 'encoder/best_model.pt', map_location='cpu')
    for key, value in model.state_dict().items():
        assert key in saved_state and torch.equal(value.detach().cpu(), saved_state[key]), key
    model.eval()
    for role, rows in [('train', train_rows), ('selection', selection_rows)]:
        path = destination / f'{role}_embeddings.npy'
        embeddings = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(rows), 512))
        position = 0
        with torch.no_grad():
            for batch in token_batches(rows, batch_size=16):
                genes, values, batch_rows, targets = tensors_to_device(batch)
                with torch.autocast('cuda', dtype=torch.float16):
                    encoded = model._encode(genes, values, src_key_padding_mask=genes.eq(vocab['<pad>']))[:, 0, :]
                vectors = torch.nn.functional.normalize(encoded.float(), dim=1).cpu().numpy()
                embeddings[position:position + len(vectors)] = vectors
                position += len(vectors)
                if position % 3200 < len(vectors) or position == len(rows):
                    write_json(destination / 'EMBEDDING_PROGRESS.json', {
                        'stage': 'CLS_FEATURE_EXTRACTION', 'role': role,
                        'rows_completed': position, 'rows_total': len(rows),
                        'seed': 100, 'updated_epoch': time.time()})
        embeddings.flush()
        assert position == len(rows)
        assert np.isfinite(embeddings).all()
        np.save(destination / f'{role}_rows.npy', rows)
    write_json(receipt_path, {'status': 'COMPLETE', 'n_train': len(train_rows), 'n_selection': len(selection_rows),
               'n_features': 512, 'all_saved_encoder_weights_reload_exactly': True,
               'test_accessed': False, 'calibration_accessed': False,
               'checkpoint_sha256': hashlib.sha256((destination / 'encoder/best_model.pt').read_bytes()).hexdigest()})
    del model
    torch.cuda.empty_cache()
    return destination

