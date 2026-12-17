"""Run one complete, isolated CLS-only training budget on a common split."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from scgpt.model.model import ClsDecoder
from cap_training_backend import (ROOT, PUBLIC, seed_all, write_json, train_encoder,
    embed_for_heads, token_batches, tensors_to_device, _load_model, cell_class_table)

parser = argparse.ArgumentParser()
parser.add_argument('--cap', required=True)
args = parser.parse_args()
cap = args.cap
assert cap in ['50', '100', '250', '500', '1000', '2500', '5000', 'all']
destination = ROOT / 'models/cell' / f'cap{cap}'
destination.mkdir(parents=True, exist_ok=True)
status_file = destination / 'STATE.json'
started = time.time()
physical_uuid = os.environ.get('CUDA_VISIBLE_DEVICES')
try:
    seed_all()
    torch.cuda.set_per_process_memory_fraction(0.145, device=0)
    write_json(status_file, {'status': 'RUNNING', 'stage': 'ENCODER', 'cap': cap, 'pid': os.getpid(),
        'physical_GPU_UUID': physical_uuid, 'started_unix': started, 'seed': 100})
    encoder = train_encoder('cell', cap, max_epochs=10, microbatch_size=8,
        effective_batch_size=256, patience=None)
    write_json(status_file, {'status': 'RUNNING', 'stage': 'EXTRACT_CLS', 'cap': cap, 'pid': os.getpid(),
        'physical_GPU_UUID': physical_uuid, 'started_unix': started})
    embed_for_heads('cell', cap)
    labels = np.load(ROOT / 'execution_contract/labels.npy')
    classes = json.loads((ROOT / 'execution_contract/classes.json').read_text())
    train_rows = np.load(ROOT / 'execution_contract' / f'train_cap{cap}.npy')
    validation_rows = np.load(ROOT / 'execution_contract/validation_rows.npy')
    donors = np.load(ROOT / 'execution_contract/donor_codes.npy')
    seed_all()
    classifier = ClsDecoder(d_model=512, n_cls=154, nlayers=3).cuda()
    train_features = torch.tensor(np.load(destination / 'train_embeddings.npy'), device='cuda')
    validation_features = torch.tensor(np.load(destination / 'selection_embeddings.npy'), device='cuda')
    train_truth = torch.tensor(labels[train_rows], device='cuda')
    validation_truth = torch.tensor(labels[validation_rows], device='cuda')
    train_counts = np.bincount(labels[train_rows], minlength=154).astype(np.float32)
    weights = (train_counts.sum() / train_counts) ** 0.5
    weights /= weights.mean()
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, device='cuda'))
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.0003, weight_decay=0.001)
    best_score = -1.0
    best_epoch = 0
    history = []
    first_epoch = 1
    resume_path = destination / 'decoder_resume.pt'
    if resume_path.exists():
        resume = torch.load(resume_path, map_location='cpu')
        classifier.load_state_dict(resume['model'])
        optimizer.load_state_dict(resume['optimizer'])
        torch.set_rng_state(resume['torch_rng'])
        torch.cuda.set_rng_state_all(resume['cuda_rng'])
        history = resume['history']
        best_score = resume['best_score']
        best_epoch = resume['best_epoch']
        first_epoch = resume['next_epoch']
    for epoch in range(first_epoch, 81):
        classifier.train()
        permutation = torch.randperm(len(train_features), device='cuda')
        loss_sum = 0.0
        for start in range(0, len(permutation), 2048):
            batch = permutation[start:start + 2048]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(classifier(train_features[batch]), train_truth[batch])
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(batch)
        classifier.eval()
        with torch.no_grad():
            logits = torch.cat([classifier(validation_features[start:start + 8192])
                for start in range(0, len(validation_features), 8192)])
            assigned = logits.argmax(1)
            confusion = torch.bincount(validation_truth * 154 + assigned,
                minlength=154 * 154).reshape(154, 154)
            f1 = 2 * confusion.diagonal().float() / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
            score = float(f1.mean().cpu())
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save({key: value.detach().cpu().clone() for key, value in classifier.state_dict().items()},
                destination / 'classifier.pt')
            np.save(destination / 'best_validation_logits.npy', logits.detach().cpu().numpy())
        history.append({'epoch': epoch, 'train_loss': loss_sum / len(train_features),
            'validation_Macro_F1': score, 'elapsed_seconds': time.time() - started})
        pd.DataFrame(history).to_csv(destination / 'classifier_history.tsv', sep='\t', index=False)
        write_json(status_file, {'status': 'RUNNING', 'stage': 'DECODER', 'cap': cap, 'epoch': epoch,
            'pid': os.getpid(), 'physical_GPU_UUID': physical_uuid, 'best_validation_Macro_F1': best_score,
            'started_unix': started, 'updated_unix': time.time()})
        torch.save({'model': classifier.state_dict(), 'optimizer': optimizer.state_dict(),
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
            'history': history, 'best_score': best_score, 'best_epoch': best_epoch, 'next_epoch': epoch + 1},
            destination / 'decoder_resume.writing.pt')
        (destination / 'decoder_resume.writing.pt').replace(resume_path)
    classifier.load_state_dict(torch.load(destination / 'classifier.pt', map_location='cpu'))
    classifier.eval()
    validation_logits = np.load(destination / 'best_validation_logits.npy')
    table, metrics = cell_class_table(labels[validation_rows], validation_logits.argmax(1),
        validation_rows, 154, donors)
    table['class_name'] = classes
    table.to_csv(destination / 'validation_per_class.tsv', sep='\t', index=False)
    write_json(destination / 'validation_metrics.json', metrics)
    write_json(status_file, {
        'status': 'COMPLETE',
        'cap': cap,
        'pid': os.getpid(),
        'physical_GPU_UUID': physical_uuid,
        'seed': 100,
        'n_train': len(train_rows),
        'n_validation': len(validation_rows),
        'n_internal_test': 0,
        'best_decoder_epoch': best_epoch,
        'best_validation_Macro_F1': best_score,
        'external_evaluation_status': 'PENDING',
        'started_unix': started,
        'completed_unix': time.time(),
        'protocol_sha256': hashlib.sha256((ROOT / 'execution_contract/EXECUTION_PROTOCOL.json').read_bytes()).hexdigest(),
    })
except BaseException as error:
    write_json(status_file, {'status': 'FAILED', 'cap': cap, 'pid': os.getpid(),
        'physical_GPU_UUID': physical_uuid, 'error': repr(error), 'traceback': traceback.format_exc(),
        'started_unix': started, 'failed_unix': time.time()})
    raise
