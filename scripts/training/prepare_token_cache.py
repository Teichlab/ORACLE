"""Build a deterministic per-cell official-scGPT token cache from registered counts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
import os
import random
import time

import h5py
import numpy as np

ROOT = Path(os.environ['HOCA_CAP_ROOT'])
CACHE = Path(os.environ.get('HOCA_TOKEN_CACHE', ROOT / 'cache'))

def tokenize_count_block(start, end, input_path, mapping, pad_id, cls_id):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = '1'
    import torch
    from scgpt.data_collator import DataCollator
    from scgpt.preprocess import binning
    random.seed(100)
    np.random.seed(100)
    torch.manual_seed(100)
    torch.set_num_threads(1)
    collator = DataCollator(do_padding=True, pad_token_id=pad_id, pad_value=-2,
                            do_mlm=False, do_binning=True, max_length=1200,
                            sampling=True, keep_first_n_tokens=1)
    gene_cache = np.load(CACHE / 'gene_tokens.npy', mmap_mode='r+')
    value_cache = np.load(CACHE / 'value_tokens.npy', mmap_mode='r+')
    length_cache = np.load(CACHE / 'token_lengths.npy', mmap_mode='r+')
    with h5py.File(input_path, 'r') as handle:
        pointers = handle['X/indptr'][start:end + 1]
        offset = int(pointers[0])
        data = handle['X/data'][offset:int(pointers[-1])]
        indices = handle['X/indices'][offset:int(pointers[-1])]
    assert np.isfinite(data).all() and (data >= 0).all()
    assert np.equal(data, np.floor(data)).all()
    assert (indices >= 0).all() and (indices < len(mapping)).all()
    unmapped_only = 0
    for row in range(start, end):
        position = row - start
        lo = int(pointers[position]) - offset
        hi = int(pointers[position + 1]) - offset
        gene_ids = mapping[indices[lo:hi]]
        values = data[lo:hi].astype(np.float32, copy=False)
        keep = (gene_ids >= 0) & (values > 0)
        gene_ids = gene_ids[keep]
        values = values[keep]
        if len(values):
            binned_values = binning(values, n_bins=51)
        else:
            binned_values = np.empty(0, dtype=np.float32)
            unmapped_only += 1
        tokens = torch.from_numpy(np.concatenate([[cls_id], gene_ids]).astype(np.int64))
        expressions = torch.from_numpy(np.concatenate([[-2], binned_values]).astype(np.float32))
        length_cache[row] = min(len(tokens), 1200)
        tokens, expressions = collator._sample_or_truncate_plus_pad(tokens, expressions, 1200)
        gene_cache[row] = tokens.numpy().astype(np.int32)
        value_cache[row] = expressions.numpy().astype(np.int8)
    gene_cache.flush()
    value_cache.flush()
    length_cache.flush()
    return {'start': start, 'end': end, 'unmapped_only_cells': unmapped_only}


if __name__ == '__main__':
    (ROOT / 'logs').mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    lease = (ROOT / 'logs/token_cache.lock').open('w')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    contract = json.loads((ROOT / 'execution_contract/EXECUTION_PROTOCOL.json').read_text())
    input_path = contract['source_h5ad']
    n_cells = contract['n_cells']
    before = Path(input_path).stat()
    with h5py.File(input_path, 'r') as handle:
        genes = handle['var/gene_symbol'].asstr()[:]
    vocab_path = Path(os.environ['HOCA_PRETRAINED_MODEL']) / 'vocab.json'
    vocab = json.loads(vocab_path.read_text())
    mapping = np.array([vocab.get(gene, -1) for gene in genes], dtype=np.int32)
    assert (mapping >= 0).sum() > 20000
    cache = CACHE
    for name, dtype, shape in [('gene_tokens', np.int32, (n_cells, 1200)),
                               ('value_tokens', np.int8, (n_cells, 1200)),
                               ('token_lengths', np.uint16, (n_cells,))]:
        path = cache / f'{name}.npy'
        if path.exists():
            existing = np.load(path, mmap_mode='r')
            assert existing.shape == shape and existing.dtype == dtype
        else:
            array = np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)
            array.flush()
            del array
    progress_path = cache / 'completed_token_blocks.json'
    done = json.loads(progress_path.read_text()) if progress_path.exists() else []
    completed = {item['start'] for item in done}
    blocks = [(start, min(start+5000, n_cells)) for start in range(0, n_cells, 5000)]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as executor:
        futures = [executor.submit(tokenize_count_block, start, end, input_path, mapping, vocab['<pad>'], vocab['<cls>'])
                   for start, end in blocks if start not in completed]
        for future in as_completed(futures):
            done.append(future.result())
            temporary = progress_path.with_suffix('.writing')
            temporary.write_text(json.dumps(sorted(done, key=lambda x:x['start']))+'\n')
            temporary.replace(progress_path)
            print(json.dumps({'blocks_complete':len(done),'blocks_total':len(blocks),
                              'cells_complete':sum(x['end']-x['start'] for x in done),
                              'elapsed_seconds':time.monotonic()-started}), flush=True)
    assert len(done) == len(blocks) and sum(x['end']-x['start'] for x in done) == n_cells
    assert sum(x['unmapped_only_cells'] for x in done) == 0
    after = Path(input_path).stat()
    assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    hashes = {}
    for name in ['gene_tokens.npy','value_tokens.npy','token_lengths.npy']:
        checksum=hashlib.sha256()
        with (cache/name).open('rb') as handle:
            for block in iter(lambda:handle.read(8388608),b''):checksum.update(block)
        hashes[name]=checksum.hexdigest()
    receipt={'status':'COMPLETE','seed':100,'n_cells':n_cells,'input_path':input_path,
             'input_cell_order_sha256':contract['cell_order_sha256'],
             'input_gene_order_sha256':contract['gene_order_sha256'],
             'matched_genes':int((mapping>=0).sum()),'max_length':1200,'n_bins':51,
             'workers':2,'block_cells':5000,'all_raw_entries_finite_nonnegative_integer':True,
             'source_stat_unchanged':True,'cache_hashes':hashes}
    (cache/'TOKEN_CACHE_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (ROOT/'execution_contract/full_counts_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
