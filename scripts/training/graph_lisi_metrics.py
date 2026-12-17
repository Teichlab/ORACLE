from pathlib import Path
import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ['XLA_FLAGS']='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4'
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
import json,hashlib,subprocess
import numpy as np,pandas as pd
from scipy import sparse
from scipy.io import mmwrite
import jax
jax.config.update('jax_enable_x64',True)
from scib_metrics.utils import compute_simpson_index
from threadpoolctl import threadpool_limits
threadpool_limits(4)
root = Path(os.environ.get("HOCA_RELEASE", os.environ.get("HOCA_ORACLE_ROOT", str(Path(os.environ.get("HOCA_DATA", "data")) / "oracle")))).expanduser().resolve()
w = root / "SI14"
(w / "runtime").mkdir(parents=True, exist_ok=True)
cpp_source = Path(__file__).with_name("knn_graph_seed100.cpp")
if not cpp_source.exists():
    cpp_source = w / "runtime/knn_graph_seed100.cpp"
methods=['PCA_HVG','Harmony_PCA','Scanorama','Seurat_RPCA','scVI','public_scGPT','ORACLE','BBKNN_graph']
names={'PCA_HVG':'PCA','Harmony_PCA':'Harmony','Scanorama':'Scanorama','Seurat_RPCA':'Seurat RPCA','scVI':'scVI','public_scGPT':'scGPT','ORACLE':'ORACLE','BBKNN_graph':'BBKNN'}
obs=pd.read_csv(w/'reference/PI_labels.tsv.gz',sep='\t',index_col='cell_id')
identity = pd.read_csv(w / 'reference/PI_CellTypist_labels.tsv.gz', sep='\t', index_col='cell_id')
assert identity.index.equals(obs.index)
assert identity.sample_id.equals(obs.sample_id)
fine = identity.CellTypist_celltype_level4.to_numpy(str)
assert pd.Series(fine).notna().all()
identity_labels_sha256 = hashlib.sha256(identity.reset_index()[['cell_id','CellTypist_celltype_level3','CellTypist_celltype_level4']].to_csv(sep='\t', index=False).encode()).hexdigest()
libraries = sorted(obs.sample_id.unique())
library_codes = pd.Categorical(obs.sample_id, categories=libraries).codes
binary=w/'runtime/knn_graph_seed100'
if not binary.exists():subprocess.run(['g++','-O3','-std=c++11',str(cpp_source),'-o',str(binary)],check=True,capture_output=True)
graphs={}
cache={}
coverage=[]
fingerprints=[]
common=np.ones(len(obs),bool)
for method in methods:
 graph=sparse.load_npz(w/f'arrays/{method}_n15_connectivities.npz').tocsr()
 graph.setdiag(0)
 graph.eliminate_zeros()
 graph.sort_indices()
 graphs[method]=graph
 graph_hash=hashlib.sha256(graph.indptr.tobytes()+graph.indices.tobytes()+graph.data.tobytes()).hexdigest()
 fingerprints.append({'method':method,'graph_sha256':graph_hash})
 prefix=w/f'arrays/{method}_path90'
 receipt=prefix.with_suffix('.json')
 store=prefix.with_suffix('.npz')
 if store.exists() and receipt.exists() and json.loads(receipt.read_text())['graph_sha256']==graph_hash:
  stored=np.load(store)
  indices=stored['indices']
  distances=stored['distances']
  valid=stored['valid']
 else:
  mtx=w/f'arrays/{method}_path90_input.mtx'
  mmwrite(mtx,graph,symmetry='general')
  subprocess.run([str(binary),str(mtx),str(prefix),'90','1','100'],check=True,capture_output=True,text=True)
  cols=['row']+list(range(90))
  index_table=pd.read_csv(str(prefix)+'_indices_0.txt',header=None,names=cols,index_col=0)
  distance_table=pd.read_csv(str(prefix)+'_distances_0.txt',header=None,names=cols,index_col=0)
  indices=np.full((len(obs),90),-1,np.int32)
  distances=np.full((len(obs),90),np.nan,np.float64)
  indices[index_table.index.to_numpy()-1]=index_table.fillna(0).to_numpy(dtype=np.int32)-1
  distances[distance_table.index.to_numpy()-1]=distance_table.to_numpy(dtype=np.float64)
  valid=(indices>=0).all(axis=1)&np.isfinite(distances).all(axis=1)
  np.savez_compressed(store,indices=indices,distances=distances,valid=valid)
  receipt.write_text(json.dumps({'method':method,'graph_sha256':graph_hash,'cells':len(obs),'valid90':int(valid.sum()),'seed':100},indent=2))
  mtx.unlink()
  Path(str(prefix)+'_indices_0.txt').unlink()
  Path(str(prefix)+'_distances_0.txt').unlink()
 cache[method]=(indices,distances)
 common &= valid
 coverage.append({'method':method,'valid90':int(valid.sum()),'unavailable90':int((~valid).sum())})
 print('paths',method,int(valid.sum()),flush=True)
selected_rows=np.flatnonzero(common)
all_scores=[]
all_library=[]
tradeoff=[]
for method in methods:
 indices,distances=cache[method]
 simpson=np.asarray(compute_simpson_index(knn_dists=distances[common],knn_idx=indices[common],row_idx=selected_rows[:,None],labels=library_codes,n_labels=8,perplexity=30,tol=1e-5))
 ilisi=1/simpson
 scaled=(ilisi-1)/7
 graph=graphs[method]
 row_indices=np.repeat(np.arange(len(obs)),np.diff(graph.indptr))
 weights=graph.data.astype(np.float64)
 total=np.bincount(row_indices,weights=weights,minlength=len(obs))
 purity=np.bincount(row_indices,weights=weights*(fine[graph.indices]==fine[row_indices]),minlength=len(obs))/total
 same=np.bincount(row_indices,weights=weights*(library_codes[graph.indices]==library_codes[row_indices]),minlength=len(obs))/total
 frame=pd.DataFrame({'cell_id':obs.index[common],'sample_id':obs.sample_id.to_numpy()[common],'method':method,'raw_iLISI':ilisi,'scaled_iLISI':scaled,'celltypist_level4_weighted_graph_purity':purity[common],'same_library_weighted_graph_fraction':same[common]})
 all_scores.append(frame)
 per=frame.groupby('sample_id').agg(cells=('cell_id','size'),scaled_iLISI_median=('scaled_iLISI','median'),celltypist_level4_weighted_graph_purity=('celltypist_level4_weighted_graph_purity','mean'),same_library_weighted_graph_fraction=('same_library_weighted_graph_fraction','mean')).reset_index()
 per['method']=method
 all_library.append(per)
 samemean=float(per.same_library_weighted_graph_fraction.mean())
 tradeoff.append({'method':method,'display_name':names[method],'sample_mixing_iLISI':float(np.median(scaled)),'celltypist_level4_weighted_graph_purity_mean8libraries':float(per.celltypist_level4_weighted_graph_purity.mean()),'same_library_fraction_mean8libraries':samemean,'marker_area_pt2':76+112*(1-samemean),'evaluated_cells':len(selected_rows),'libraries':8})
 print('LISI',method,flush=True)
pd.concat(all_scores).to_csv(w/'tables/all8_per_cell_graph_scores.tsv.gz',sep='\t',index=False)
pd.concat(all_library).to_csv(w/'tables/library_graph_scores.tsv',sep='\t',index=False)
pd.DataFrame(tradeoff).to_csv(w/'tables/all8_graph_iLISI_structure_tradeoff.tsv',sep='\t',index=False)
pd.DataFrame(coverage).to_csv(w/'tables/shortest_path_coverage.tsv',sep='\t',index=False)
pd.DataFrame(fingerprints).to_csv(w/'tables/evaluation_graph_fingerprints.tsv',sep='\t',index=False)
(w / 'tables/graph_identity_provenance.json').write_text(json.dumps({
 'status': 'COMPLETE', 'identity_label_source': 'CellTypist Level4 expression-derived assignments',
 'identity_label_column': 'CellTypist_celltype_level4', 'identity_labels_sha256': identity_labels_sha256,
 'label_file_sha256': hashlib.sha256((w / 'reference/PI_CellTypist_labels.tsv.gz').read_bytes()).hexdigest(),
 'identity_types_observed': int(identity.CellTypist_celltype_level4.nunique()),
 'identity_classes_in_classifier': 154, 'cells': len(obs), 'libraries': len(libraries),
 'methods': methods, 'all_methods_share_identity_assignments': True,
 'reference_training_excludes_PI': True, 'graphs_unchanged': True,
 'UMAP_coordinates_used_for_metrics': False, 'seed': 100,
}, indent=2))
print('GRAPH METRICS COMPLETE',flush=True)
