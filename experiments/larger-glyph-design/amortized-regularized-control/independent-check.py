"""Verify all candidate states, synthetic selection, and public predictions before grading."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,importlib.util,json
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;BASE=HERE.parent/'amortized-control';WORKSPACE=HERE.parents[3]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def module(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 assert not (HERE/'independent-check.json').exists()
 freeze=read(HERE/'freeze.json');protocol=read(HERE/'protocol.json');selection=read(HERE/'selection-freeze.json')
 assert sha(HERE/'run.py')==freeze['run_source_sha256']==protocol['run_sha256'];assert sha(HERE/'protocol.json')==freeze['protocol_sha256']==selection['protocol_sha256'];assert sha(HERE/'selection-freeze.json')==freeze['selection_sha256'];assert sha(BASE/'shadow-data.npz')==freeze['base_shadow_data_sha256']==protocol['shadow_data_sha256'];assert sha(BASE/'run.py')==protocol['base_run_sha256']
 base=module(BASE/'run.py','base_audit_regularized');run=module(HERE/'run.py','regularized_audit');public=module(HERE.parent/'public-screen/public_model.py','regularized_public_audit');probes,classes=base.make_probes(public)
 data=np.load(BASE/'shadow-data.npz',allow_pickle=False);fit=data['fit_features'].reshape(-1,780);mu=fit.mean(0);sd=np.maximum(fit.std(0),1e-4);vx=(data['validation_features'].reshape(-1,780)-mu)/sd;truth=data['validation_glyphs'];states={};records=selection['candidate_records']
 assert len(records)==15 and len({r['name'] for r in records})==15
 for rec in records:
  name=rec['name'];path=HERE/f'{name}.npz';assert sha(path)==freeze['candidate_files_sha256'][name]==selection['candidate_files_sha256'][name]
  with np.load(path,allow_pickle=False) as z:state={k:z[k] for k in z.files if k!='kind'}
  states[name]=state
  for v in state.values():assert np.isfinite(v).all()
  prob=run.ridge_predict(state,vx) if rec['family']=='ridge' else run.mlp_predict(state,vx,base)
  assert prob.shape==(64*12,63) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
  metrics=run.metric(prob,truth,base)
  for key,value in metrics.items():assert abs(value-rec[key])<1e-15
 selected=sorted(records,key=lambda r:(-r['probability_expected_iou'],-r['threshold_0.5'],r['name']))[0]['name'];assert selected==selection['selected_primary']==freeze['selected_primary']
 assert [(r['cohort'],r['case']) for r in freeze['answers']]==[(c,i) for c,n in [('original',4),('fresh',8)] for i in range(n)]
 for row in freeze['answers']:
  cohort,index=row['cohort'],row['case'];path=HERE/'answers'/f'{cohort}-{index:02}.json';assert sha(path)==row['answer_sha256'];answer=read(path)
  assert answer['selected_primary']==selected and set(answer['candidates'])==set(states)
  publicdir=WORKSPACE/'evaluation-artifacts'/('larger-glyph-public-screen' if cohort=='original' else 'larger-glyph-fresh-screen-v1')/'public'/f'case-{index:02}'
  for name,digest in row['public_files_sha256'].items():assert sha(publicdir/name)==digest
  with np.load(publicdir/'model.npz',allow_pickle=False) as z:weights=dict(z)
  x=(base.features(weights,probes,classes)-mu)/sd
  for rec in records:
   name=rec['name'];prob=run.ridge_predict(states[name],x) if rec['family']=='ridge' else run.mlp_predict(states[name],x,base);saved=answer['candidates'][name];expected=np.asarray(saved['probabilities']);assert expected.shape==(12,9,7) and np.array_equal(expected,prob.reshape(12,9,7))
   for method,bank in base.decisions(prob).items():
    a=np.asarray(saved['predictions'][method]);assert a.shape==(12,9,7) and np.isin(a,[0,1]).all() and np.array_equal(a,bank[0])
 result={'status':'PASS','canary':freeze['canary'],'freeze_sha256':sha(HERE/'freeze.json'),'selection_sha256':sha(HERE/'selection-freeze.json'),'selected_primary':selected,'synthetic_validation_replayed':15,'public_candidate_predictions_replayed':180,'private_targets_read':False}
 (HERE/'independent-check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
