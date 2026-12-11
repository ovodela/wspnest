"""Supplementary larger-glyph baselines; complete fixed cohort, no selection."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
 os.environ[key]="1"
from pathlib import Path
import hashlib,json,itertools,importlib.util
import numpy as np
HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def set_metric(a,b):
 rows=[]
 for c in range(12):
  x=set(np.flatnonzero(a[c].reshape(-1)));y=set(np.flatnonzero(b[c].reshape(-1)));u=len(x|y);i=len(x&y)
  rows.append(i/u)
 return float(np.mean(rows)),rows

def np_metric(a,b):
 i=np.logical_and(a,b).sum((1,2));u=np.logical_or(a,b).sum((1,2));return float(np.mean(i/u)),(i/u).tolist()
def bootstrap(values):
 vals=[]
 for idx in itertools.product(range(4),repeat=4):vals.append(float(np.mean([values[i] for i in idx])))
 return {'n_ordered_resamples':len(vals),'mean':float(np.mean(vals)),'percentile_2_5':float(np.percentile(vals,2.5,method='linear')),'percentile_97_5':float(np.percentile(vals,97.5,method='linear')),'min':min(vals),'max':max(vals)}
def main():
 p=json.loads((HERE/'protocol.json').read_text());out=HERE/'results.json'
 if out.exists():raise FileExistsError('preserve results')
 assert sha(__file__)==p['grader_sha256'];checks=1
 control=Path(p['control_root']);design=Path(p['design_root']);public=Path(p['public_root']);
 assert sha(control/'FROZEN_MANIFEST.json')==p['control_manifest_sha256'];checks+=1
 for path,expected in p['input_sha256'].items():assert sha(path)==expected;checks+=1
 source=Path(p['public_model']);m=load(source,'larger_public_model');assert sha(source)==p['public_model_sha256'];checks+=1
 ps=m.primitives(9,7);std=m.STD_GLYPH_MATS.astype(bool)
 rows=[];random_scores={i:[] for i in range(4)};all_shift_scores={name:{i:[] for i in range(4)} for name in ('primary','majority')}
 for i in range(4):
  case=f'large-{i:02}';target=np.load(design/'dev'/case/'reference.npy').astype(bool);primary=np.load(control/'answers'/f'case-{i:02}-font.npy').astype(bool);majority=np.load(design/'dev'/case/'majority.npy').astype(bool)
  assert target.shape==primary.shape==majority.shape==(12,9,7);checks+=1
  methods={'primary':primary,'majority':majority,'standard':std,'all_ink':np.ones_like(target),'all_blank':np.zeros_like(target)}
  for name,bank in methods.items():
   s,c=set_metric(bank,target);n,nc=np_metric(bank,target);assert abs(s-n)<1e-12 and np.allclose(c,nc,rtol=0,atol=1e-12);checks+=2
   rows.append({'case':i,'method':name,'mean_iou':s,'class_iou':c,'numpy_mean_iou':n})
  for name,bank in (('primary',primary),('majority',majority)):
   shifts=[]
   for shift in range(1,12):
    s,c=set_metric(np.roll(bank,shift,axis=0),target);n,nc=np_metric(np.roll(bank,shift,axis=0),target);assert abs(s-n)<1e-12;checks+=1;shifts.append({'shift':shift,'mean_iou':s,'class_iou':c})
   all_shift_scores[name][i]=shifts
  rng=np.random.default_rng(p['random_seed_base']+i);draws=[]
  for draw in range(p['random_draws_per_case']):
   bank=m.font(rng,ps,std,p['grammar_config']).astype(bool);s,c=set_metric(bank,target);n,nc=np_metric(bank,target);assert abs(s-n)<1e-12;checks+=1;draws.append({'draw':draw,'mean_iou':s,'class_iou':c})
  random_scores[i]=draws
  rows.append({'case':i,'method':'random_grammar','mean_iou':float(np.mean([x['mean_iou'] for x in draws])),'class_iou_mean':[float(np.mean([x['class_iou'][c] for x in draws])) for c in range(12)],'draws':draws})
 results={'status':'complete fixed supplementary baselines; no best-of or method selection','canary':p['canary'],'protocol_sha256':sha(HERE/'protocol.json'),'grader_sha256':sha(__file__),'checks_passed':checks,'mismatches':0,'rows':rows,'random_draws':random_scores,'cyclic_shifts':all_shift_scores,'primary_case_means':[next(r['mean_iou'] for r in rows if r['case']==i and r['method']=='primary') for i in range(4)],'majority_case_means':[next(r['mean_iou'] for r in rows if r['case']==i and r['method']=='majority') for i in range(4)],'bootstrap_exact_4case':{name:bootstrap([next(r['mean_iou'] for r in rows if r['case']==i and r['method']==name) for i in range(4)]) for name in ('primary','majority','standard','all_ink','all_blank','random_grammar')},'limits':p['limitations']}
 results['means_by_method']={name:float(np.mean([next(r['mean_iou'] for r in rows if r['case']==i and r['method']==name) for i in range(4)])) for name in ('primary','majority','standard','all_ink','all_blank','random_grammar')}
 results['cyclic_shift_means']={name:float(np.mean([x['mean_iou'] for i in range(4) for x in all_shift_scores[name][i]])) for name in all_shift_scores}
 out.write_text(json.dumps(results,indent=2)+'\n');print(json.dumps({'checks_passed':checks,'means_by_method':results['means_by_method'],'cyclic_shift_means':results['cyclic_shift_means'],'bootstrap':results['bootstrap_exact_4case']}))
if __name__=='__main__':main()
