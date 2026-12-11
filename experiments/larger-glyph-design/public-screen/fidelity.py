"""Fresh frozen-reference confirmation; no fitting or answer reselection."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import hashlib,json,time
import numpy as np
import public_model as pm
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EXTERNAL=Path('/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/larger-glyph-public-screen')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def evaluate(weights,bank,seed,n):
 rng=np.random.default_rng(seed);texts=[''.join(rng.choice(list(pm.ALPHABET),6)) for _ in range(n)];images=np.stack([pm.render(t,rng,bank,.06) for t in texts]);pred=pm.decode(pm.forward(weights,images));cer=pm.compute_cer(pred,texts)
 return {'seed':seed,'n':n,'cer':cer,'image_sha256':hashlib.sha256(images.tobytes()).hexdigest(),'text_sha256':hashlib.sha256(json.dumps(texts).encode()).hexdigest()}
def main():
 p=json.loads((HERE/'protocol.json').read_text());f=p['fidelity'];assert sha(__file__)==p['fidelity_source_sha256'];assert sha(HERE/'public_model.py')==p['public_model_sha256']
 manifest=json.loads((EXTERNAL/'public/manifest.json').read_text());assert sha(EXTERNAL/'public/manifest.json')==p['public_manifest_sha256']
 out=EXTERNAL/'fidelity'
 if out.exists():raise FileExistsError('preserve previous result')
 out.mkdir();(out/'manifest.json').write_text(json.dumps({'protocol':p,'protocol_sha256':sha(HERE/'protocol.json'),'source_sha256':sha(__file__)},indent=2)+'\n');rows=[];started=time.monotonic()
 for i in range(4):
  source=ROOT/'dev'/f'large-{i:02}';target=np.load(source/'reference.npy',allow_pickle=False);public=EXTERNAL/'public'/f'case-{i:02}';std=np.load(public/'standard_glyphs.npy',allow_pickle=False)
  with np.load(public/'model.npz',allow_pickle=False) as data:weights={k:data[k] for k in data.files}
  assert sha(public/'model.npz')==manifest['cases'][i]['files_sha256']['model.npz']
  batches=[]
  for j in range(8):
   sec=evaluate(weights,target,f['batch_seed_base']+i*100+j*2,256);standard=evaluate(weights,std,f['batch_seed_base']+i*100+j*2+1,256);batches.append({'secondary':sec,'standard':standard,'pass':max(sec['cer'],standard['cer'])<=.01})
  pooled={'secondary':evaluate(weights,target,f['pooled_seed_base']+i*2,2048),'standard':evaluate(weights,std,f['pooled_seed_base']+i*2+1,2048)}
  pooled_pass=max(pooled['secondary']['cer'],pooled['standard']['cer'])<=.01
  row={'case':i,'model_sha256':sha(public/'model.npz'),'target_sha256':sha(source/'reference.npy'),'batches':batches,'pooled':pooled,'batch_pass_count':sum(r['pass'] for r in batches),'pooled_pass':pooled_pass,'fidelity_pass':pooled_pass and sum(r['pass'] for r in batches)>=7}
  rows.append(row);(out/f'case-{i:02}.json').write_text(json.dumps(row,indent=2)+'\n');print(json.dumps({k:v for k,v in row.items() if k not in ('batches','model_sha256','target_sha256')}),flush=True)
 result={'status':'complete','canary':p['canary'],'protocol_sha256':sha(HERE/'protocol.json'),'source_sha256':sha(__file__),'public_model_sha256':sha(HERE/'public_model.py'),'all_cases_pass':all(r['fidelity_pass'] for r in rows),'rows':rows,'seconds':time.monotonic()-started,'limitations':['Frozen learned font fidelity, not native difficulty or inversion identifiability.','New reference samples generated after public bundle freeze; no model changes or selection.']}
 (HERE/'fidelity-results.json').write_text(json.dumps(result,indent=2)+'\n');(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
