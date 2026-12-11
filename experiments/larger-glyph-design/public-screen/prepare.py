"""Create public-only 9x7 checkpoint bundle; no private fonts or references."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; EXT=Path('/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/larger-glyph-public-screen/public')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 proto=json.loads((HERE/'protocol.json').read_text());assert not EXT.exists();EXT.mkdir(parents=True)
 util=HERE/'public_model.py';source=Path('/tmp/wspnest-pr24-review/tasks/ocr-ctc-wsp/lib/ocr_model.py');assert sha(source)==proto['source_sha256']
 import sys;sys.path.insert(0,str(HERE));import public_model as pm
 rows=[]
 for i,seed in enumerate(proto['model_seeds']):
  src=ROOT/'dev'/f'large-{i:02}';case=EXT/f'case-{i:02}';case.mkdir();shutil.copyfile(src/'model.npz',case/'model.npz');assert sha(src/'model.npz')==json.loads((ROOT/'results.json').read_text())['rows'][4+i]['files_sha256']['model.npz']
  rng=np.random.default_rng(97720000+i);std=pm.STD_GLYPH_MATS
  np.save(case/'standard_glyphs.npy',std);texts=[''.join(rng.choice(list(pm.ALPHABET),6)) for _ in range(64)];images=np.stack([pm.render(t,rng,std) for t in texts]);np.save(case/'standard.npy',images);(case/'standard_text.json').write_text(json.dumps(texts)+'\n');shutil.copyfile(util,case/'public_model.py');shutil.copyfile(Path('/tmp/wspnest-pr24-review/LICENSE'),case/'LICENSE.upstream')
  rows.append({'case':i,'files_sha256':{p.name:sha(p) for p in sorted(case.iterdir())}})
 manifest={'canary':proto['canary'],'source_commit':proto['source_commit'],'protocol_sha256':sha(HERE/'protocol.json'),'public_model_sha256':sha(util),'cases':rows,'private_excluded':True};(EXT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'cases':len(rows),'root':str(EXT)}))
if __name__=='__main__':main()
