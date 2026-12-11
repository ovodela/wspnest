"""Audit public bundle, utility parity and frozen fidelity hashes."""
from pathlib import Path
import ast, hashlib, importlib.util, json
import numpy as np
HERE=Path(__file__).resolve().parent; EXT=Path('/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/larger-glyph-public-screen')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=json.loads((HERE/'protocol.json').read_text());manifest=json.loads((EXT/'public/manifest.json').read_text());fidelity=json.loads((HERE/'fidelity-results.json').read_text())
 assert p['public_manifest_sha256']==sha(EXT/'public/manifest.json');assert p['fidelity_source_sha256']==sha(HERE/'fidelity.py');assert p['public_model_sha256']==sha(HERE/'public_model.py');assert fidelity['all_cases_pass'] is True
 assert manifest['protocol_sha256']==sha(HERE/'preparation-protocol.json')
 import public_model as pm
 spec=importlib.util.spec_from_file_location('original_larger',HERE.parent/'prototype.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original);up=original.load();cfg=p['variant'];original.install(up,cfg)
 assert np.array_equal(pm.primitives(9,7),original.primitives(9,7));assert len(pm.primitives(9,7))==405
 checks=7;rows=[]
 for seed in (17,83,1001):
  assert np.array_equal(pm.sample_secondary_script(np.random.default_rng(seed)),original.font(np.random.default_rng(seed),original.primitives(9,7),pm.STD_GLYPH_MATS,cfg));checks+=1
  assert np.array_equal(pm.render('0123AE',np.random.default_rng(seed),pm.STD_GLYPH_MATS),original.renderer('0123AE',np.random.default_rng(seed),pm.STD_GLYPH_MATS));checks+=1
 def function_ast(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
 source=Path('/tmp/wspnest-pr24-review/tasks/ocr-ctc-wsp/lib/ocr_model.py').read_text().replace('y[2 + 7 * j]','y[2 + (K_W + 2) * j]')
 assert ast.dump(function_ast(source,'_adam_train_dual_script_ocr'))==ast.dump(function_ast((HERE/'public_model.py').read_text(),'_adam_train_dual_script_ocr'));checks+=1
 for i,case in enumerate(manifest['cases']):
  d=EXT/'public'/f'case-{i:02}'
  for name,digest in case['files_sha256'].items():assert sha(d/name)==digest;checks+=1
  with np.load(d/'model.npz',allow_pickle=False) as w:assert set(w.files)=={'W_conv1','b_conv1','W_conv2','b_conv2','W_ctc','b_ctc'};checks+=1
  font=np.load(d/'standard_glyphs.npy');assert font.shape==(12,9,7) and np.isin(font,[0,1]).all();checks+=1
  images=np.load(d/'standard.npy');texts=json.loads((d/'standard_text.json').read_text());assert images.shape==(64,11,60) and len(texts)==64;checks+=1
  with np.load(d/'model.npz',allow_pickle=False) as payload:weights={k:payload[k] for k in payload.files}
  logits=pm.forward(weights,images);expected=up.forward_ocr(weights,images);assert np.array_equal(logits,expected);assert pm.decode(logits)==up.ctc_greedy_decode(expected);checks+=2
  row=fidelity['rows'][i];assert row['model_sha256']==sha(d/'model.npz');assert row['fidelity_pass'];checks+=1
  rows.append({'case':i,'files_verified':len(case['files_sha256']),'fidelity_pass':True})
 report={'status':'pass','checks':checks,'rows':rows,'public_manifest_sha256':sha(EXT/'public/manifest.json'),'protocol_sha256':sha(HERE/'protocol.json'),'fidelity_sha256':sha(HERE/'fidelity-results.json'),'scope':'public files, preparation/fidelity protocol hashes, utility payload dimensions,405primitive equality,3sampler/render comparisons,4exactforward/CTC comparisons,trainingfunctionAST parity and allfourfrozenfidelityrows'}
 (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
