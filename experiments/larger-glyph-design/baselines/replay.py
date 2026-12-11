"""Deterministic preservation/replay of every declared random draw and shift."""
from pathlib import Path
import hashlib,json
import numpy as np
import grade
HERE=Path(__file__).resolve().parent
p=json.loads((HERE/'protocol.json').read_text());r=json.loads((HERE/'results.json').read_text())
assert grade.sha(HERE/'grade.py')==p['grader_sha256']
m=grade.load(p['public_model'],'public_baseline_replay');ps=m.primitives(9,7);std=m.STD_GLYPH_MATS.astype(bool)
random_banks=[];shift_banks={name:[] for name in ('primary','majority')};shift_cases={name:[] for name in shift_banks};checks=1
for i in range(4):
 target=np.load(Path(p['design_root'])/'dev'/f'large-{i:02}'/'reference.npy').astype(bool)
 rng=np.random.default_rng(p['random_seed_base']+i);banks=[]
 for draw in range(128):
  bank=m.font(rng,ps,std,p['grammar_config']).astype(bool);banks.append(bank)
  a,classes=grade.set_metric(bank,target);b,nclasses=grade.np_metric(bank,target)
  expected=r['random_draws'][str(i)][draw]
  assert a==expected['mean_iou'];checks+=1
  assert np.allclose(classes,nclasses,rtol=0,atol=1e-12) and classes==expected['class_iou'];checks+=1
 random_banks.append(banks)
 for name in shift_banks:
  source=Path(p['control_root'])/'answers'/f'case-{i:02}-font.npy' if name=='primary' else Path(p['design_root'])/'dev'/f'large-{i:02}'/'majority.npy'
  bank=np.load(source).astype(bool);shifts=[];scores=[]
  for shift in range(1,12):
   rotated=np.roll(bank,shift,axis=0);shifts.append(rotated)
   a,classes=grade.set_metric(rotated,target);b,nclasses=grade.np_metric(rotated,target)
   expected=r['cyclic_shifts'][name][str(i)][shift-1]
   assert a==expected['mean_iou'];checks+=1
   assert np.allclose(classes,nclasses,rtol=0,atol=1e-12) and classes==expected['class_iou'];checks+=1
   scores.append(a)
  shift_banks[name].append(shifts);shift_cases[name].append(float(np.mean(scores)))
artifact=HERE/'all-draws-and-shifts.npz'
if artifact.exists():raise FileExistsError(artifact)
np.savez_compressed(artifact,random_grammar=np.asarray(random_banks,dtype=np.uint8),primary_shifts=np.asarray(shift_banks['primary'],dtype=np.uint8),majority_shifts=np.asarray(shift_banks['majority'],dtype=np.uint8))
result={'checks_passed':checks,'mismatches':0,'artifact_sha256':grade.sha(artifact),'artifact_bytes':artifact.stat().st_size,'results_sha256':grade.sha(HERE/'results.json'),'protocol_sha256':grade.sha(HERE/'protocol.json'),'replay_source_sha256':grade.sha(__file__),'shift_case_means':shift_cases,'shift_exact4case_bootstrap':{name:grade.bootstrap(values) for name,values in shift_cases.items()},'scope':'Every random and shifted bitmap deterministically regenerated from the frozen protocol, checked against every saved class-IoU score, and archived without selection. Original scoring results unchanged.'}
(HERE/'replay.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
