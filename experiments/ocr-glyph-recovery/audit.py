"""Integrity and replay checks for the frozen glyph recovery screen."""
from pathlib import Path
import hashlib,json
import numpy as np
import screen
HERE=Path(__file__).resolve().parent
p=json.loads((HERE/'protocol.json').read_text());r=json.loads((HERE/'results.json').read_text());root=Path(p['external_root']);checks=0
for path,expected in [(HERE/'protocol.json',r['protocol_sha256']),(HERE/'screen.py',p['runner_sha256']),(Path(p['source']),p['source_sha256']),(root/'frozen-predictions.json',r['frozen_predictions_sha256'])]:
 assert screen.sha(path)==expected;checks+=1
assert (root/'results.json').read_bytes()==(HERE/'results.json').read_bytes();checks+=1
for path,expected in p['input_sha256'].items():
 assert screen.sha(path)==expected;checks+=1
for row in r['rows']:
 i=row['case'];case=root/f'case-{i:02}';target=np.load(case/'private-reference.npy')
 assert screen.sha(case/'private-reference.npy')==row['target_sha256'];checks+=1
 for method in ('top1','majority'):
  arr=np.load(case/f'{method}.npy');assert arr.shape==(12,7,5) and np.all((arr==0)|(arr==1));checks+=1
  got=screen.overlap(arr,target)
  assert abs(got['mean_iou']-row['methods'][method]['mean_iou'])<1e-12;checks+=1
 assert row['methods']['reference']['mean_iou']==1.;checks+=1
 assert row['reference_fidelity_pass'];checks+=1
result={'checks_passed':checks,'mismatches':0,'scope':'protocol/source/model/inverse hashes; prediction legality; private-template score replay; fresh OCR fidelity flags'}
screen.write(HERE/'audit.json',result)
print(json.dumps(result))
