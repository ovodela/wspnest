"""Parity check for the four public larger-glyph bundles only."""
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np
ROOT=Path('/opt/public')
spec=importlib.util.spec_from_file_location('pm',Path('/opt/portable/public_model.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=[]
for i in range(4):
 p=ROOT/f'case-{i:02}'
 with np.load(p/'model.npz',allow_pickle=False) as z:w=dict(z)
 x=np.load(p/'standard.npy',allow_pickle=False)
 logits=m.forward_ocr(w,x)
 rows.append({'case':i,'logits_shape':list(logits.shape),'logits_sha256':hashlib.sha256(logits.tobytes()).hexdigest(),'predictions_sha256':hashlib.sha256(logits.argmax(-1).tobytes()).hexdigest(),'finite':bool(np.isfinite(logits).all())})
assert all(r['logits_shape']==[64,54,13] and r['finite'] for r in rows)
print(json.dumps({'status':'pass','utility_sha256':hashlib.sha256(Path('/opt/portable/public_model.py').read_bytes()).hexdigest(),'rows':rows},sort_keys=True))
