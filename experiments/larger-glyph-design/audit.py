"""Independent NumPy float64 replay of frozen paired glyph screen."""
from pathlib import Path
import importlib.util,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def forward(w,x):
 p=np.lib.stride_tricks.sliding_window_view(x,w['W_conv1'].shape[2],axis=2)
 h=np.maximum(np.einsum('bhtk,chk->btc',p,w['W_conv1'])+w['b_conv1'],0)
 hp=np.pad(h,((0,0),(1,1),(0,0)))
 z=sum(hp[:,i:i+h.shape[1],:]@w['W_conv2'][:,i,:].T for i in range(3))
 h2=np.maximum(z+w['b_conv2'],0)
 return h2@w['W_ctc']+w['b_ctc']
def main():
 spec=importlib.util.spec_from_file_location('large_screen',HERE/'prototype.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 proto=json.loads((HERE/'protocol.json').read_text()); result=json.loads((HERE/'results.json').read_text())
 assert sha(HERE/'prototype.py')==proto['runner_sha256'] and sha(m.SRC)==proto['upstream_sha256']
 assert result['protocol_sha256']==sha(HERE/'protocol.json')
 checks=3; rows=[]
 for row in result['rows']:
  cfg=proto['variants'][row['variant']];dest=HERE/'dev'/f"{row['variant']}-{row['case']:02}"
  for name,digest in row['files_sha256'].items():assert sha(dest/name)==digest;checks+=1
  original=m.load();std=m.install(original,cfg);true=np.load(dest/'reference.npy');top=np.load(dest/'top.npy');majority=np.load(dest/'majority.npy')
  assert np.array_equal(true,m.font(np.random.default_rng(row['seed']),m.primitives(*cfg['shape']),std,cfg));checks+=1
  for bank in (true,top,majority):assert bank.shape==(12,*cfg['shape']) and np.isin(bank,[0,1]).all();checks+=1
  for bank,key in ((top,'top_iou'),(majority,'majority_iou')):
   vals=[float(np.logical_and(a,b).sum())/float(np.logical_or(a,b).sum()) for a,b in zip(bank,true)]
   assert abs(float(np.mean(vals))-row[key])<1e-12;checks+=1
  with np.load(dest/'model.npz') as data:w={k:data[k].astype(np.float64) for k in data.files}
  for bank,offset,key in ((true,3000,'reference_cer'),(std,4000,'standard_cer'),(top,5000,'top_cer'),(majority,6000,'majority_cer')):
   rng=np.random.default_rng(row['seed']+offset);text=[''.join(rng.choice(list(m.CHARS),6)) for _ in range(512)]
   x=np.stack([m.renderer(t,rng,bank,.06) for t in text]);logits=forward(w,x.astype(np.float64));pred=original.ctc_greedy_decode(logits);cer=original.compute_cer(pred,text)
   assert cer==row[key];checks+=1
  rows.append({'variant':row['variant'],'case':row['case'],'all_four_independent_forward_CERs_exact':True,'control_IoUs_exact':True})
 report={'status':'pass','checks':checks,'rows':rows,'canary':m.CANARY,'source_sha256':sha(__file__),'scope':'All8savedmodels/fonts/controls; independently writtenfloat64forward on512freshlines perbank; metric+source/artifacthashchecks'}
 (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
