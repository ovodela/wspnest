"""Grade the complete frozen larger-glyph control with two IoU implementations."""
from pathlib import Path
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 p=json.loads((HERE/'protocol.json').read_text());out=HERE/'results.json'
 if out.exists():raise FileExistsError('Preserve completed grading')
 assert sha(__file__)==p['grader_sha256']
 control=Path(p['control_root']);manifest_path=control/'FROZEN_MANIFEST.json'
 assert sha(manifest_path)==p['control_manifest_sha256'];checks=2
 manifest=json.loads(manifest_path.read_text())
 assert manifest['status']=='all_four_answers_frozen_before_hidden_grading';checks+=1
 assert [r['case'] for r in manifest['cases']]==[0,1,2,3];checks+=1
 assert sha(control/'strong_control.py')==manifest['source_sha256']==p['control_source_sha256'];checks+=1
 assert sha(control/'STRONG_PROTOCOL.md')==manifest['protocol_sha256']==p['control_protocol_sha256'];checks+=1
 for path,expected in p['input_sha256'].items():assert sha(path)==expected;checks+=1
 public_manifest=json.loads(Path(p['public_manifest']).read_text());prepared=[];audited={}
 # Complete answer and public-source audit is a barrier before overlap scores.
 for row in manifest['cases']:
  index=row['case'];case=f'case-{index:02}';public=Path(p['public_root'])/case
  assert row['public_sha256']==public_manifest['cases'][index]['files_sha256'];checks+=1
  for name,expected in row['artifacts'].items():
   path=control/'answers'/name;assert sha(path)==expected;checks+=1;audited[str(path)]=expected
  for name,expected in row['public_sha256'].items():
   path=public/name;assert sha(path)==expected;checks+=1;audited[str(path)]=expected
  provenance=json.loads((control/'answers'/f'{case}-provenance.json').read_text())
  assert provenance['case']==index and provenance['source_sha256']==manifest['source_sha256'];checks+=1
  assert provenance['public_sha256']==row['public_sha256'];checks+=1
  assert provenance['runtime_sec']==row['runtime_sec'];checks+=1
  path=Path(row['font_path']);assert path==control/'answers'/f'{case}-font.npy';checks+=1
  assert sha(path)==row['font_sha256'];checks+=1
  bank=np.load(path,allow_pickle=False)
  assert bank.shape==(12,9,7) and np.all((bank==0)|(bank==1));checks+=1
  assert bank.sum((1,2)).tolist()==row['density_counts'];checks+=1
  pair=np.count_nonzero(bank[:,None]!=bank[None,:],axis=(2,3))
  assert int(pair[np.triu_indices(12,1)].min())==row['minimum_pairwise_hamming'];checks+=1
  original=Path(p['design_root'])/'dev'/f'large-{index:02}'
  with np.load(public/'model.npz',allow_pickle=False) as a,np.load(original/'model.npz',allow_pickle=False) as b:
   assert set(a.files)==set(b.files);checks+=1
   for key in a.files:assert np.array_equal(a[key],b[key]);checks+=1
  prepared.append((row,bank,original/'reference.npy'))
 results=[]
 for metadata,bank,target_path in prepared:
  target=np.load(target_path,allow_pickle=False)
  assert target.shape==(12,9,7) and np.all((target==0)|(target==1));checks+=1
  classes=[]
  for c in range(12):
   a=set(np.flatnonzero(bank[c].reshape(-1)));b=set(np.flatnonzero(target[c].reshape(-1)))
   union=len(a|b);intersection=len(a&b)
   classes.append({'class':c,'intersection':intersection,'union':union,'iou':intersection/union,'dice':2*intersection/(len(a)+len(b)),'pixel_accuracy':1-len(a^b)/63})
  set_iou=float(sum(r['iou'] for r in classes)/12)
  aa=bank.astype(bool);bb=target.astype(bool)
  inter=np.logical_and(aa,bb).sum((1,2));union=np.logical_or(aa,bb).sum((1,2));vector_iou=inter/union
  assert np.allclose(vector_iou,[r['iou'] for r in classes],rtol=0,atol=1e-12);checks+=1
  assert abs(set_iou-float(np.mean(vector_iou)))<1e-12;checks+=1
  reference_iou=np.logical_and(bb,bb).sum((1,2))/np.logical_or(bb,bb).sum((1,2))
  assert np.array_equal(reference_iou,np.ones(12));checks+=1
  results.append({'case':metadata['case'],'answer_sha256':metadata['font_sha256'],'reference_sha256':sha(target_path),'mean_iou':set_iou,'numpy_mean_iou':float(np.mean(vector_iou)),'mean_dice':float(np.mean([r['dice'] for r in classes])),'pixel_accuracy':float(np.mean([r['pixel_accuracy'] for r in classes])),'classes':classes,'reference_iou':1.,'binary_shape_valid':True,'runtime_sec':metadata['runtime_sec'],'candidate_evaluations':metadata['candidate_evaluations']})
 mean=float(np.mean([r['mean_iou'] for r in results]))
 result={'canary':p['canary'],'status':'complete four-case fixed control independently graded','grading_protocol_sha256':sha(HERE/'protocol.json'),'grader_sha256':sha(__file__),'control_manifest_sha256':sha(manifest_path),'control_source_sha256':manifest['source_sha256'],'control_protocol_sha256':manifest['protocol_sha256'],'audited_artifact_sha256':audited,'checks_passed':checks,'mismatches':0,'rows':results,'mean_iou':mean,'all_cases_retained':True,'local_public_control_gate_pass':bool(mean<.65),'limit':p['limitations']}
 out.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'mean_iou':mean,'cases':[r['mean_iou'] for r in results],'local_public_control_gate_pass':result['local_public_control_gate_pass'],'checks_passed':checks,'mismatches':0}))

if __name__=='__main__':main()
