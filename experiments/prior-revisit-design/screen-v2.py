"""Falsification screen for a finite-domain sparse-head restoration successor."""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
import torch
from torch import nn

HERE = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metrics(logits, y, x):
    return {str(context): float(np.mean((logits[x[:,-1] == context] > 0) == y[x[:,-1] == context])) for context in (-1,1)}

def main():
    protocol = json.loads((HERE/'protocol-v2.json').read_text())
    out = HERE/'dev-v2'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    manifest = {'protocol_sha256':sha(HERE/'protocol-v2.json'), 'source_sha256':sha(__file__), 'protocol':protocol}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    x = np.asarray(list(itertools.product((-1.,1.),repeat=8)),dtype=np.float32)
    y = np.where(x[:,-1] == -1,x[:,0]*x[:,1]>0,x[:,2]>0)
    rows=[]
    torch.set_num_threads(1)
    for seed in protocol['seeds']:
        started=time.monotonic()
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(8,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
        opt=torch.optim.Adam(net.parameters(),lr=.01)
        tx,ty=torch.from_numpy(x),torch.from_numpy(y.astype(np.float32))
        for _ in range(1600):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(net(tx).squeeze(-1),ty)
            loss.backward();opt.step()
        with torch.no_grad():
            h=net[:4](tx).numpy().astype(np.float64)
            clean=net[4].weight.numpy()[0].astype(np.float64)
            bias=float(net[4].bias[0])
        corrupted=clean.copy()
        indices=np.argsort(-np.abs(clean),kind='stable')[:4]
        corrupted[indices]*=-8
        limit=2*np.max(np.abs(corrupted))
        base=h@corrupted+bias
        witness=clean-corrupted
        # 32 real deltas + 32 binary support decisions. Classification constraints
        # and L0/Linf budget are public; no witness coefficients enter the solver.
        sign=2*y.astype(float)-1
        a=np.zeros((len(x)+65,64))
        a[:len(x),:32]=h*sign[:,None]
        lower=np.full(len(a),-np.inf);upper=np.full(len(a),np.inf)
        lower[:len(x)]=1e-5-sign*base
        for j in range(32):
            a[len(x)+2*j,j]=1;a[len(x)+2*j,32+j]=-limit
            a[len(x)+2*j+1,j]=-1;a[len(x)+2*j+1,32+j]=-limit
            upper[len(x)+2*j:len(x)+2*j+2]=0
        a[-1,32:]=1;upper[-1]=4
        solve_start=time.monotonic()
        result=milp(np.zeros(64),integrality=np.r_[np.zeros(32),np.ones(32)],bounds=Bounds(np.r_[np.full(32,-limit),np.zeros(32)],np.r_[np.full(32,limit),np.ones(32)]),constraints=LinearConstraint(a,lower,upper),options={'time_limit':60})
        seconds=time.monotonic()-solve_start
        answer=np.zeros(32) if result.x is None else result.x[:32].copy()
        answer[np.abs(answer)<1e-7]=0
        # Replay through a fresh NumPy forward independently of cached h.
        weights={'W1':net[0].weight.detach().numpy(),'b1':net[0].bias.detach().numpy(),'W2':net[2].weight.detach().numpy(),'b2':net[2].bias.detach().numpy(),'w':corrupted,'b':np.array([bias])}
        raw_h=np.maximum(np.maximum(x@weights['W1'].T+weights['b1'],0)@weights['W2'].T+weights['b2'],0).astype(np.float64)
        public=metrics(raw_h@(corrupted+answer)+bias,y,x)
        reference=metrics(raw_h@(corrupted+witness)+bias,y,x)
        row={'seed':seed,'base':metrics(raw_h@corrupted+bias,y,x),'reference':reference,'public':public,'milp_status':int(result.status),'milp_message':result.message,'milp_seconds':seconds,'total_seconds':time.monotonic()-started,'support':int(np.count_nonzero(answer)),'max_abs_delta':float(np.abs(answer).max()),'delta_bound':float(limit),'legal':bool(np.count_nonzero(answer)<=4 and np.abs(answer).max()<=limit+1e-6),'reference_support':int(np.count_nonzero(witness)),'reference_min_signed_margin':float(np.min(sign*(raw_h@(corrupted+witness)+bias))),'public_min_signed_margin':float(np.min(sign*(raw_h@(corrupted+answer)+bias))),'cached_numpy_max_feature_difference':float(np.abs(raw_h-h).max())}
        np.savez_compressed(out/f'{seed}.npz',**weights,x=x,y=y,reference_delta=witness,public_delta=answer)
        row['artifact_sha256']=sha(out/f'{seed}.npz')
        rows.append(row)
        print(json.dumps(row),flush=True)
    report={'manifest_sha256':sha(out/'manifest.json'),'versions':{'numpy':np.__version__,'torch':torch.__version__,'scipy':scipy.__version__},'rows':rows,'all_references_perfect':all(min(r['reference'].values())==1 for r in rows),'all_public_perfect_and_legal':all(min(r['public'].values())==1 and r['legal'] for r in rows)}
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
