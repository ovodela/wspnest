from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def state_vector(model): return torch.cat([x.detach().flatten() for x in model.parameters()])

def train(init, x, y, subset, steps=200):
    model=Net(x.shape[1]); model.load_state_dict(init)
    opt=torch.optim.SGD(model.parameters(),lr=.05)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=((model(x[subset])-y[subset])**2).mean()
        loss.backward(); opt.step()
    return model

def per_example_init_grad(init,x,y):
    out=[]
    for i in range(len(x)):
        model=Net(x.shape[1]); model.load_state_dict(init)
        loss=(model(x[i:i+1])-y[i:i+1]).square().mean()
        grad=torch.autograd.grad(loss,model.parameters())
        out.append(torch.cat([g.flatten() for g in grad]).detach())
    return torch.stack(out)

def scores(init,final,x,y,k):
    with torch.no_grad():
        li=(Net(x.shape[1]));li.load_state_dict(init); lf=Net(x.shape[1]);lf.load_state_dict(final.state_dict() if hasattr(final,'state_dict') else final)
        before=(li(x)-y).square(); after=(lf(x)-y).square()
    delta=state_vector(lf)-state_vector(li)
    grads=per_example_init_grad(init,x,y)
    controls={
      'loss_drop':(before-after).numpy(),
      'gradient_delta':(-grads@delta).numpy(),
      'random':np.random.default_rng(123).random(len(x)),
    }
    return controls

def metrics(rank, truth, k):
    picked=np.argsort(-rank)[:k]; t=set(map(int,truth));p=set(map(int,picked))
    return dict(recall=len(p&t)/len(t),precision=len(p&t)/len(p),jaccard=len(p&t)/len(p|t),exact=p==t)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--n',type=int,default=128);ap.add_argument('--k',type=int,default=16);ap.add_argument('--steps',type=int,default=200);a=ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()): raise ValueError('fresh output required')
    a.out.mkdir(parents=True,exist_ok=True); started=time.monotonic(); rows=[]
    for seed in range(a.seeds):
        torch.manual_seed(20261400+seed); rng=np.random.default_rng(20261400+seed)
        x=torch.tensor(rng.normal(size=(a.n,8)),dtype=torch.float32)
        teacher=torch.tensor(rng.normal(size=(8,)),dtype=torch.float32)
        y=x@teacher + .1*torch.tensor(rng.normal(size=a.n),dtype=torch.float32)
        init=Net(8).state_dict(); truth=np.sort(rng.choice(a.n,a.k,replace=False)); final=train(init,x,y,truth,a.steps)
        replay=train(init,x,y,truth,a.steps)
        replay_error=float(torch.max(torch.abs(state_vector(final)-state_vector(replay))))
        controls=scores(init,final,x,y,a.k)
        metrics_out={name:metrics(v,truth,a.k) for name,v in controls.items()}
        probe=torch.tensor(rng.normal(size=(256,8)),dtype=torch.float32)
        with torch.no_grad(): target=final(probe)
        alt=[]
        for _ in range(32):
            other=rng.choice(a.n,a.k,replace=False); m=train(init,x,y,other,a.steps)
            with torch.no_grad(): alt.append(float(torch.mean((m(probe)-target)**2)))
        rows.append(dict(seed=seed,truth=truth.tolist(),replay_max_param_error=replay_error,controls=metrics_out,alternate_subset_mse_quantiles={str(q):float(np.quantile(alt,q)) for q in [.1,.5,.9]},elapsed_seconds=time.monotonic()-started))
        np.savez_compressed(a.out/f'seed-{seed}.npz',x=x.numpy(),y=y.numpy(),truth=truth,init=np.array([v.numpy() for v in init.values()],dtype=object),final=np.array([v.detach().numpy() for v in final.state_dict().values()],dtype=object))
    result=dict(scope='CPU feasibility only; no native calls, Harbor package or public task claim.',seeds=rows,mean_controls={name:float(np.mean([r['controls'][name]['jaccard'] for r in rows])) for name in rows[0]['controls']},source_sha256=digest(__file__),elapsed_seconds=time.monotonic()-started)
    (a.out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__': main()
