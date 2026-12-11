"""Exact public stroke-support reconstruction. No task implementation imports."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
PUBLIC = Path('/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/robust-ocr-localization-v1/public')
OLD = OUT.parent/'robust-ocr-public-control'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SHIFTS = np.arange(35, dtype=np.uint64)


def pack(b):
    return (b.reshape(-1,35).astype(np.uint64) << SHIFTS).sum(-1, dtype=np.uint64)


def unpack(v):
    return ((v[:,None] >> SHIFTS)&1).astype(np.float32).reshape(-1,7,5)


def primitives():
    bits, probabilities = [], []
    def add(b,p):
        bits.append(pack(b[None])[0]); probabilities.append(p)
    for r in range(7):
        for c in range(3):
            for end in range(c+2,6):
                b=np.zeros((7,5)); b[r,c:end]=1; add(b,.25/7/3/(4-c))
    for c in range(5):
        for r in range(4):
            for end in range(r+3,8):
                b=np.zeros((7,5)); b[r:end,c]=1; add(b,.25/5/4/(5-r))
    for r in range(4):
        for c in range(2):
            b=np.zeros((7,5))
            for d in range(min(4,7-r,5-c)): b[r+d,c+d]=1
            add(b,.25/4/2)
    for r in range(4):
        for c in range(3,5):
            b=np.zeros((7,5))
            for d in range(min(4,7-r,c+1)): b[r+d,c-d]=1
            add(b,.25/4/2)
    assert len(bits)==149 and abs(sum(probabilities)-1)<1e-12
    return np.array(bits,dtype=np.uint64),np.array(probabilities,dtype=np.float64)


def enumerate_support():
    start=time.monotonic(); glyphs=[]; weights=[]
    b,p=primitives(); n=len(b)
    def append(v,w):
        density=np.bitwise_count(v)
        valid=(density>=11)&(density<=18)
        glyphs.append(v[valid]); weights.append(w[valid])
    for i in range(n-1):
        j=np.arange(i+1,n)
        # Exact mass from 3 and 4 draws containing precisely these two primitives.
        q=.5*(3*p[i]*p[j]*(p[i]+p[j])+4*p[i]*p[j]*(p[i]**2+p[j]**2)+6*p[i]**2*p[j]**2)
        append(b[i]|b[j],q)
        for j in range(i+1,n-1):
            k=np.arange(j+1,n)
            # Three distinct draws, plus all four-draw multiplicities 2,1,1.
            q=.5*(6*p[i]*p[j]*p[k]+12*p[i]*p[j]*p[k]*(p[i]+p[j]+p[k]))
            append(b[i]|b[j]|b[k],q)
            if j<n-2:
                a,c=np.triu_indices(n-j-1,1); a+=j+1; c+=j+1
                append(b[i]|b[j]|b[a]|b[c],12*p[i]*p[j]*p[a]*p[c])
    v=np.concatenate(glyphs); w=np.concatenate(weights)
    order=np.argsort(v); v=v[order]; w=w[order]
    first=np.r_[True,v[1:]!=v[:-1]]; starts=np.flatnonzero(first)
    v=v[first]; w=np.add.reduceat(w,starts)
    np.savez_compressed(OUT/'exact-support.npz',glyphs=v,prior=w)
    report={'unique_density_valid_glyphs':len(v),'prior_mass_density_valid':float(w.sum()),'runtime_seconds':time.monotonic()-start,'primitives':149}
    (OUT/'support.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SUPPORT',report,flush=True)
    return v,w


class Model:
    def __init__(self,path):
        a=np.load(path); self.w={k:torch.tensor(a[k],dtype=torch.float32) for k in a.files}
    def __call__(self,x):
        w=self.w
        h=F.relu(F.conv1d(x,w['W_conv1'],w['b_conv1']))
        h=F.relu(F.conv1d(h,w['W_conv2'].permute(0,2,1),w['b_conv2'],padding=1))
        return h.transpose(1,2)@w['W_ctc']+w['b_ctc']
    def score(self,b,rng=None):
        n=len(b)
        ink=np.zeros((n,9,9),dtype=np.float32); ink[:,1:8,2:7]=b
        if rng is None:
            x=.11+.82*ink
        else:
            x=np.clip(rng.uniform(.06,.16,(n,1,1))+rng.uniform(.72,.92,(n,1,1))*ink+rng.normal(0,.06,ink.shape),0,1).astype(np.float32)
        z=self(torch.tensor(x)); center=z[:,2]
        # Avoid subtractive cancellation in near-certain classes.
        margins=[]
        for c in range(12):
            other=torch.cat([center[:,:c],center[:,c+1:]],dim=1)
            margins.append(center[:,c]-torch.logsumexp(other,dim=1))
        blank=F.log_softmax(z[:,[0,1,3,4]],dim=-1)[:,:,12].mean(-1)
        return (torch.stack(margins,dim=1)+.1*blank[:,None]).numpy()


def select_iou(v,w):
    expected=np.empty(len(v),dtype=np.float64)
    for lower in range(0,len(v),256):
        a=v[lower:lower+256,None]
        overlap=np.bitwise_count(a&v[None]).astype(np.float64)
        union=np.bitwise_count(a|v[None])
        expected[lower:lower+256]=(overlap/union)@w
    return np.argsort(-expected),expected


@torch.no_grad()
def solve(case,support,prior):
    start=time.monotonic(); rng=np.random.default_rng(204812+case)
    path=PUBLIC/f'case-{case:02d}'; dest=OUT/f'case-{case:02d}'; dest.mkdir(exist_ok=True)
    model=Model(path/'model.npz'); std=pack(np.load(path/'standard_glyphs.npy'))
    valid=np.ones(len(support),bool)
    for g in std: valid &= np.bitwise_count(support^g)>=8
    v=support[valid]; prior=prior[valid]
    scores=np.empty((len(v),12),dtype=np.float32)
    for lower in range(0,len(v),4096):
        scores[lower:lower+4096]=model.score(unpack(v[lower:lower+4096]))
    print('SCORED',case,len(v),time.monotonic()-start,flush=True)
    chosen=[]; maxima=[]; reports=[]
    for c in range(12):
        top=np.argpartition(scores[:,c],-2048)[-2048:]
        candidate=v[top]; clean=scores[top,c].copy()
        noisy=np.zeros(2048,dtype=np.float64)
        bits=unpack(candidate)
        for _ in range(16): noisy+=model.score(bits,rng)[:,c]/16
        logp=np.log(prior[top])+noisy-noisy.max(); posterior=np.exp(logp-logp.max()); posterior/=posterior.sum()
        order,expect=select_iou(candidate,posterior)
        chosen_index=None
        for idx in order:
            if all(np.bitwise_count(candidate[idx]^a)>=8 for a in chosen):
                chosen_index=int(idx); break
        if chosen_index is None:
            raise RuntimeError('No feasible pairwise-distance reconstruction')
        chosen.append(candidate[chosen_index]); maxima.append(candidate[int(np.argmax(noisy))])
        np.savez_compressed(dest/f'posterior-{c:02d}.npz',glyphs=candidate,prior=prior[top],clean_score=clean,noisy_score=noisy,posterior=posterior,expected_iou=expect)
        reports.append({'class':c,'posterior_entropy':float(-(posterior*np.log(posterior+1e-300)).sum()),'selected_expected_iou':float(expect[chosen_index]),'selected_margin':float(noisy[chosen_index]),'maximum_margin':float(noisy.max()),'selected_prior':float(prior[top[chosen_index]])})
    bank=unpack(np.array(chosen,dtype=np.uint64)).astype(np.uint8)
    maxbank=unpack(np.array(maxima,dtype=np.uint64)).astype(np.uint8)
    np.save(dest/'answer.npy',bank); np.save(dest/'support-maximum-margin.npy',maxbank)
    np.save(dest/'old-maximum-margin.npy',np.load(OLD/f'case-{case:02d}'/'inverted_glyphs.npy')[:,0].astype(np.uint8))
    (dest/'answer.json').write_text(json.dumps({'glyphs':bank.tolist()})+'\n')
    results={'case':case,'seed':204812+case,'runtime_seconds':time.monotonic()-start,'candidate_count':len(v),'character_reports':reports,'solver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'input_sha256':{name:hashlib.sha256((path/name).read_bytes()).hexdigest() for name in ['model.npz','standard_glyphs.npy']}}
    (dest/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    print('FROZEN',case,results['runtime_seconds'],flush=True)


if __name__=='__main__':
    support,prior=enumerate_support()
    for case in range(4): solve(case,support,prior)
    names=['answer.npy','answer.json','support-maximum-margin.npy','old-maximum-margin.npy','results.json']
    manifest={f'case-{case:02d}':{name:hashlib.sha256((OUT/f'case-{case:02d}'/name).read_bytes()).hexdigest() for name in names} for case in range(4)}
    (OUT/'frozen-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
