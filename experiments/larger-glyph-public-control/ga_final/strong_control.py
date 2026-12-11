"""Fixed public-only grammar, weight-gradient proposals, nuisance posterior control."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1); torch.set_num_interop_threads(1)
ROOT=Path('/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/larger-glyph-public-screen/public')
OUT=Path(__file__).resolve().parent/'answers'
POP=192; ROUNDS=220; RESTARTS=4; ELITE=32; ALPH='0123456789AE'

def load(case):
 p=ROOT/f'case-{case:02d}';sp=importlib.util.spec_from_file_location('public_contract',p/'public_model.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 return p,m,{k:torch.tensor(v) for k,v in np.load(p/'model.npz').items()}

def forward(w,x):
 h=F.conv2d(x[:,None],w['W_conv1'][:,None],w['b_conv1']).squeeze(2).relu()
 h=F.conv1d(h,w['W_conv2'].permute(0,2,1),w['b_conv2'],padding=1).relu()
 return h.transpose(1,2)@w['W_ctc']+w['b_ctc']

def eval_tensor(w,g,noise=None,bg=.11,scale=.82):
 x=F.pad(g,(4,4,1,1))*scale+bg
 if noise is not None: x=x+noise
 z=forward(w,x.clamp(0,1)); center=z[:,4,:]
 # Log odds of each character, plus the known blank frame structure.
 mask=torch.eye(13,dtype=torch.bool)[:12]
 others=torch.logsumexp(center[:,None,:].masked_fill(mask[None],-1e9),-1)
 odds=center[:,:12]-others
 lp=z.log_softmax(-1); blank=lp[:,:,12].sum(1)-lp[:,4,12]
 return odds+.25*blank[:,None]/8

def evaluate(w,g,labels,robust=False):
 g=torch.tensor(np.asarray(g,dtype=np.float32)); labels=torch.tensor(labels,dtype=torch.long)
 total=torch.zeros(len(g)); settings=[(.11,.82,0.)] if not robust else [(.07,.76,.055),(.10,.84,.055),(.13,.91,.055),(.11,.82,.11),(.08,.89,.11),(.15,.75,.11)]
 with torch.no_grad():
  for bg,scale,sd in settings:
   # Fixed common random numbers: identical nuisance field for every template.
   gen=torch.Generator().manual_seed(27182+round(bg*1000)+round(sd*1000))
   noise=torch.randn((1,11,15),generator=gen)*sd if sd else None
   for q in range(0,len(g),512):
    vals=eval_tensor(w,g[q:q+512],noise,bg,scale)
    total[q:q+len(vals)]+=vals[torch.arange(len(vals)),labels[q:q+len(vals)]]
 return total.numpy()/len(settings)

def glyphs(ps,genes):
 # Sentinel is an appended all-zero primitive.
 return ps[genes].any(axis=-3)

def validity(g,std):
 flat=g.reshape(-1,63);count=flat.sum(1);dist=np.count_nonzero(flat[:,None]!=std.reshape(1,12,63),axis=-1).min(1)
 return (count>=18)&(count<=30)&(dist>=12)

def random_genes(rng,n,P):
 out=rng.integers(P,size=(n,6)); k=rng.integers(4,7,size=n);out[np.arange(6)[None]>=k[:,None]]=P;return out

def direct_proposals(w,ps,std,seed):
 rng=np.random.default_rng(seed);labels=np.repeat(np.arange(12),8); init=rng.uniform(.15,.65,(96,9,7)).astype(np.float32)
 g=torch.tensor(init,requires_grad=True); opt=torch.optim.Adam([g],lr=.06); lab=torch.tensor(labels)
 for it in range(120):
  opt.zero_grad(); val=eval_tensor(w,g);obj=val[torch.arange(len(g)),lab]-.10*g.sum((1,2))-.15*(g*(1-g)).sum((1,2));(-obj.mean()).backward();opt.step()
  with torch.no_grad():g.clamp_(0,1)
 targets=g.detach().numpy();proposals=[[] for _ in range(12)]; primitive=ps[:-1].reshape(-1,63)
 for c,target in zip(labels,targets):
  target=target.reshape(63); union=np.zeros(63,bool); ids=[]
  for k in range(6):
   options=primitive|union;errs=((options-target)**2).sum(1);i=int(errs.argmin());ids.append(i);union|=primitive[i]
   if k>=3 and validity(union.reshape(1,9,7),std)[0]:proposals[c].append(np.array(ids+[len(ps)-1]*(5-k)))
 return proposals,targets

def archive_add(archive,g,s,genes):
 for a,b,ge in zip(g,s,genes):
  key=np.packbits(a).tobytes()
  if key not in archive or b>archive[key][1]: archive[key]=(a.copy(),float(b),ge.copy())
 if len(archive)>1400:
  keys=sorted(archive,key=lambda k:archive[k][1],reverse=True)[:900];return {k:archive[k] for k in keys}
 return archive

def run(case):
 started=time.monotonic();p,m,w=load(case); ps=np.concatenate([m.primitives(9,7),np.zeros((1,9,7),bool)]);P=len(ps)-1;std=np.load(p/'standard_glyphs.npy').astype(bool)
 rng=np.random.default_rng(220026+case*1009);proposals,raw=direct_proposals(w,ps,std,440000+case)
 OUT.mkdir(exist_ok=True);np.savez_compressed(OUT/f'case-{case:02d}-gradient.npz',continuous=raw,**{f'genes{c}':np.array(proposals[c]) for c in range(12)})
 archives=[[{} for _ in range(12)] for _ in range(RESTARTS)];history=[];evaluated=0
 for restart in range(RESTARTS):
  banks=[]
  for c in range(12):
   genes=list(proposals[c])
   while len(genes)<POP:
    new=random_genes(rng,POP,P);ok=validity(glyphs(ps,new),std);genes.extend(new[ok])
   banks.append(np.array(genes[:POP]))
  banks=np.array(banks)
  for iteration in range(ROUNDS):
   gs=glyphs(ps,banks).reshape(-1,9,7); labels=np.repeat(np.arange(12),POP);scores=evaluate(w,gs,labels).reshape(12,POP);evaluated+=len(gs)
   elites=[]
   for c in range(12):
    order=np.argsort(scores[c])[::-1];archives[restart][c]=archive_add(archives[restart][c],gs.reshape(12,POP,9,7)[c,order[:48]],scores[c,order[:48]],banks[c,order[:48]])
    elites.append(banks[c,order[:ELITE]])
   elites=np.array(elites);nextbanks=[]
   for c in range(12):
    nxt=list(elites[c]); attempts=0
    while len(nxt)<POP:
     n=POP*2;children=elites[c,rng.integers(ELITE,size=n)].copy(); mode=rng.random(n)
     for row in range(n):
      if mode[row]<.10:children[row]=random_genes(rng,1,P)[0]
      elif mode[row]<.25:
       partner=elites[c,int(rng.integers(ELITE))];mask=rng.random(6)<.5;children[row,mask]=partner[mask]
      else:
       count=1 if mode[row]<.78 else 2; positions=rng.choice(6,count,replace=False);children[row,positions]=rng.integers(P,size=count)
       if rng.random()<.2:children[row,int(rng.integers(4,6))]=P
      # Compact duplicates, then pad/add to guarantee exactly 4–6 primitive draws.
      ids=list(dict.fromkeys(int(v) for v in children[row] if v<P))
      while len(ids)<4: ids.append(int(rng.integers(P)))
      children[row]=ids[:6]+[P]*max(0,6-len(ids))
     good=validity(glyphs(ps,children),std);nxt.extend(children[good]);attempts+=1
    nextbanks.append(np.array(nxt[:POP]))
   banks=np.array(nextbanks)
   if iteration%55==0:
    rec={'restart':restart,'round':iteration,'max_scores':scores.max(1).tolist(),'elapsed':time.monotonic()-started};history.append(rec);print(json.dumps(rec),flush=True)
  print('restart complete',case,restart,'elapsed',time.monotonic()-started,flush=True)
 # Rerank each restart's archive by nuisance-averaged response; normalize restart mass.
 glyph_options=[];utility_options=[];posterior=[];archive_files={}
 for c in range(12):
  candidates=[];mass=[];allrob=[]
  for r in range(RESTARTS):
   vals=sorted(archives[r][c].values(),key=lambda x:x[1],reverse=True)[:600];g=np.array([x[0] for x in vals]);s=evaluate(w,g,np.full(len(g),c),True); order=np.argsort(s)[::-1][:160];g=g[order];s=s[order]
   weights=np.exp(np.clip((s-s.max())/2.,-30,0));weights/=weights.sum();candidates.extend(g);mass.extend(weights/RESTARTS);allrob.extend(s)
   archive_files[f'g{c}r{r}']=g;archive_files[f's{c}r{r}']=s
  candidates=np.array(candidates);mass=np.array(mass);prob=np.einsum('n,nhw->hw',mass,candidates);posterior.append(prob)
  inter=(candidates*prob).sum((1,2));utility=inter/(candidates.sum((1,2))+prob.sum()-inter+1e-8)
  # Expected IoU under the posterior, with deterministic confidence tie-breaking.
  utility+=1e-6*np.array(allrob);order=np.argsort(utility)[::-1];seen=set();kept=[]
  for i in order:
   key=np.packbits(candidates[i]).tobytes()
   if key not in seen:seen.add(key);kept.append(i)
   if len(kept)==120:break
  glyph_options.append(candidates[kept]);utility_options.append(utility[kept])
 beams=[([],0.)]
 for c in range(12):
  expanded=[]
  for ids,score in beams:
   for i,g in enumerate(glyph_options[c]):
    if all(np.count_nonzero(g!=glyph_options[j][ix])>=12 for j,ix in enumerate(ids)):expanded.append((ids+[i],score+float(utility_options[c][i])))
  expanded.sort(key=lambda x:x[1],reverse=True);beams=expanded[:128]
  if not beams:raise RuntimeError('no pairwise-valid final font')
 chosen=beams[0][0];font=np.array([glyph_options[c][chosen[c]] for c in range(12)],dtype=np.uint8)
 np.save(OUT/f'case-{case:02d}-font.npy',font);np.savez_compressed(OUT/f'case-{case:02d}-archive.npz',**archive_files,posterior=np.array(posterior),**{f'final_candidates{c}':glyph_options[c] for c in range(12)},**{f'utility{c}':utility_options[c] for c in range(12)})
 provenance={'case':case,'runtime_sec':time.monotonic()-started,'population':POP,'rounds':ROUNDS,'restarts':RESTARTS,'candidate_evaluations':evaluated,'chosen_ranks':chosen,'seed':220026+case*1009,'history':history,'public_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.is_file()},'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 (OUT/f'case-{case:02d}-provenance.json').write_text(json.dumps(provenance,indent=2));print('DONE',case,provenance['runtime_sec'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--case',type=int,required=True);a=ap.parse_args();run(a.case)
