import os,sys,json,time,argparse,importlib.util
import numpy as np
BASE='/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/larger-glyph-public-screen/public'; OUT='experiments/larger-glyph-public-control/ga_final'; ALPH='0123456789AE'
def load(case):
 p=f'{BASE}/case-{case:02d}'; s=importlib.util.spec_from_file_location('pubx',p+'/public_model.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m); return p,m
def render(m,g,bg,sc):
 n=len(g); x=np.full((n,11,60),bg,np.float32)
 for j in range(6): x[:,1:10,2+9*j:9+9*j]=bg+sc*g
 return np.clip(x,0,1)
def score(m,w,g):
 S=np.zeros(len(g)); ts=np.arange(2,56,9)
 for bg,sc in ((.07,.76),(.10,.84),(.13,.91),(.11,.82)):
  for q in range(0,len(g),256):
   z=m.forward_ocr(w,render(m,g[q:q+256],bg,sc))[:,ts,:]
   S[q:q+len(z)] += (z[:,:,0]-z[:,:,12]).mean(1) # replaced by caller class via score_all
 return S/4
def score_all(m,w,g):
 S=np.zeros((len(g),12));ts=np.arange(2,56,9)
 for bg,sc in ((.07,.76),(.10,.84),(.13,.91),(.11,.82)):
  for q in range(0,len(g),256):
   z=m.forward_ocr(w,render(m,g[q:q+256],bg,sc))[:,ts,:]; S[q:q+len(z)] += (z[:,:,:12]-z[:,:,12,None]).mean(1)
 return S/4
def valid(m,g): return m.valid(g[None],m.STD_GLYPH_MATS,m.CONFIG)[0]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case',type=int,required=True);ap.add_argument('--pop',type=int,default=180);ap.add_argument('--gen',type=int,default=70);ap.add_argument('--restarts',type=int,default=4);args=ap.parse_args()
 p,m=load(args.case);w=dict(np.load(p+'/model.npz')); ps=m.primitives(9,7); t0=time.time(); allg=[]; alls=[]
 for c in range(12):
  cg=[]; cs=[]
  for rr in range(args.restarts):
   rng=np.random.default_rng(910000+args.case*1000+c*31+rr); genes=[]; seen=set()
   while len(genes)<args.pop:
    k=int(rng.integers(4,7)); ids=rng.choice(len(ps),k,replace=False); g=np.any(ps[ids],axis=0)
    if not valid(m,g):continue
    key=np.packbits(g).tobytes()
    if key in seen:continue
    seen.add(key);genes.append(g.astype(np.float32))
   genes=np.array(genes); best=None
   for gen in range(args.gen):
    sc=score_all(m,w,genes)[:,c]; order=np.argsort(sc)[::-1]; genes=genes[order]; sc=sc[order]
    cg.extend(list(genes[:20]));cs.extend(list(sc[:20]))
    elite=genes[:max(8,args.pop//8)]; nxt=list(elite)
    while len(nxt)<args.pop:
      parent=elite[int(rng.integers(len(elite)))]; k=int(rng.integers(4,7)); ids=rng.choice(len(ps),k,replace=False); g=np.any(ps[ids],axis=0)
      # crossover with parent at pixel-union level, then grammar repair by adding/removing random primitive
      if rng.random()<.5: g=np.logical_or(g,parent)
      if valid(m,g): nxt.append(g.astype(np.float32))
    genes=np.array(nxt)
   print('case',args.case,'char',ALPH[c],'restart',rr,'best',max(cs[-20:]),flush=True)
  # unique retained candidates for this class
  uniq={};
  for g,s in zip(cg,cs):uniq[np.packbits(g).tobytes()]=(g,s)
  arr=sorted(uniq.values(),key=lambda x:x[1],reverse=True)[:300]; allg.append([x[0] for x in arr]); alls.append([x[1] for x in arr])
 # beam global, candidates are per-char local arrays
 beams=[([],0.)]
 for c in range(12):
  nb=[]
  for ids,v in beams:
   for g,s in zip(allg[c],alls[c]):
    if all(np.count_nonzero(g!=allg[j][ii])>=m.CONFIG['hamming'] for j,ii in enumerate(ids)): nb.append((ids+[next(ii for ii,x in enumerate(allg[c]) if x is g)],v+s))
  nb.sort(key=lambda x:x[1],reverse=True);beams=nb[:300]
 inds=beams[0][0];bank=np.array([allg[c][inds[c]] for c in range(12)])
 np.save(OUT+f'/case-{args.case:02d}-font.npy',bank); np.savez_compressed(OUT+f'/case-{args.case:02d}-pool.npz',**{f'g{c}':np.array(allg[c]) for c in range(12)},**{f's{c}':np.array(alls[c]) for c in range(12)},chosen=np.array(inds))
 json.dump({'case':args.case,'pop':args.pop,'gen':args.gen,'restarts':args.restarts,'seed_formula':'910000+case*1000+char*31+restart','chosen_rank_indices':inds,'runtime_sec':time.time()-t0},open(OUT+f'/case-{args.case:02d}-provenance.json','w'),indent=2)
 print('DONE',args.case,'runtime',time.time()-t0,'inds',inds)
if __name__=='__main__':main()
