import os,sys,json,hashlib,time,argparse
import numpy as np
sys.path.insert(0, '/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/larger-glyph-public-screen/public/case-00')
import public_model as pm
ALPH=pm.ALPHABET
BASE='/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/larger-glyph-public-screen/public'
OUT='experiments/larger-glyph-public-control/final'

def loadmod(case):
 p=f'{BASE}/case-{case:02d}';
 import importlib.util
 s=importlib.util.spec_from_file_location('pub',p+'/public_model.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 return p,m

def candidates(m, n, seed):
 rng=np.random.default_rng(seed); ps=m.primitives(9,7); std=m.STD_GLYPH_MATS
 out=[]; seen=set(); tries=0
 while len(out)<n and tries<n*30:
  tries+=1; k=int(rng.integers(m.CONFIG['strokes'][0],m.CONFIG['strokes'][1]+1)); g=np.any(ps[rng.integers(len(ps),size=k)],axis=0)
  if not m.valid(g[None],std,m.CONFIG)[0]: continue
  b=np.packbits(g.reshape(-1)).tobytes()
  if b in seen: continue
  seen.add(b); out.append(g.astype(np.float32))
 return np.array(out),tries

def render_batch(m, glyphs, bg, scale):
 # glyphs N,9,7 repeated on all six positions, deterministic image
 N=len(glyphs); imgs=np.full((N,11,60),bg,np.float32)
 for j in range(6): imgs[:,1:10,2+j*9:2+j*9+7] = bg + scale*glyphs
 return np.clip(imgs,0,1)

def score_pool(m,w,glyphs,batch=256):
 # score each candidate for every class via repeated six-character image; avg nuisance settings
 N=len(glyphs); S=np.zeros((N,12),np.float64)
 settings=[(.07,.76),(.10,.84),(.13,.91),(.11,.82)]
 ts=np.array([2+9*j for j in range(6)])
 for bg,sc in settings:
  for q in range(0,N,batch):
   im=render_batch(m,glyphs[q:q+batch],bg,sc)
   lg=m.forward_ocr(w,im)
   # class-vs-blank margin at alignment frames, all positions
   z=lg[:,ts,:]
   mar=z[:,:, :12]-z[:,:,12,None]
   # mean top local frame neighborhood gives robustness
   S[q:q+len(im)] += mar.mean(1)
 return S/len(settings)

def choose(scores,glyphs,m,topk=120):
 # global beam/greedy enforce pairwise hamming and density; choose per class maximizing scores
 cand=[]
 for c in range(12):
  ix=np.argsort(scores[:,c])[::-1][:topk]; cand.append(ix)
 # beam over characters with diversity constraint
 beams=[([],0.0)]
 for c in range(12):
  nb=[]
  for inds,val in beams:
   for i in cand[c]:
    if all(np.count_nonzero(glyphs[i]!=glyphs[j])>=m.CONFIG['hamming'] for j in inds):
     nb.append((inds+[int(i)], val+float(scores[i,c])))
  nb.sort(key=lambda x:x[1],reverse=True); beams=nb[:300]
  if not beams: break
 inds=beams[0][0]
 return glyphs[np.array(inds)], inds, beams[0][1] if beams else -1

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case',type=int,required=True);ap.add_argument('--n',type=int,default=30000);args=ap.parse_args()
 p,m=loadmod(args.case); w={k:v for k,v in np.load(p+'/model.npz').items()}
 t0=time.time(); glyphs,tr=candidates(m,args.n,7000+args.case); print('generated',len(glyphs),'tries',tr,flush=True)
 scores=score_pool(m,w,glyphs); print('scored',time.time()-t0,flush=True)
 bank,inds,total=choose(scores,glyphs,m); print('chosen',inds,'total',total,flush=True)
 np.save(OUT+f'/case-{args.case:02d}-font.npy',bank)
 np.savez_compressed(OUT+f'/case-{args.case:02d}-candidates.npz',glyphs=glyphs,scores=scores,chosen=np.array(inds))
 with open(OUT+f'/case-{args.case:02d}-provenance.json','w') as f: json.dump({'case':args.case,'n':len(glyphs),'seed':7000+args.case,'tries':tr,'settings':[ [.07,.76],[.10,.84],[.13,.91],[.11,.82] ],'chosen_indices':inds,'score_total':total,'runtime_sec':time.time()-t0},f,indent=2)
 # ascii
 for c,g in zip(ALPH,bank): print(c); print('\n'.join(''.join('#' if x else '.' for x in row) for row in g))
if __name__=='__main__': main()
