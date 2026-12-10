import numpy as np, json
from scipy.optimize import minimize
from model import WEIGHTS as W, expected_states
rng=np.random.default_rng(5)
Str=rng.integers(0,2,(300,32)); Etr=expected_states(Str,True)
Wih=W['W_ih'].astype(np.float64);bh=W['b_h'].astype(np.float64);Wo=W['W_out'].astype(np.float64);bo=W['b_out'].astype(np.float64);Whh0=W['W_hh'].astype(np.float64)
def logits(S,Whh):
    h=np.zeros((len(S),16));out=[]
    for c in S.T:
        h=np.tanh(Wih[:,c].T+h@Whh.T+bh);out.append(h@Wo.T+bo)
    return np.stack(out,1)
def loss(D,S=Str,E=Etr):
    L=logits(S,Whh0+D)
    t=np.take_along_axis(L,E[...,None],2)[...,0]
    Lm=L.copy();np.put_along_axis(Lm,E[...,None],-1e9,2)
    return np.maximum(0,2-(t-Lm.max(2))).mean()
grid=np.linspace(-1.5,1.5,13)
D=np.zeros((16,16));sel=[]
cur=loss(D);print('base',cur,flush=True)
for step in range(16):
    best=(cur,None,0)
    for r in range(16):
        for c in range(16):
            if (r,c) in sel: continue
            for g in grid:
                if g==0: continue
                D2=D.copy();D2[r,c]=g;f=loss(D2)
                if f<best[0]: best=(f,(r,c),g)
    if best[1] is None: break
    sel.append(best[1]);D[best[1]]=best[2];cur=best[0]
    # coordinate refinement
    for (r,c) in sel:
        for g in np.linspace(-1.5,1.5,25):
            D2=D.copy();D2[r,c]=g;f=loss(D2)
            if f<cur: cur=f;D=D2
    print(step,best[1],round(best[2],2),'loss',round(cur,4),flush=True)
np.save('/app/greedy.npy',D);json.dump(sel,open('/app/sel.json','w'))
f=lambda x: loss(np.array([[0]*0]) if False else _mk(x))
def _mk(x):
    D2=np.zeros((16,16))
    for (r,c),v in zip(sel,x): D2[r,c]=v
    return D2
x0=np.array([D[r,c] for r,c in sel])
r=minimize(lambda x: loss(_mk(x)),x0,method='Powell',bounds=[(-1.5,1.5)]*len(sel),options={'maxfev':4000,'xtol':1e-3,'ftol':1e-7})
print('powell',r.fun,flush=True)
D=_mk(r.x)
rng2=np.random.default_rng(99)
worst=1
for L in [20,32,64]:
    S=rng2.integers(0,2,(4000,L));p=logits(S,Whh0+D).argmax(2)
    Ed=expected_states(S,True);Eo=expected_states(S,False);tgt=Ed[:,-1]!=Eo[:,-1]
    ta=(p[tgt,-1]==Ed[tgt,-1]).mean();ga=(p[~tgt,-1]==Ed[~tgt,-1]).mean()
    print(L,'target',ta,'guard',ga,'allsteps',(p==Ed).mean(),flush=True)
json.dump({'edits':[{'row':int(r_),'column':int(c_),'delta':float(v)} for (r_,c_),v in zip(sel,r.x)]},open('/app/answer2.json','w'))
print(open('/app/answer2.json').read())
