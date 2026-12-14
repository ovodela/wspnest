import sys,torch,numpy as np
root='experiments/small-controller-reference/source/Two-Stage_Neural_Controller_Training-d64e9879bd013c2c31a94bf8dda9269a714f4f8e'
sys.path.insert(0,root+'/src'); import loss
p=root+'/models/van/finetune/seed_0.pth'; q=torch.load(p,weights_only=True,map_location='cpu'); ctrl=loss.Controller([2,10,10,1],torch.zeros(2),torch.zeros(1),scale=1.0); V=loss.Lyapunov([2,40,40,1]); ctrl.load_state_dict({k[len('controller.'):]:v for k,v in q['state_dict'].items() if k.startswith('controller.')},strict=True); V.load_state_dict({k[len('lyapunov.'):]:v for k,v in q['state_dict'].items() if k.startswith('lyapunov.')},strict=True);ctrl.eval();V.eval()
r=np.random.default_rng(9191);x0=torch.tensor(r.uniform([-4.8,-10.8],[4.8,10.8],(200000,2)).astype('float32'))
for mu in [0.25,0.5,1.,1.5,2.,3.,4.,5.]:
 x=x0.clone().requires_grad_(True);v=V(x);g=torch.autograd.grad(v.sum(),x)[0];u=ctrl(x)[:,0];f2=-x[:,0]+mu*(1-x[:,0]**2)*x[:,1]+u;vd=g[:,0]*x[:,1]+g[:,1]*f2;mask=(v[:,0]>.0106)&(v[:,0]<.989); vals=vd[mask].detach().numpy(); print(mu,'band',mask.sum().item(),'viol',float((vals>1e-6).mean()),'max',float(vals.max()),'p99',float(np.quantile(vals,.99)),'u_max',float(u.abs().max()))
