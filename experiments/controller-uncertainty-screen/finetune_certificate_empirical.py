import sys,torch,numpy as np,time
root='experiments/small-controller-reference/source/Two-Stage_Neural_Controller_Training-d64e9879bd013c2c31a94bf8dda9269a714f4f8e';sys.path.insert(0,root+'/src');import loss
p=root+'/models/van/finetune/seed_0.pth'; q=torch.load(p,weights_only=True,map_location='cpu'); ctrl=loss.Controller([2,10,10,1],torch.zeros(2),torch.zeros(1),scale=1.0);V=loss.Lyapunov([2,40,40,1]);ctrl.load_state_dict({k[len('controller.'):]:v for k,v in q['state_dict'].items() if k.startswith('controller.')});V.load_state_dict({k[len('lyapunov.'):]:v for k,v in q['state_dict'].items() if k.startswith('lyapunov.')});ctrl.eval();V.train();opt=torch.optim.Adam(V.parameters(),lr=2e-5);rng=np.random.default_rng(101);start=time.time()
for it in range(1200):
 x=torch.tensor(rng.uniform([-4.8,-10.8],[4.8,10.8],(4096,2)).astype('float32'),requires_grad=True);mu=torch.tensor(rng.uniform(.8,1.2,len(x)).astype('float32'))
 v=V(x);g=torch.autograd.grad(v.sum(),x,create_graph=True)[0];u=ctrl(x)[:,0];f2=-x[:,0]+mu*(1-x[:,0]**2)*x[:,1]+u;vd=g[:,0]*x[:,1]+g[:,1]*f2;band=(v[:,0]>.0106)&(v[:,0]<.989);loss_v=torch.relu(vd[band]+1e-3).pow(2).mean() if band.any() else vd.sum()*0
 # retain shape/scale: fit old V away from violating points and boundary values on box edges
 with torch.no_grad(): old=V(x).detach()
 anchor=((v-old)**2).mean()*0.2; origin=(V(torch.zeros(1,2))[:,0]-.005).pow(2).mean()*10
 loss=loss_v*100+anchor+origin;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(V.parameters(),1.);opt.step()
 if it%100==0: print(it,float(loss),float(loss_v),int(band.sum()),time.time()-start)
# evaluate violations
V.eval();r=np.random.default_rng(202);x=torch.tensor(r.uniform([-4.8,-10.8],[4.8,10.8],(100000,2)).astype('float32'),requires_grad=True);v=V(x);g=torch.autograd.grad(v.sum(),x)[0];u=ctrl(x)[:,0]
for mu0 in [.8,.9,1.,1.1,1.2]:
 f2=-x[:,0]+mu0*(1-x[:,0]**2)*x[:,1]+u;vd=g[:,0]*x[:,1]+g[:,1]*f2;mask=(v[:,0]>.0106)&(v[:,0]<.989);a=vd[mask].detach().numpy();print('mu',mu0,'n',len(a),'viol',float((a>1e-6).mean()),'max',float(a.max()),'v0',float(V(torch.zeros(1,2))))
sd={}; sd.update({'controller.'+k:v for k,v in ctrl.state_dict().items()}); sd.update({'lyapunov.'+k:v for k,v in V.state_dict().items()}); torch.save({'state_dict':sd},'/tmp/uncertain-cert.pth')
