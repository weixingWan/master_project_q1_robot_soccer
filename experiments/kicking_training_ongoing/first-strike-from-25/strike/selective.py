"""Fit a smaller, state-dependent share of the native-verified strike correction."""
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from panel import *
torch.set_num_threads(1);net=StudentPlayback(BASE,reset_mode='default').player.policy.policy
base=torch.load(BASE,weights_only=True,map_location='cpu');soft=torch.load(H/'soft-inside.pt',weights_only=True,map_location='cpu')
K=soft['actor']['decoder.6.weight']-base['actor']['decoder.6.weight'];b=soft['actor']['decoder.6.bias']-base['actor']['decoder.6.bias']
X=[];Y=[];seeds=[];labels=[];strengths=[];log=[]
for pn in ('mini','other'):
 for file in sorted((H/'runs'/pn/'parent').glob('*.npz')):
    r=read(file.with_suffix('.json'));s=read(H/'runs/train/soft-inside'/file.with_suffix('.json').name)
    sign=int(s['verified_success'])-int(r['verified_success']);share={-1:0.,0:.5,1:1.}[sign]
    p=r['first_touch_s'];before=int((p or 0)/.02)
    with np.load(file) as d:
        o=d['observations'];ini=d['initial_history'];tt=np.unique(np.r_[np.arange(0,min(len(o),80),3),np.linspace(0,len(o)-1,min(90,len(o)),dtype=int),np.clip(before+np.arange(-25,20),0,len(o)-1)])
        for t in np.array_split(tt,max(1,int(np.ceil(len(tt)/64)))):
            h=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in t])).float()
            hh=net.decoder[:6](torch.cat([h[:,0],net.encoder(h.flatten(1))],1))
            delta=torch.nn.functional.linear(hh,K,b).numpy()
            X.append(hh.numpy());Y.append(delta);seeds.extend([r['seed']]*len(t));labels.extend([sign]*len(t));strengths.extend([share]*len(t))
    log.append(dict(seed=r['seed'],layout=r['layout'],goal_change=sign))
x=np.vstack(X);y=np.vstack(Y);s=np.array(seeds);label=np.array(labels);mix=np.array(strengths)
# Keep a half-strength prior, modifying it only when actual paired native returns
# disagree. Capped per-episode weight prevents long approaches dominating the fit.
target=(mix-.5)[:,None]*y
weights=np.where(label==0,.25,1.0)
for seed in np.unique(s):weights[s==seed]*=150/(s==seed).sum()
def fit(tr,alpha):
    mu=x[tr].mean(0);sd=x[tr].std(0).clip(.05)
    r=Ridge(alpha=alpha).fit((x[tr]-mu)/sd,target[tr],sample_weight=weights[tr])
    A=r.coef_/sd;c=r.intercept_-A@mu;return A,c
adj=np.empty_like(y);all_groups=sorted(set(s));scores={}
for a in (40.,150.,600.):
    for k in range(4):
        test=np.isin(s,all_groups[k::4]);A,c=fit(~test,a);adj[test]=x[test]@A.T+c
    # Weight the actual residual active at strike; scoring merely reports descriptive
    # fold generalization, and new native episodes remain necessary.
    scores[a]=float(np.average(np.mean((adj-target)**2,axis=1),weights=weights)**.5)
alpha=min(scores,key=scores.get);A,c=fit(np.ones(len(x),bool),alpha)
for n,coef in [('selective',1.),('selective-soft',.55)]:
    ck=torch.load(BASE,weights_only=True,map_location='cpu');st=ck['actor']
    st['decoder.6.weight']+=.5*K+torch.from_numpy(A*coef);st['decoder.6.bias']+=.5*b+torch.from_numpy(c*coef)
    torch.save(ck,H/(n+'.pt'))
dump(H/'selective-fit.json',dict(parent=SHA,source_actor=digest(H/'soft-inside.pt'),training_seeds=log,split_rms_before=float(np.average(np.mean(target**2,axis=1),weights=weights)**.5),split_rms_after=scores,alpha=alpha,claim='training-only return-conditioned distillation; four folds group complete seeds'))
print(scores)
