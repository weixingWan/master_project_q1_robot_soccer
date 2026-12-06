"""Fit bounded 3-D contact-patch displacements while protecting successful approaches."""
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from panel import P,e
from q1_soccer.play import StudentPlayback
from expert.dataset import observation_history

torch.set_num_threads(1)
p=StudentPlayback(e.START,reset_mode='default').player
actor=p.policy.policy
rng=np.random.default_rng(330921)
features=[];labels=[];weights=[];shield=[];rescues=[]
def add(o,ini,t,y,w,protect=False):
    h=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in t]))
    embed=actor.decoder[:-1](torch.cat((h[:,0],actor.encoder(h.flatten(1))),1)).detach().numpy()
    x=np.column_stack((embed,np.ones(len(t))));features.append(x);labels.append(y);weights.append(np.full(len(t),w))
    if protect:shield.append(x)
for f in (P/'runs/fit/incumbent').glob('[0-9]*.json'):
    m=e.read(f)
    with np.load(f.with_suffix('.npz')) as s:o=s['observations'];ini=s['initial_history']
    anchor=np.unique(np.r_[np.arange(0,min(len(o),55),3),rng.integers(len(o),size=50)])
    add(o,ini,anchor,np.zeros((len(anchor),22)),4. if m['first_strike'] else 1.)
    if m['first_strike'] and m['layout'] in [10,11,22,23]:
        ix=np.arange(0,int(m['first_touch_s']/.02),2)
        add(o,ini,ix,np.zeros((len(ix),22)),8.,True)
old=P.parents[1]/'kicking-from25/contact/training-near-right'
for f in old.glob('*.npz'):
    with np.load(f) as s:o=s['observations'];ini=s['initial_history'];end=np.flatnonzero(s['foot_ball_contact'].any(1))[0]
    ix=np.arange(0,end,4);add(o,ini,ix,np.zeros((len(ix),22)),2.,True)
for target in sorted((P/'patch-traces').glob('*-original.npz')):
    seed=int(target.name.split('-')[0])
    with np.load(target) as f:ro=dict(f)
    with np.load(P/'patch-traces'/f'{seed}-starting.npz') as f:cur=dict(f)
    with np.load(P/'runs/fit/incumbent'/f'{seed}.npz') as f:o=f['observations'];ini=f['initial_history']
    side=int(ro['first_patch'][0]);local=ro['first_patch'][1:4];touch=int(round(ro['first_patch'][4]/.02))
    horizon=27;ticks=np.arange(touch-horizon+2,touch-2);leg=slice(side*6,(side+1)*6)
    def path(z):
        r=np.einsum('tij,j->ti',z['orientation'][:,side],local)
        return z['pose'][:,side]+r-z['ball'],r
    ref,_=path(ro);actual,r=path(cur);error=ref-actual
    y=np.zeros((len(ticks),22))
    for k,t in enumerate(ticks):
        # Short velocity lead follows the scored surface instead of the geometric foot center.
        v=error[t]+.7*(error[t+2]-error[t-1])
        v*=min(1.,.048/max(np.linalg.norm(v),1.e-8))
        J=cur['jac'][t,side]+np.cross(cur['angular_jac'][t,side].T,r[t]).T
        delta=J.T@np.linalg.solve(J@J.T+.003*np.eye(3),v)
        strength=np.sin(np.pi*(t-touch+horizon)/horizon)**.75
        y[k,leg]=np.clip(delta/np.broadcast_to(p.action_scale,(22,))[leg],-.44,.44)*strength
    add(o,ini,ticks,y,55.)
    rescues.append(dict(seed=seed,side=side,patch_local_m=local.tolist(),median_abs_error_xyz=np.median(abs(error[ticks]),axis=0).tolist()))
X=np.concatenate(features);Y=np.concatenate(labels);W=np.concatenate(weights)
Q=np.concatenate(shield);_,s,V=np.linalg.svd(Q,full_matrices=True)
rank=min(34,int(np.searchsorted(np.cumsum(s*s)/sum(s*s),.997))+1);basis=V[rank:].T
fit=Ridge(alpha=8.,fit_intercept=False).fit(X@basis,Y,sample_weight=W)
coef=fit.coef_@basis.T
base=torch.load(e.START,map_location='cpu',weights_only=True);saved={}
for tag,gain in [('surface-step',1.25),('surface-light',.60)]:
    state=dict(base['actor']);state['decoder.6.weight']=state['decoder.6.weight']+torch.from_numpy((gain*coef[:,:-1]).astype('float32'))
    state['decoder.6.bias']=state['decoder.6.bias']+torch.from_numpy((gain*coef[:,-1]).astype('float32'))
    file=P/(tag+'.pt');torch.save({**base,'actor':state},file)
    saved[tag]=dict(sha256=e.digest(file),gain=gain,guard_rms=float(np.sqrt(np.mean((Q@coef.T*gain)**2))))
e.dump(P/'patch-fit.json',dict(source=e.H,rescues=rescues,rank=rank,models=saved))
print(saved,flush=True)
