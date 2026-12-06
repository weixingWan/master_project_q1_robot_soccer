"""Distill a delayed-camera ball estimate into a stock student's two direct ball inputs."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from evaluate import START,H,read,dump,digest

def rotate(x,cs):
    c,s=cs[...,0],cs[...,1]
    return np.stack([c*x[...,0]-s*x[...,1],s*x[...,0]+c*x[...,1]],axis=-1)

def inverse(x,cs):
    return rotate(x,cs*np.array([1.,-1.]))

def estimate(h):
    lag=np.arange(0,20,2)
    capture=h[:,lag+6]
    delivered=h[:,lag]
    visible=delivered[:,:,8]>.5
    w=rotate(delivered[:,:,6:8]-capture[:,:,9:11],capture[:,:,11:13])
    # Coordinate-wise median in the common goal-fixed frame rejects isolated camera outliers.
    result=h[:,0,6:8].copy()
    valid=np.flatnonzero((h[:,0,8]>.5)&(visible.sum(axis=1)>=3))
    for i in valid:
        point=np.median(w[i,visible[i]],axis=0)
        result[i]=h[i,0,9:11]+inverse(point,h[i,0,11:13])
    return result, np.isin(np.arange(len(h)),valid)

def fit():
    assert digest(START)==H
    torch.set_num_threads(1)
    logs=D.parents[1]
    rows=read(logs/'kicking-assessment-collection/goals.json')['online']
    groups={}
    for row in rows:
        m=read(logs.parent/row['metadata'])
        if m['split']=='train':
            groups.setdefault(m['base_case_index']%24,[]).append(row)
    selected=[r for group in groups.values() for r in sorted(group,key=lambda x:hashlib.sha256(f"delayed-{x['seed']}".encode()).digest())[:24]]
    actor=torch.load(START,map_location='cpu',weights_only=True)
    policy=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
    policy.load_state_dict(actor['actor'])
    store=[]
    for r in selected:
        with np.load(logs.parent/r['trajectory']) as e:
            hits=np.flatnonzero(e['foot_ball_contact'].reshape(-1))
            if not len(hits):continue
            o=e['observations'];q=e['qpos'];k=int(hits[0]//10);seed=r['seed']
            ix=np.unique(np.clip(np.r_[np.linspace(0,k,22,dtype=int),np.arange(k-30,k+32,3),np.linspace(k,len(o)-1,12,dtype=int)],0,len(o)-1))
            h=np.stack([observation_history(o,int(i),e['initial_history']) for i in ix])
            # Current measured goal vector supplies the camera's exact body reference point.
            truth=h[:,0,9:11]+inverse(q[ix,-7:-5]-[7.,0.],h[:,0,11:13])
            cam=h[:,0,6:8];target,visible=estimate(h)
            active=visible&(ix<k)
            y=np.zeros_like(cam);y[active]=np.clip((target-cam)[active],-1.2,1.2)
            x=np.c_[h[:,0],policy.encoder(torch.from_numpy(h).flatten(1)).numpy()]
            store.append((x,y,active,cam,truth,target,np.full(len(ix),seed)))
    X,Y,A,C,T,S,I=[np.concatenate(p) for p in zip(*store)]
    held=sorted(set(I),key=lambda i:hashlib.sha256(f'camera-split-{i}'.encode()).digest())[::6]
    train=~np.isin(I,held);test=~train;on=A&test;off=~A&test
    mu=X[train].mean(0);sd=X[train].std(0).clip(.12);z=(X-mu)/sd
    def dist(v):
        return float(np.linalg.norm(v,axis=-1).mean())
    best=None
    for reg in (30.,150.,650.,2400.):
        model=Ridge(alpha=reg).fit(z[train],Y[train],sample_weight=np.where(A[train],1.,2.))
        pred=model.predict(z)
        err=dist((pred+C-T)[on]);drift=dist(pred[off])
        if best is None or err+.6*drift<best[0]:best=(err+.6*drift,reg,model,err,drift)
    _,reg,model,err,drift=best
    W=actor['actor']['decoder.0.weight'];B=actor['actor']['decoder.0.bias']
    linear=torch.from_numpy((model.coef_/sd).astype('f'));bias=torch.from_numpy((model.intercept_-model.coef_@(mu/sd)).astype('f'))
    candidates={}
    for name,gain in (('mild',.35),('strong',.8)):
        state={**actor['actor'],'decoder.0.weight':W+gain*(W[:,6:8]@linear),'decoder.0.bias':B+gain*(W[:,6:8]@bias)}
        path=D/(name+'.pt');torch.save(dict(actor,actor=state),path);candidates[name]=digest(path)
    dump(D/'fit.json',dict(parent=H,training_episodes=len(set(I))-len(held),held_episodes=len(held),frames=len(I),held_active_frames=int(on.sum()),held_raw_error_m=dist((C-T)[on]),held_registered_error_m=dist((S-T)[on]),held_distilled_error_m=err,off_phase_shift_m=drift,regularization=reg,candidates=candidates))
if __name__=='__main__':fit()
