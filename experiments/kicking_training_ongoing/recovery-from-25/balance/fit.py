"""Fit bounded changes to the incumbent readout against native counterfactual action labels."""
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from expert.runtime import ROOT as EXPERT
from expert.dataset import observation_history
from q1_soccer.models import VisionPolicy
from sklearn.linear_model import Ridge
from screen import HERE,review
torch.set_num_threads(1)
ck=torch.load(review.INCUMBENT,map_location='cpu',weights_only=True)
net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
net.load_state_dict(ck['actor'],strict=True)
parts=[]; reduces=[]; replay=[]; picks=[]
for f in sorted((HERE/'labels').glob('*.npz')):
    lab=np.load(f);ep=np.load(HERE/'states'/f.name); obs=ep['obs'];pad=ep['initial']
    tt=lab['i'];cost=lab['cost'];bank=lab['bank']
    improvement=cost[:,0,None]-cost
    mass=np.maximum(improvement-.018,0)**2
    y=(mass@bank)/(mass.sum(axis=1,keepdims=True)+.002)
    margin=improvement.max(1);reduces.extend(margin);replay.extend(lab['err']);picks.extend(cost.argmin(1))
    # Cover each full process. Unchanged safe states anchor features away from labeled windows.
    anchors=np.unique(np.r_[np.arange(0,min(70,len(obs)),4),np.linspace(0,len(obs)-1,80,dtype=int)])
    anchors=anchors[np.min(np.abs(anchors[:,None]-tt),axis=1)>7]
    ids=np.r_[tt,anchors]
    h=torch.from_numpy(np.stack([observation_history(obs,int(i),pad) for i in ids])).float()
    x=net.decoder[:6](torch.cat([h[:,0],net.encoder(h.flatten(1))],1)).numpy()
    w=np.r_[np.clip(margin*12, .4,4.),np.full(len(anchors),.55)]
    parts.append((x,np.r_[y,np.zeros((len(anchors),22))],w,np.full(len(ids),int(f.stem)),np.arange(len(ids))<len(tt)))
assert len(parts)==24
x,y,weight,ep,local=[np.concatenate(z) for z in zip(*parts)]
mu=x.mean(0); scale=x.std(0).clip(.08);z=(x-mu)/scale
hold=np.isin(ep,np.unique(ep)[::5]);v=[]
for ridge in (15.,60.,200.,550.):
    mod=Ridge(alpha=ridge).fit(z[~hold],y[~hold],sample_weight=weight[~hold])
    pred=mod.predict(z[hold]);err=(pred-y[hold])**2
    v.append((float(np.average(err.mean(1),weights=weight[hold])),ridge,
              float(np.sqrt(err[local[hold]].mean())),float(np.sqrt(err[~local[hold]].mean()))))
ridge=min(v)[1];mod=Ridge(alpha=ridge).fit(z,y,sample_weight=weight)
coef=mod.coef_/scale;offset=mod.intercept_-coef@mu
for name,ratio in (('mpc-small',.65),('mpc-full',1.4),('mpc-strong',2.4)):
    net.load_state_dict(ck['actor'],strict=True)
    net.decoder[6].weight+=ratio*torch.tensor(coef,dtype=torch.float32)
    net.decoder[6].bias+=ratio*torch.tensor(offset,dtype=torch.float32)
    torch.save({**ck,'actor':net.state_dict()},HERE/(name+'.pt'))
report=dict(starts=len(parts),native_windows=len(replay),max_replay_error=max(replay),median_regret=float(np.median(reduces)),
            greatly_improved=int((np.array(reduces)>.04).sum()),neutral_optima=picks.count(0),samples=len(x),
            anchors=int((~local).sum()),rms_label=float(np.sqrt(np.mean(y[local]**2))),holdout=v,chosen_ridge=ridge,
            sha256={name:review.digest(HERE/(name+'.pt')) for name in ('mpc-small','mpc-full','mpc-strong')})
review.dump(HERE/'fit.json',report);print(report)
