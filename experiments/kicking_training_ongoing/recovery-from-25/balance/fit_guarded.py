"""Train the corrected physical actions subject to protection of entire successful approaches."""
import json
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from screen import HERE,review
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from expert.dataset import observation_history
torch.set_num_threads(1)
ck=torch.load(review.INCUMBENT,map_location='cpu',weights_only=True)
net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
net.load_state_dict(ck['actor'],strict=True)
data=[]
for f in sorted((HERE/'bounded-labels').glob('*.npz')):
    ep=np.load(HERE/'states'/f.name);s=json.loads((HERE/'states'/f.with_suffix('.json').name).read_text())
    obs=ep['obs'];pad=ep['initial'];lab=np.load(f);i=lab['i']; cost=lab['cost']
    adv=cost[:,0,None]-cost;best=adv.argmax(1);strength=adv.max(1)
    control=np.unique(np.r_[np.arange(0,40,3),np.linspace(0,len(obs)-1,120,dtype=int),i])
    if s['success']:chosen=np.empty(0,dtype=int)
    else:chosen=np.where(strength>.04)[0]
    idx=i[chosen]
    if len(idx):control=control[np.min(abs(control[:,None]-idx),axis=1)>9]
    frames=np.r_[idx,control]; labels=np.r_[lab['bank'][best[chosen]],np.zeros((len(control),22))]
    weights=np.r_[np.clip(strength[chosen]*8,1,6),np.full(len(control),4. if s['success'] else .75)]
    h=torch.from_numpy(np.stack([observation_history(obs,int(j),pad) for j in frames])).float()
    feat=net.decoder[:6](torch.cat([h[:,0],net.encoder(h.flatten(1))],1)).numpy()
    data.append((feat,labels,weights,np.full(len(frames),int(f.stem)),np.arange(len(frames))<len(idx)))
assert len(data)==24
x,y,w,e,positive=[np.concatenate(a) for a in zip(*data)]
mu=x.mean(0);sd=x.std(0).clip(.05);z=(x-mu)/sd
# Fit a sparse intervention across all sampling phases. Keep whole successful episodes as hard preservation examples.
reg=Ridge(alpha=150).fit(z,y,sample_weight=w);coef=reg.coef_/sd;bias=reg.intercept_-coef@mu
for name,amp in (('guarded',1.4),('guarded-strong',3.2)):
    state={k:v.clone() for k,v in ck['actor'].items()}
    state['decoder.6.weight']+=amp*torch.from_numpy(coef).float()
    state['decoder.6.bias']+=amp*torch.from_numpy(bias).float()
    torch.save({**ck,'actor':state},HERE/(name+'.pt'))
pred=reg.predict(z)
review.dump(HERE/'guarded-fit.json',dict(training_starts=len(data),eligible_physical_improvements=int(positive.sum()),
                  preservation_frames=int((~positive).sum()),rms_change_on_preservation=float(np.sqrt((pred[~positive]**2).mean())),
                  rms_change_on_physical_improvements=float(np.sqrt((pred[positive]**2).mean()))))
