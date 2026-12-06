"""Fit the protected student's settling channel using verified paired MuJoCo continuations."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch.nn import functional as F
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import BASE,SHA,digest,dump,read
torch.set_num_threads(1)
torch.manual_seed(6578)
rng=np.random.default_rng(8954)
archive=D.parents[1]/'kicking-full-goal-20261206'
lanes=read(archive/'native_rl/routed.json')['lanes']
assert digest(BASE)==SHA
saved=torch.load(BASE,weights_only=True,map_location='cpu')
net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
net.load_state_dict(saved['actor'])
features=[]; labels=[]; groups=[]
def add(obs,pad,ys,times,seed):
    for batch in np.array_split(times,max(1,int(np.ceil(len(times)/72)))):
        h=torch.from_numpy(np.stack([observation_history(obs,int(i),pad) for i in batch]))
        features.append(torch.cat((h[:,0],net.encoder(h.flatten(1))),dim=1))
        labels.append(torch.tensor(ys[batch],dtype=torch.float32))
        groups.extend([seed]*len(batch))
rescued=[]; successful_arms={}
for f in sorted((D/'train').glob('*/done.json')):
    m=read(f); seed=m['seed']
    opts=[k for k,v in m['records'].items() if k!='parent' and v['goal']]
    if opts:
        # Choose one consistently for the seed so incompatible actions are never averaged.
        preferred=['retry','recover','approach','brace','release']
        arm=next(k for k in preferred if k in opts)
        rescued.append(seed);successful_arms[seed]=arm
    arm=successful_arms.get(seed,'parent')
    with np.load(f.parent/(arm+'.npz')) as e:
        o=e['obs'];y=e['strength'];pad=e['initial']
        t=np.unique(np.r_[np.arange(min(len(o),80)),rng.integers(len(o),size=32)])
        add(o,pad,y,t,seed)
assert len(rescued)>=4
anchors={}
for r in read(archive/'training-goals.json')['trajectories']:
    anchors.setdefault(r['seed'],r)
for s,r in anchors.items():
    with np.load(archive/r['trajectory']) as e:
        o=e['observations'];pad=e['initial_history'];t=np.unique(rng.integers(len(o),size=42))
        add(o,pad,np.zeros(len(o)),t,s)
x=torch.cat(features); y=torch.cat(labels); groups=np.array(groups); del features
def partition(ids):return sorted(set(ids),key=lambda n:hashlib.sha256(f'continuation-{n}'.encode()).digest())[::5]
held=set(partition(rescued)).union(partition(set(groups)-set(rescued)))
tr=torch.from_numpy(~np.isin(groups,list(held)));pos=y.abs()>.035
def metrics(pred):
    return {k:float((pred[q]-y[q]).square().mean().sqrt()) for k,q in [('active_rmse',~tr&pos),('inactive_rmse',~tr&~pos)]}
reference=metrics(torch.zeros_like(y))
def standard(a,minimum):
    mu=a[tr].mean(0);sd=a[tr].std(0).clamp_min(minimum)
    return (a-mu)/sd,mu,sd
# Small direct fit changes exactly one existing decoder row.
d0=net.decoder[:2](x);gd,mu,sd=standard(d0,.035)
sample_weight=np.where(pos.numpy(),8.,1.)
model=Ridge(alpha=80.,solver='cholesky').fit(gd[tr].numpy(),y[tr].numpy(),sample_weight=sample_weight[tr.numpy()])
w=torch.from_numpy(model.coef_)/sd
b=float(model.intercept_)-w@mu
with torch.no_grad():
    net.decoder[2].weight[lanes[4]]+=w
    net.decoder[2].bias[lanes[4]]+=b
    torch.save(dict(saved,actor=net.state_dict()),D/'linear.pt')
    linear=metrics(d0@w+b)
net.load_state_dict(saved['actor'])
# A bounded actor correction can remain silent on unrelated approaches.
gx,mu,sd=standard(x,.08);n=4
unit=torch.nn.Linear(x.shape[1],n);coef=torch.nn.Parameter(torch.full((n,),.085))
opt=torch.optim.Adam([*unit.parameters(),coef],lr=.007)
def gated(inp):
    v=unit(inp);return ((F.elu(v+1)-F.elu(v-1))*.5)@coef
a=(tr&pos).nonzero().flatten();off=(tr&~pos).nonzero().flatten()
best=None
for step in range(901):
    idx=torch.cat((a[torch.randint(len(a),(44,))],off[torch.randint(len(off),(196,))]))
    pred=gated(gx[idx]);loss=(pred-y[idx]).square().mean()+.00015*unit.weight.square().sum()+.001*coef.square().sum()
    opt.zero_grad();loss.backward();opt.step()
    if step%50==0:
        with torch.no_grad():
            stats=metrics(gated(gx));criterion=stats['active_rmse']+2*stats['inactive_rmse']
            if best is None or criterion<best[0]:
                best=(criterion,step,stats,tuple(v.detach().clone() for v in [unit.weight,unit.bias,coef]))
with torch.no_grad():
    w,b,c=best[-1];w=w/sd;b=b-w@mu
    v=d0[tr].double();mean=v.mean(0);v-=mean;cov=v.T@v/len(v)
    eye=torch.eye(len(mean),dtype=v.dtype);inv=torch.linalg.inv(cov+.0007*eye)
    A=net.decoder[2];rank=(A.weight.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
    drop=[j for j in rank if j!=lanes[3]][:2*n];keep=[j for j in rank if j not in drop]
    coeff=torch.linalg.solve(cov[keep][:,keep]+.00015*eye[:len(keep),:len(keep)],cov[keep][:,drop]).float()
    ow=A.weight[:,drop].clone();A.weight[:,keep]+=ow@coeff.T;A.bias+=ow@(mean[drop].float()-mean[keep].float()@coeff);A.weight[:,drop]=0.
    net.decoder[0].weight[drop]=torch.cat((w,w));net.decoder[0].bias[drop]=torch.cat((b+1,b-1))
    A.weight[lanes[4],drop]=torch.cat((c/2,-c/2))
    torch.save(dict(saved,actor=net.state_dict()),D/'bounded.pt')
    original=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
    original.load_state_dict(saved['actor']);v=original.decoder[:3](x);gate=((F.elu(x@w.T+b+1)-F.elu(x@w.T+b-1))*.5)@c
    v[:,lanes[4]]+=gate
    compile_rms=float((net.decoder(x[~tr])-original.decoder[3:](v[~tr])).square().mean().sqrt())
report=dict(episodes=len(set(groups)),paired_rescues=len(rescued),chosen_arms=successful_arms,frames=len(y),active_frames=int(pos.sum()),held_active=int((~tr&pos).sum()),held_groups=sorted(map(int,held)),zero=reference,linear=linear,bounded=best[2],selected_step=best[1],compile_action_rms=compile_rms)
dump(D/'fit.json',report);print({k:v for k,v in report.items() if k not in ('chosen_arms','held_groups')})
