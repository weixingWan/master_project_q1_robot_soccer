"""Fit one bounded close-right waist reflex inside four penultimate course Actor channels."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from gaze_policy import waist_delta
from trace import HERE, MODEL, EXPECTED, save_json

OLD=HERE.parents[1]/"kicking-full-goal-20261206"
sys.path.insert(0,str(OLD.parent/"kicking-training-audit-20261205-2216/python-libs"))
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(1)
torch.manual_seed(997)
rng=np.random.default_rng(841)
assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==EXPECTED
data=torch.load(MODEL,weights_only=True,map_location="cpu")
net=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval().requires_grad_(False)
net.load_state_dict(data["actor"])
group={}
for row in json.loads((OLD/"training-goals.json").read_text())["trajectories"]:
    group.setdefault(row["layout"],[]).append((row["seed"],row["layout"],OLD/row["trajectory"]))
files=[r for rows in group.values() for r in rows[:6]]
for subset in ("training","training-near-right"):
    for seed,layout in json.loads((HERE/subset/"manifest.json").read_text())["goals"]:
        files.append((seed,layout,HERE/subset/f"{seed}.npz"))
def holdout(seeds):
    return set(sorted(set(seeds),key=lambda s:hashlib.sha256(f"closebearing:{s}".encode()).digest())[::5])
val=holdout([s for s,l,_ in files if l in (10,11)])|holdout([s for s,l,_ in files if l not in (10,11)])
parts=[[] for _ in range(7)]
for s,layout,path in files:
    with np.load(path) as p:obs=p["observations"];initial=p["initial_history"]
    time=np.unique(np.r_[np.arange(0,min(170,len(obs)),2),rng.choice(len(obs),min(len(obs),64),replace=False)])
    h=torch.from_numpy(np.stack([observation_history(obs,int(i),initial) for i in time])).float()
    z=net.encoder(h.flatten(1))
    d1=net.decoder[:4](torch.cat((h[:,0],z),1));d2=net.decoder[4:6](d1)
    y=waist_delta(h[:,0],h,net.decoder[-1](d2))
    # The native diagnostics located the rescue on close +60-degree approaches.
    # Restrict supervision to this subgroup up to 3 s. Subgroup IDs are training labels only.
    near=torch.full((len(time),),layout in (10,11))
    t=torch.from_numpy(time)
    y=torch.where(near & (t<150) & (y.abs()>.055),y,0.)
    for a,b in zip(parts,[d1,d2,y,near,t,torch.full_like(t,layout),torch.full_like(t,s)]):a.append(b)
X,H,Y,near,T,L,S=[torch.cat(p) for p in parts]
train=~torch.isin(S,torch.tensor(sorted(val)))
active=Y.abs()>.055
anchors=(~near)|(T<28)|(T>=150)
mean=X[train].mean(0);scale=X[train].std(0).clamp_min(.05)
xn=(X-mean)/scale
phase=Y[train&active]
print("samples",len(Y),"active",len(phase),"negative",(phase<0).sum().item(),"positive",(phase>0).sum().item(),flush=True)
# Two separately trained detectors drive saturated ELU differences. Each response decays
# exponentially to zero on inactive states and reaches exactly one at high confidence.
mixed=(phase>0).sum().item()>=40
sets=[(Y<-.11),(Y>.11)] if mixed else [(Y<-.11)&(L==10),(Y<-.11)&(L==11)]
amp=torch.tensor([-.78,.78 if mixed else -.78])
linear=nn.Linear(X.shape[1],2)
with torch.no_grad():
    for j,binary in enumerate(sets):
        lr=LogisticRegression(C=.025,max_iter=700).fit(xn[train].numpy(),binary[train].numpy())
        linear.weight[j].copy_(torch.from_numpy(lr.coef_[0]).float())
        linear.bias[j].copy_(torch.tensor(lr.intercept_[0]+1.25))
amp=nn.Parameter(amp)
opt=torch.optim.Adam([*linear.parameters(),amp],lr=.001)
elu=nn.ELU()
width=2.
def prediction(x):
    z=linear(x)
    return ((elu(z)-elu(z-width))/width)@amp
def rmse(v,mask):
    return float(v[mask].square().mean().sqrt()) if mask.any() else None
def stats(split):
    p=prediction(xn)
    e=p-Y
    return dict(off=rmse(e,split&anchors),startup=rmse(e,split&(T<28)),active=rmse(e,split&active),
                active_rms=rmse(Y,split&active),leak=rmse(e,split&~active),all=rmse(e,split))
indices=[m.nonzero().flatten() for m in [train&active,train&near&~active,train&~near]]
best=None
for step in range(1001):
    if step in [0,100,250,500,750,1000]:
        with torch.no_grad():
            m=stats(~train);metric=m["active"]+4*m["off"]+3*m["startup"]
            if best is None or metric<best[0]:
                best=(metric,step,{k:v.clone() for k,v in linear.state_dict().items()},amp.clone(),m)
    idx=torch.cat([u[torch.randint(len(u),(count,))] for u,count in zip(indices,[100,110,150])])
    p=prediction(xn[idx]);wt=1+4*anchors[idx].float()+4*(T[idx]<28).float()
    loss=((p-Y[idx]).square()*wt).mean()+.00008*linear.weight.square().sum()
    opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():amp.clamp_(-.79,.79)
linear.load_state_dict(best[2])
amp=best[3]
with torch.no_grad():
    # Preserve each existing action by regressing the four removed feature contributions onto
    # the retained features using training starts only. All earlier layers stay bit-identical.
    A=net.decoder
    protected=json.loads((OLD/"native_rl/routed.json").read_text())["lanes"][5]
    v=H[train].double();av=v.mean(0);v-=av;cov=v.T@v/len(v)
    W=A[6].weight
    inv=torch.linalg.inv(cov+.0001*torch.eye(len(av)))
    rank=(W.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
    drop=[k for k in rank if k not in protected][:4];keep=[k for k in range(len(av)) if k not in drop]
    coef=torch.linalg.solve(cov[keep][:,keep]+.00001*torch.eye(len(keep)),cov[keep][:,drop]).float()
    comp=av[drop].float()-av[keep].float()@coef
    untouched=net.decoder[6](H)
    removed=W[:,drop].clone()
    W[:,keep]+=removed@coef.T;A[6].bias+=removed@comp;W[:,drop]=0.
    for j in range(2):
        pair=drop[2*j:2*j+2]
        w=linear.weight[j]/scale
        b=linear.bias[j]-w@mean
        A[4].weight[pair]=w;A[4].bias[pair]=torch.stack((b,b-width))
        W[13,pair]=torch.stack((amp[j],-amp[j]))/width
    built=net.decoder[4:](X)-untouched
    other=torch.cat((built[:,:13],built[:,14:]),dim=1)
    err=built[:,13]-Y
    fit=dict(native_goal_episodes=len(files),distinct_training_starts=len(set(S[train].tolist())),
             distinct_offline_validation_starts=len(val),selected_epoch=best[1],
             replacement_channels=drop,amplitudes=amp.tolist(),samples=len(X),active_train=int((train&active).sum()),
             active_validation=int((~train&active).sum()),offline=best[4],
             export_off_waist_rmse=rmse(err,(~train)&anchors),export_active_waist_rmse=rmse(err,(~train)&active),
             export_start_waist_rmse=rmse(err,(~train)&(T<28)),nonwaist_all_rmse=rmse(other,~train),
             nonwaist_early_rmse=rmse(other,(~train)&(T<28)),source_sha256=EXPECTED)
    data["actor"]=net.state_dict()
    dest=HERE/"near-gate.pt";torch.save(data,dest)
    fit["sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
    save_json(HERE/"near-gate-fit.json",fit);print(fit,flush=True)
