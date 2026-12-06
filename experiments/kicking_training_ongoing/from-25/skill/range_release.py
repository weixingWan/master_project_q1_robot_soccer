"""Fit a legal sighting-conditioned early launch correction using hash-training trajectories."""
import json
from collections import defaultdict
import numpy as np
import torch
import yaml
from expert.collect import split_for
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panels import HERE,STUDY,BASE,TEACHER,atomic

torch.set_num_threads(1)
rng=np.random.default_rng(764121)
lags=list(range(0,16,2))
studybank=json.loads((STUDY/"training-goals.json").read_text())["trajectories"]
strike=json.loads((STUDY/"native_rl/strike-data.json").read_text())
holdseeds={r["seed"] for r in strike if r["offline_holdout"]}
items=[HERE.parents[2]/r["trajectory"] for r in strike]+[STUDY/r["trajectory"] for r in studybank]
geo=[];target=[];seeds=[];bands=[];heads=[];cal=[];probe=[]
ck=torch.load(BASE,map_location="cpu",weights_only=True)
model=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval().requires_grad_(False)
model.load_state_dict(ck["actor"])
bearingfit=json.loads((HERE/"adaptive-fit.json").read_text())
def smooth(x):
    def elu(z):return np.expm1(np.minimum(z,0))+np.maximum(z,0)
    return .5*(elu(x+1)-elu(x-1))
for f in items:
    meta=json.loads(f.with_suffix(".json").read_text()); seed=meta["seed"]
    assert meta["split"]=="train" and split_for(seed,TEACHER)=="train"
    ini=meta["initial_conditions"]
    with np.load(f) as z:o=z["observations"];pad=z["initial_history"]
    for t in range(9,44,3):
        h=observation_history(o,t,pad)
        cam=h[lags,6:9].mean(0)
        # Per-frame ground truth identifies the training stratum only. The controller
        # receives the legal delayed camera and goal-direction entries of its history.
        geo.append(np.r_[cam,h[0,9:11]])
        p=smooth(h[0,9:11]@bearingfit["gate_coefficients"]+bearingfit["gate_intercept"])
        target.append(p if ini["distance"]==.8 else 0.)
        seeds.append(seed);bands.append(ini["distance"]);heads.append(ini["heading_degrees"])
    if seed not in holdseeds and seed%7 and f.is_relative_to(STUDY):
        t=np.unique(np.r_[np.arange(0,48,4),rng.integers(48,len(o),min(20,len(o)-48))])
        h=torch.tensor(np.stack([observation_history(o,int(i),pad) for i in t])).float()
        cal.append(model.encoder[:2](h.flatten(1)))
        if len(probe)<12:probe.append((h,model(h)))
x,y,vis,gx,gy=np.array(geo).T;target=np.array(target);bands=np.array(bands);heads=np.array(heads)
seeds=np.array(seeds);train=(seeds%7!=0)&~np.isin(seeds,list(holdseeds))
assert len(set(seeds[train])&set(seeds[~train]))==0
group=np.array([str(b)+"/"+str(h) for b,h in zip(bands,heads)])
w=np.zeros_like(target)
for grp in set(group):
    mask=train&(group==grp)
    w[mask]=(3. if np.any(bands[mask]==.8) else 1.) / max(mask.sum(),1)
# Do not score rows with no plausible image as false negatives: the desired action
# there is the incumbent. No sight (and any single in-range sight) has zero bonus.
target[vis<.25]=0
fitrows=np.flatnonzero(train)
def gate(param,idx):
    beta,k,b,lo,hi=param
    z=k*(x[idx]+beta*y[idx])+b*(1-vis[idx])
    return smooth(z-k*lo*vis[idx])-smooth(z-k*hi*vis[idx])
best=None
for beta in (-.45,0.,.45):
    for k in (10.,16.,24.):
        for b in (5.,8.):
            for lo in (.32,.45,.57,.68):
                for hi in (.83,.98,1.18,1.34):
                    param=(beta,k,b,lo,hi);a=gate(param,fitrows)
                    if np.max(np.abs(a[vis[fitrows]<=.125]),initial=0.)>.005:continue
                    wt=w[fitrows]
                    scale=float(np.clip((wt*a*target[fitrows]).sum()/max((wt*a*a).sum(),1e-6),0,1))
                    loss=float((wt*(scale*a-target[fitrows])**2).sum()/wt.sum())
                    if best is None or loss<best[0]:best=(loss,param,scale)
loss,param,scale=best;beta,k,b,lo,hi=param
full=scale*gate(param,np.arange(len(y)))
def subset(mask):return dict(frames=int(mask.sum()),mean_slow_share=float(full[mask].mean()),max_slow_share=float(full[mask].max()))
audit={str(d):{str(h):subset((~train)&(heads==h)&(bands==d)) for h in (-60,0,60)} for d in (.4,.8,1.5,3.)}
# Replace the 32 least consequential non-clock first-layer units. Regress their
# contributions onto the remaining units before using them for the range gate.
a=torch.cat(cal).double();mu=a.mean(0);a-=mu
ids,clockrow=json.loads((STUDY/"native_rl/routed.json").read_text())["lanes"][:2]
W=model.encoder[2].weight
cov=a.T@a/len(a); precision=torch.linalg.inv(cov+torch.eye(len(mu))*.001)
priority=(W.norm(dim=0)/precision.diag().sqrt()).argsort().tolist()
redirect=[i for i in priority if i not in ids][:32];keep=[i for i in range(len(mu)) if i not in redirect]
coef=torch.linalg.solve(cov[keep][:,keep]+torch.eye(len(keep))*.001,cov[keep][:,redirect]).float()
removed=W[:,redirect].clone();W[:,keep]+=removed@coef.T
model.encoder[2].bias+=removed@(mu[redirect].float()-mu[keep].float()@coef);W[:,redirect]=0
err=sum((model(h)-v).square().sum().item() for h,v in probe)/sum(v.numel() for _,v in probe)
first=model.encoder[0];lanes=iter(redirect)
for old in (8,16,24,28):
    for lag,timing in ((round(old*1.55),1),(old,-1)):
        for boundary,window in ((lo,1),(hi,-1)):
            for delta,part in ((1,1),(-1,-1)):
                row=next(lanes);first.weight[row]=0;first.weight[row,lag*79+2]=-(2**20)
                first.bias[row]=-(2**20)+b+delta
                for j in lags:
                    first.weight[row,j*79+6]=k/len(lags);first.weight[row,j*79+7]=k*beta/len(lags)
                    first.weight[row,j*79+8]=(-k*boundary-b)/len(lags)
                W[clockrow,row]=timing*window*part*scale/8
torch.save({**ck,"actor":model.state_dict()},HERE/"range-release.pt")
atomic(HERE/"range-fit.json",dict(fit_seeds=len(set(seeds[train])),heldout_seeds=len(set(seeds[~train])),
      training_windows=int(train.sum()),holdout_windows=int((~train).sum()),parameters=list(param),strength=scale,
      clock_compression_rmse=err**.5,training_weighted_mse=loss,
      visibility_zero=subset(vis==0),visibility_one=subset(vis==.125),heldout=audit,
      extra_lags=lags,gate_source="Delayed camera forward, lateral and visibility. Target from paired native heading-conditioned outcomes.",
      validation_panels={"range-focus":9716000,"range-all":9718000}))
print("range gate",param,scale,err**.5,audit,flush=True)
