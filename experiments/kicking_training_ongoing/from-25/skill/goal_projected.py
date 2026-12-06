"""Compile three camera-to-goal projections and a confidence-gated launch duration."""
import json
import numpy as np
import torch
import yaml
from expert.collect import split_for
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panels import HERE,STUDY,BASE,TEACHER,atomic

torch.set_num_threads(1)
rng=np.random.default_rng(888612)
ck=torch.load(BASE,map_location="cpu",weights_only=True)
model=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval().requires_grad_(False)
model.load_state_dict(ck["actor"]); enc=model.encoder
native=json.loads((STUDY/"native_rl/strike-data.json").read_text())
extra=json.loads((STUDY/"training-goals.json").read_text())["trajectories"]
hold={r["seed"] for r in native if r["offline_holdout"]}
paths=[HERE.parents[2]/r["trajectory"] for r in native]+[STUDY/r["trajectory"] for r in extra]
steps=np.arange(0,32,2);sect=np.deg2rad([-60,0,60]);unit=np.c_[np.cos(sect),np.sin(sect)]
ray=[];visibility=[];site=[];seedlist=[];head=[];exact=[];estimate=[];sectorlist=[];ca=[];cb=[];probes=[]
def smooth(x):
    def e(v):return np.expm1(np.minimum(v,0.))+np.maximum(v,0.)
    return (e(x+1)-e(x-1))*.5
for path in paths:
    m=json.loads(path.with_suffix(".json").read_text());seed=m["seed"]
    assert m["split"]=="train" and split_for(seed,TEACHER)=="train"
    with np.load(path) as z:o=z["observations"];ini=z["initial_history"]
    for t in range(9,44,3):
        h=observation_history(o,t,ini);cam=h[steps,6:9];vt=cam[:,2].mean();g=h[steps,9:11]
        j=int((unit@h[0,9:11]).argmax())
        proj=(cam[:,:2]@unit[j]).mean()
        if vt:
            true=((cam[:,:2]*g).sum(1)/np.maximum(np.linalg.norm(g,axis=1),1e-6)).mean()
            exact.append(true/vt);estimate.append(proj/vt)
        ray.append(proj);visibility.append(vt);site.append(m["initial_conditions"]["distance"])
        seedlist.append(seed);head.append(m["initial_conditions"]["heading_degrees"]);sectorlist.append(j)
    if seed not in hold and seed%7 and (path.is_relative_to(STUDY) or rng.random()<.40):
        times=np.unique(np.r_[np.arange(0,50,3),rng.integers(50,len(o),min(28,len(o)-50))])
        h=torch.tensor(np.stack([observation_history(o,int(i),ini) for i in times])).float()
        a=enc[:2](h.flatten(1));ca.append(a);cb.append(enc[2:4](a))
        if len(probes)<18:probes.append((h,model(h)))
d=np.array(site);ss=np.array(seedlist);fit=~np.isin(ss,list(hold))&(ss%7!=0);p=np.array(ray);v=np.array(visibility);head=np.array(head)
g=np.array([str(a)+"/"+str(b) for a,b in zip(d,head)])
w=np.zeros(len(d))
for key in set(g):
    use=fit&(g==key)
    if use.any():w[use]=(2. if np.any(d[use]==.8) else 1.)/use.sum()
choose=[];gain=70.;margin=.28
for k in (20.,28.,36.):
    for b in (8.,12.,16.):
        for lo in (.45,.55,.65,.75):
            for hi in (.83,.95,1.10,1.25):
                z=k*p+b*(1-v);r=smooth(z-k*lo*v)-smooth(z-k*hi*v)
                # Fraction of the greatest one- or two-lag additional delay, the
                # same 1/4 and 1/2 clock increments used in deployment.
                active=.5*(np.clip((r-margin)/.25,0,1)+np.clip((r-margin)/.5,0,1))
                if active[(v<=2/16)&fit].max(initial=0)>.001:continue
                want=(d==.8)&(v>=3/16)
                loss=float(np.average((active[fit]-want[fit])**2,weights=w[fit]))
                choose.append((loss,k,b,lo,hi))
loss,k,b,lo,hi=min(choose)
# Bias, phase, and slope are selected only from the supervised training fold.
bearingfit=json.loads((HERE/"adaptive-fit.json").read_text()); out=[[] for _ in range(3)]
for x in bearingfit["launch_examples"]:
    base=json.loads((HERE/"train/incumbent"/(str(x["seed"])+".json")).read_text())
    j=(int(-base["initial_conditions"]["base_case"]["heading_degrees"])+60)//60
    out[j].append(x["fit_slow_share"])
amplitudes=[float(np.mean(z)) for z in out]
clock,cbrow,cz=json.loads((STUDY/"native_rl/routed.json").read_text())["lanes"][:3]
def free(X,next_layer,n,protect):
    a=torch.cat(X).double();mu=a.mean(0);a-=mu
    cov=a.T@a/len(a);reg=.0007
    P=torch.linalg.inv(cov+torch.eye(len(mu))*reg)
    W=next_layer.weight
    ranked=(W.norm(dim=0)/P.diag().sqrt()).argsort().tolist()
    freed=[i for i in ranked if i not in protect][:n];keep=[i for i in range(len(mu)) if i not in freed]
    coef=torch.linalg.solve(cov[keep][:,keep]+torch.eye(len(keep))*reg,cov[keep][:,freed]).float()
    old=W[:,freed].clone();W[:,keep]+=old@coef.T;next_layer.bias+=old@(mu[freed].float()-mu[keep].float()@coef);W[:,freed]=0
    return freed
cols=iter(free(ca,enc[2],20,clock)); mids=iter(free(cb,enc[4],6,[cbrow]))
rmse=(sum((model(h)-y).square().sum().item() for h,y in probes)/sum(y.numel() for h,y in probes))**.5
first=enc[0]
def neuron(bias):
    i=next(cols);first.weight[i]=0;first.bias[i]=bias;return i
ranges=[]
for vec in unit:
    weights=torch.zeros(first.out_features)
    for border,sign in ((lo,1),(hi,-1)):
        for shift,twin in ((1,1),(-1,-1)):
            i=neuron(b+shift)
            for lag in steps:
                first.weight[i,lag*79+6:lag*79+9]=torch.tensor([k*vec[0],k*vec[1],-k*border-b])/len(steps)
            weights[i]=sign*twin/2
    ranges.append(weights)
# Signed goal angles cross +/-30 degrees at gy=+/-tan(30)*gx, independent of field location.
switch=[]
for s in (-1,1):
    weights=torch.zeros(first.out_features)
    for shift,sgn in ((1,1),(-1,-1)):
        i=neuron(shift);first.weight[i,9:11]=torch.tensor([-np.tan(np.pi/6),s])*4
        weights[i]=sgn/2
    switch.append(weights)
phase=torch.zeros(first.out_features)
for old in (8,16,24,28):
    i=neuron(-(2**20));first.weight[i,round(old*1.55)*79+2]=-(2**20)
    phase[i]+=1/4;phase[clock[old//4-1]]-=1/4
for j,rayweights in enumerate(ranges):
    direction=(switch[0],-switch[0]-switch[1],switch[1])[j]
    in_sector_constant=1. if j==1 else 0.
    z=rayweights+2*direction
    bias=2*(in_sector_constant-1)-margin
    # Parse a positive delay only in this visible range/heading sector. Subtract the
    # same ELU when extra delay is zero, restoring the compressed base gait exactly.
    for sign,ph in ((1,0),(-1,1)):
        i=next(mids);enc[2].weight[i]=(z-ph*phase)*gain;enc[2].bias[i]=bias*gain
        enc[4].weight[cz,i]=sign*amplitudes[j]/gain
torch.save({**ck,"actor":model.state_dict()},HERE/"goal-projected.pt")
z=k*p+b*(1-v);r=smooth(z-k*lo*v)-smooth(z-k*hi*v)
frac=.5*(np.clip((r-margin)/.25,0,1)+np.clip((r-margin)/.5,0,1))
stats={str(band):dict(windows=int(((d==band)&~fit).sum()),mean_gate=float(frac[(d==band)&~fit].mean())) for band in set(d)}
atomic(HERE/"goal-projected-fit.json",dict(training_seeds=len(set(ss[fit])),heldout_seeds=len(set(ss[~fit])),
    no_absolute_sites=True,max_gate_with_fewer_than_three_sightings=float(frac[v<3/16].max()),
    deployed_projection_vs_raw_goal_ray_rmse_m=float(np.mean((np.array(exact)-estimate)**2)**.5),
    parameters=dict(steepness=k,confidence=b,lower=lo,upper=hi,margin=margin),sector_directions_deg=[-60,0,60],
    sector_strengths=amplitudes,compression_action_rmse=rmse,heldout=stats,focus_guard_start=9720000))
print("goal projection",stats,"comp",rmse,flush=True)
