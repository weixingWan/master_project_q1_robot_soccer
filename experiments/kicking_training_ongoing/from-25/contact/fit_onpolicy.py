"""Fit the single waist output from genuine reference successes and lawful preservation anchors."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from gaze_policy import waist_delta
from trace import HERE,MODEL,save_json

OLD=HERE.parents[1]/"kicking-full-goal-20261206"
sys.path.insert(0,str(OLD.parent/"kicking-training-audit-20261205-2216/python-libs"))
from sklearn.linear_model import Ridge

torch.set_num_threads(1)
model=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval().requires_grad_(False)
checkpoint=torch.load(MODEL,weights_only=True,map_location="cpu")
model.load_state_dict(checkpoint["actor"])
prior=torch.load(HERE.parent/"vision-turn/right.pt",weights_only=True,map_location="cpu")["actor"]
last="decoder.6."
w0=(prior[last+"weight"][13]-checkpoint["actor"][last+"weight"][13]).double().numpy()
b0=float(prior[last+"bias"][13]-checkpoint["actor"][last+"bias"][13])
manifest=json.loads((HERE/"training/manifest.json").read_text())
archive=json.loads((OLD/"training-goals.json").read_text())["trajectories"]
buckets={}
for i,row in enumerate(archive):
    buckets.setdefault(row["layout"],[]).append((row["seed"],OLD/row["trajectory"]))
# Distinct starts are held out together even if several old controls scored at the same start.
oldfiles=[(s,p,False) for rows in buckets.values() for s,p in rows[:5]]
newfiles=[(s,HERE/f"training/{s}.npz",True) for s,_ in manifest["goals"]]
assert newfiles and set(x[0] for x in newfiles).isdisjoint({x[0] for x in oldfiles})
def seedfold(seeds):
    # A stable split with at least one independent demonstration in small cohorts.
    return set(sorted(set(seeds),key=lambda s:hashlib.sha256(f"gaze-{s}".encode()).digest())[::5])
test=seedfold([r[0] for r in newfiles])|seedfold([r[0] for r in oldfiles])
rng=np.random.default_rng(7140)
xs=[];ys=[];is_new=[];is_test=[];ts=[];seeds=[]
for seed,path,new in oldfiles+newfiles:
    with np.load(path,allow_pickle=False) as f:
        obs=f["observations"];reset=f["initial_history"];raw=f["raw_actions"]
    # The physical camera correction matters around launch, turn and strike.
    t=np.unique(np.r_[np.arange(0,min(180,len(obs)),2),rng.choice(len(obs),min(48,len(obs)),replace=False)])
    hs=torch.from_numpy(np.stack([observation_history(obs,int(i),reset) for i in t])).float()
    o=hs[:,0]
    h=model.decoder[:-1](torch.cat((o,model.encoder(hs.flatten(1))),dim=1))
    actions=model.decoder[-1](h)
    y=waist_delta(o,hs,actions).numpy()
    if new:
        assert np.abs(actions[:,13].numpy()+y-raw[t,13]).max()<2.e-5
    xs.append(h.numpy());ys.append(y);is_new.extend([new]*len(t));is_test.extend([seed in test]*len(t));ts.extend(t);seeds.extend([seed]*len(t))
x=np.concatenate(xs).astype(np.float64); y=np.concatenate(ys).astype(np.float64);new=np.array(is_new);val=np.array(is_test);ts=np.array(ts);seeds=np.array(seeds)
prior_pred=x@w0+b0
# Equal mass for the on-policy sequence distribution and the historical corrections.
# Favor identifying states where the intervention actually changes the command.
w=np.ones(len(x))
w[np.abs(y)>.15]*=3.
w[ts<28]*=3.
for g,weight in [(new,.60),(~new,.40)]:
    for split in (val,~val):
        sub=g&split
        w[sub]*=weight*split.sum()/w[sub].sum()
def metrics(pred,mask):
    return {k:float(np.average((pred[q]-y[q])**2,weights=w[q])**.5) if q.any() else None
            for k,q in (("weighted",mask),("on_policy",mask&new),("history",mask&~new),
                        ("active",mask&(np.abs(y)>.15)),("startup",mask&(ts<28)))}
models={}
stats={}
for lam in (1.,10.,100.,500.):
    reg=Ridge(alpha=lam).fit(x[~val],y[~val]-prior_pred[~val],sample_weight=w[~val])
    pred=prior_pred+reg.predict(x)
    models[lam]=reg
    stats[lam]=metrics(pred,val)
choice=min(stats,key=lambda k:stats[k]["weighted"])
prior_stats=metrics(prior_pred,val)
# Keep one frozen parameterization after the seed-level offline comparison.
reg=models[choice]
final_w=w0+reg.coef_; final_b=b0+reg.intercept_
checkpoint["actor"][last+"weight"][13]+=torch.from_numpy(final_w).float()
checkpoint["actor"][last+"bias"][13]+=float(final_b)
dest=HERE/"onpolicy-waist.pt"
tmp=dest.with_suffix(".tmp");torch.save(checkpoint,tmp);tmp.replace(dest)
save_json(HERE/"onpolicy-fit.json",dict(source_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
    prior_gaze_sha256=hashlib.sha256((HERE.parent/"vision-turn/right.pt").read_bytes()).hexdigest(),
    actor_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    new_scoring_trajectories=len(newfiles),historical_scoring_trajectories=len(oldfiles),
    distinct_new_starts=len({r[0] for r in newfiles}),total_fit_frames=int((~val).sum()),total_holdout_frames=int(val.sum()),
    holdout_seeds=sorted(test),alphas=stats,chosen_alpha=choice,prior_right=prior_stats,
    frozen_action=metrics(np.zeros_like(y),val),chosen=stats[choice],
    same_other_parameters=all(torch.equal(v,model.state_dict()[k]) for k,v in checkpoint["actor"].items() if k not in [last+"bias",last+"weight"]),
    same_other_output_rows=all(torch.equal(checkpoint["actor"][last+k][np.arange(22)!=13],model.state_dict()[last+k][np.arange(22)!=13]) for k in ["bias","weight"])))
print("new trajectories",len(newfiles),"prior",prior_stats,"chosen",stats[choice],flush=True)
