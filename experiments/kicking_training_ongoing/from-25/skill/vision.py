"""Train a causal finite-history camera correction; fold it into the fixed-shape Actor."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
import torch
import yaml
from expert.collect import split_for
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panels import HERE,STUDY,BASE,TEACHER,atomic

ROOT=HERE.parents[2]
lags=(2,4,6,10,16)
current=[3,4,5,6,7,8,35,36,37,38,39,40,41,42,43,44,45,46]
past=[6,7,8,9,10,11,12]
rng=np.random.default_rng(59409)
items=[ROOT/r["trajectory"] for r in json.loads((STUDY/"native_rl/strike-data.json").read_text())]
items += [STUDY/r["trajectory"] for r in json.loads((STUDY/"training-goals.json").read_text())["trajectories"]]
features=[];clear=[];memory=[];ids=[];visible=[];raw=[];true=[];band=[];strike=[]
for path in items:
    meta=json.loads(path.with_suffix(".json").read_text())
    assert meta["split"]=="train" and split_for(meta["seed"],TEACHER)=="train"
    with np.load(path,allow_pickle=False) as f:
        o=f["observations"]; ball=f["qpos"][:-1,29:31]
    end=len(o)
    contact=int(meta["first_touch_s"]/.02)
    # Use whole episodes and oversample the approach and first strike.
    times=np.unique(np.r_[np.linspace(0,end-1,min(end,64),dtype=int),
                          np.arange(max(0,contact-40),min(end,contact+12),2)])
    c,s=o[:,11],o[:,12]; delta=ball-np.array([7.,0.])
    y=o[:,9:11]+np.stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1]),1)
    seen=o[:,8]
    ix=np.arange(end)
    age=ix-np.maximum.accumulate(np.where(seen>.5,ix,-1000))
    trust=np.maximum(0,1-age/12)
    obs=o[times]
    xx=[obs[:,current]]
    for d in lags:
        xx.append(o[(times-d).clip(0),:][:,past]-obs[:,past])
    features.append(np.column_stack(xx))
    clear.append(np.c_[seen[times,None]*y[times]-obs[:,6:8],np.zeros(len(times))])
    memory.append(np.c_[trust[times,None]*y[times]-obs[:,6:8],trust[times]-seen[times]])
    ids.extend([meta["seed"]]*len(times));visible.extend(seen[times]);raw.extend(obs[:,6:8]);true.extend(y[times])
    band.extend([meta["initial_conditions"]["distance"]==.8]*len(times))
    strike.extend((times>=contact-20)&(times<contact))
X=np.concatenate(features);fit=np.asarray(ids)%7!=0;vis=np.asarray(visible)>.5
assert sum(~fit)>200
current_dim=len(current)
report={"training_trajectories":len(items),"distinct_fitting_starts":len(set(np.asarray(ids)[fit].tolist())),
        "distinct_offline_holdout_starts":len(set(np.asarray(ids)[~fit].tolist())),"frames":len(X),
        "train_trajectory_paths":[str(p.relative_to(ROOT)) for p in items],"arms":{}}
torch.set_num_threads(1)
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
origin=VisionPolicy(cfg).eval()
ck=torch.load(BASE,map_location="cpu",weights_only=True)
origin.load_state_dict(ck["actor"])
probe=torch.from_numpy(np.tile(o[times[:50]].astype("float32").reshape(1,50,79),(2,1,1)))
for name,target,alpha in (("camera-denoise",clear,.75),("camera-history",memory,.70)):
    y=np.vstack(target)
    # More weight for launch/foot contact frames comes from their sampling frequency.
    reg=Ridge(alpha=20.,fit_intercept=False).fit(X[fit],y[fit])
    direct=Ridge(alpha=20.,fit_intercept=False).fit(X[fit,:current_dim],y[fit])
    mat=torch.zeros(50,3,79)
    mat[0][:,current]=torch.tensor(reg.coef_[:,:current_dim],dtype=mat.dtype)
    for j,d in enumerate(lags):
        block=torch.tensor(reg.coef_[:,current_dim+j*len(past):current_dim+(j+1)*len(past)],dtype=mat.dtype)
        mat[d][:,past]+=block
        mat[0][:,past]-=block
    instantaneous=torch.zeros(3,79)
    instantaneous[:,current]=torch.tensor(direct.coef_,dtype=mat.dtype)
    net=VisionPolicy(cfg).eval(); net.load_state_dict(ck["actor"])
    with torch.no_grad():
        enc=net.encoder[0].weight.reshape(-1,50,79)
        old=enc[:,:,6:9].clone()
        # Clip the oldest index to replicate the final available observation in each history.
        for d in (0,*lags):
            correction=alpha*(old@mat[d])
            if d==0:enc.add_(correction)
            else:
                enc[:,d:].add_(correction[:,:50-d]);enc[:,-1].add_(correction[:,50-d:].sum(1))
        dw=net.decoder[0].weight
        dw[:,:79]+=alpha*(dw[:,6:9].clone()@instantaneous)
        altered=probe.clone()
        for d in (0,*lags):
            src=probe[:,(torch.arange(50)+d).clamp_max(49)]
            altered[:,:,6:9]+=alpha*(src@mat[d].T)
        cur=probe[:,0].clone();cur[:,6:9]+=alpha*(cur@instantaneous.T)
        ref=origin.decoder(torch.cat((cur,origin.encoder(altered.flatten(1))),1))
        err=float((ref-net(probe)).abs().max())
        assert err<.0005
    original=np.asarray(raw); true_xy=np.asarray(true)
    predicted=original+reg.predict(X)[:,:2]*alpha
    sub=~fit&vis
    report["arms"][name]=dict(strength=alpha,compile_max_error=err,
         visible_heldout_raw_rmse_m=float(np.mean((original[sub]-true_xy[sub])**2)**.5),
         visible_heldout_temporal_rmse_m=float(np.mean((predicted[sub]-true_xy[sub])**2)**.5),
         offline_holdout_correction_error=float(np.mean((y[~fit]-reg.predict(X[~fit]))**2)**.5))
    near=sub&np.asarray(band)&np.asarray(strike)
    report["arms"][name]["visible_0.8m_last_0.4s"]=dict(frames=int(near.sum()),
         measured_rmse_m=float(np.mean((original[near]-true_xy[near])**2)**.5),
         temporal_rmse_m=float(np.mean((predicted[near]-true_xy[near])**2)**.5))
    path=HERE/(name+".pt")
    if path.is_file():
        prior=torch.load(path,weights_only=True,map_location="cpu")["actor"]
        assert all(torch.equal(value,prior[key]) for key,value in net.state_dict().items())
    else:torch.save({**ck,"actor":net.state_dict()},path)
atomic(HERE/"camera-fit.json",report)
print(report["arms"])
