"""Fit continuous range and first-approach range class on whole training episodes."""
import json
import hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from expert.dataset import observation_history
from expert.collect import split_for
from panel import D,OLD,review
from sensor import features,class_features,DISTANCES

rng=np.random.default_rng(1719810)
archive=OLD.parent/'kicking-full-goal-20261206'
base=archive.parents[1]
teacher=review.TEACHER
sources={}
for row in json.loads((archive/'training-goals.json').read_text())['trajectories']:
    sources[row['seed'],str(archive/row['trajectory'])]=archive/row['trajectory']
for folder in ['training','training-near-right']:
    d=OLD/'contact'/folder
    for seed,_ in json.loads((d/'manifest.json').read_text())['goals']:
        sources[seed,str(d)]=d/f'{seed}.npz'
pool=json.loads((base/'logs/kicking-assessment-collection/goals.json').read_text())['online']
# Stratify training archives but do not supply these layout labels to either fit.
buckets={}
for row in pool:
    meta=json.loads((base/row['metadata']).read_text())
    layout=meta.get('base_case_index',meta.get('layout'))
    if layout is None:raise ValueError(list(meta))
    if split_for(row['seed'],teacher)=='train':buckets.setdefault(layout,[]).append(row)
for batch in buckets.values():
    for idx in rng.permutation(len(batch))[:24]:
        row=batch[idx];sources[row['seed'],str(base/row['trajectory'])]=base/row['trajectory']
items=[]
for (seed,_),path in sources.items():
    if split_for(seed,teacher)!='train':continue
    with np.load(path) as p:
        o=p['observations'];initial=p['initial_history'];q=p['qpos']
        dist=np.linalg.norm(q[:,:2]-q[:,-7:-5],axis=1)
        touch=np.flatnonzero(p['foot_ball_contact'].any(axis=1))
    limit=min(len(o),int(touch[0]) if len(touch) else len(o))
    t=np.unique(np.r_[np.arange(0,min(limit,100),3),rng.integers(len(o),size=20)])
    h=np.stack([observation_history(o,int(i),initial) for i in t])
    x,n=features(h)
    hold=int(hashlib.sha256(f'range-cal-{seed}'.encode()).hexdigest(),16)%5==0
    items.append((x,n,dist[t],np.full(len(t),np.abs(DISTANCES-dist[0]).argmin()),t,
                  np.full(len(t),limit),np.full(len(t),hold),np.full(len(t),seed)))
x,n,r,cls,t,touch,hold,seeds=[np.concatenate(a) for a in zip(*items)]
mask=(~hold)&(n>0);sc=StandardScaler().fit(x[mask]);reg=Ridge(alpha=7.).fit(sc.transform(x[mask]),r[mask])
pred=reg.predict(sc.transform(x)).clip(.12,5.)
early=(t<np.minimum(touch,80))
xm=class_features(x)
fit=mask&early;scale=StandardScaler().fit(xm[fit])
lr=LogisticRegression(C=.3,max_iter=500,class_weight='balanced').fit(scale.transform(xm[fit]),cls[fit])
logits=lr.decision_function(scale.transform(xm));cal=hold&early&(n>=2)
# Calibrate temperature only on separate training seeds, with equal class weights.
weights=1/np.bincount(cls[cal],minlength=4).clip(1)
def prob(z):
    v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)
def ce(temp):
    p=prob(logits[cal]/temp)[np.arange(cal.sum()),cls[cal]]
    return np.average(-np.log(p.clip(1e-9)),weights=weights[cls[cal]])
temp=min(np.arange(.65,2.05,.05),key=ce)
estimated=prob(logits/temp)
masks=[n==0,n==1,(n>=2)&(n<=4),n>=5]
bands=[]
for group in masks:
    ii=hold&group
    a=cal&group
    bands.append(dict(frames=int(ii.sum()),median_abs_m=float(np.median(abs(pred[ii]-r[ii]))),
                      abs90_m=float(np.quantile(abs(pred[ii]-r[ii]),.9)),first_range_accuracy=float(np.mean(estimated[a].argmax(1)==cls[a])) if a.any() else None))
assert set(cls[fit])==set(range(4))
np.savez(D/'fit.npz',rmean=sc.mean_,rstd=sc.scale_,rw=reg.coef_,rb=reg.intercept_,cmean=scale.mean_,cstd=scale.scale_,
         cw=lr.coef_,cb=lr.intercept_,temp=temp,sigma=[max(.1,z['abs90_m']/1.645) for z in bands])
report=dict(training_seed_count=len(set(seeds[~hold])),calibration_seed_count=len(set(seeds[hold])),
            frames=len(x),fitted_first_approach_frames=int(fit.sum()),calibrated_frames=int(cal.sum()),temperature=temp,
            range_intervals_by_seen_count=bands,class_counts=np.bincount(cls[fit]).tolist())
review.dump(D/'range-fit.json',report);print(report,flush=True)
