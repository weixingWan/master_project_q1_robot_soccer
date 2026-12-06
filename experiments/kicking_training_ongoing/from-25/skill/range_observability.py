"""Audit early range discrimination using only observed ball and goal directions."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from expert.collect import split_for
from expert.dataset import observation_history
from panels import HERE,STUDY,TEACHER,atomic
s=json.loads((STUDY/"native_rl/strike-data.json").read_text())
t=json.loads((STUDY/"training-goals.json").read_text())["trajectories"]
hold={r["seed"] for r in s if r["offline_holdout"]}
paths=[HERE.parents[2]/r["trajectory"] for r in s]+[STUDY/r["trajectory"] for r in t]
rows=[]
for f in paths:
    m=json.loads(f.with_suffix(".json").read_text());seed=m["seed"];assert split_for(seed,TEACHER)=="train"
    d=m["initial_conditions"]["distance"];head=m["initial_conditions"]["heading_degrees"]
    with np.load(f) as z:o=z["observations"]
    for i in range(9,44,3):
        sample=o[(i%2):i+1:2];sample=sample[sample[:,8]>.5]
        if len(sample)<3:continue
        # Rotate each detected body-relative ball measurement into the goal line
        # the Actor sees at that same observation. No observations before time 0.
        g=sample[:,9:11];unit=g/np.linalg.norm(g,axis=1,keepdims=True);b=sample[:,6:8]
        along=(b*unit).sum(1);lateral=b[:,1]*unit[:,0]-b[:,0]*unit[:,1]
        rows.append((seed,d,head,len(sample),i,np.mean(b[:,0]),np.median(b[:,0]),np.mean(b[:,1]),np.mean(along),
                     np.median(along),np.std(along),np.mean(abs(lateral)),np.median(np.linalg.norm(b,axis=1))))
a=np.asarray(rows);seed,d,head=a[:,:3].T
train=~np.isin(seed,list(hold))&(seed%7!=0);target=d==.8
group=np.array([str(b)+"/"+str(h) for b,h in zip(d,head)])
w=np.zeros(len(d))
for name in np.unique(group):
    for mask in (train,~train):
        ix=(group==name)&mask;w[ix]=1/max(1,ix.sum())
w/=w[train].mean()
out={}
for name,cols in (("forward_only",[3,4,5,6]),("goal_ray_range",[3,4,8,9,10,11,12])):
    X=a[:,cols]
    model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,min_samples_leaf=20,learning_rate=.06,l2_regularization=.8,random_state=2026).fit(X[train],target[train],sample_weight=w[train])
    y=model.predict_proba(X)[:,1]
    # Threshold is fixed with the training fold, requiring <=5% balanced false activation.
    thresh=min(x for x in np.arange(.01,1.01,.01) if np.average(y[train&~target]>=x,weights=w[train&~target])<=.05)
    q=~train
    out[name]=dict(train_threshold=round(float(thresh),2),heldout_auc=float(roc_auc_score(target[q],y[q],sample_weight=w[q])),
        heldout_recall=float(np.average(y[q&target]>=thresh,weights=w[q&target])),
        heldout_false_trigger=float(np.average(y[q&~target]>=thresh,weights=w[q&~target])))
atomic(HERE/"range-observability.json",dict(credible_sightings_required=3,native_course_scores=False,eligible_windows=len(a),
      eligible_holdout_windows=int((~train).sum()),eligible_training_seeds=len(set(seed[train])),eligible_holdout_seeds=len(set(seed[~train])),models=out))
print(out)
