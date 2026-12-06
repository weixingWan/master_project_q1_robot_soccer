"""Audit an observable reset signature against held-out whole trajectories."""
import json
import numpy as np
from sklearn.svm import LinearSVC
from panels import HERE,STUDY,atomic
rs=json.loads((STUDY/"native_rl/strike-data.json").read_text());rng=np.random.default_rng(141152)
train=[];frozen=[];ids=[]
for r in rs:
    with np.load(HERE.parents[2]/r["trajectory"]) as z:o=z["observations"]
    assert not o[0,57:].any()
    p=o[:,57:].astype("float32")
    if r["offline_holdout"]:frozen.append(p)
    else:
        ix=np.unique(np.r_[range(1,min(9,len(p))),rng.integers(1,len(p),32)])
        train.append(p[ix]);ids.append(r["seed"])
X=np.concatenate(train)
fit=LinearSVC(C=.05,max_iter=2000,class_weight="balanced").fit(np.vstack((X,np.zeros((len(train),22)))),np.r_[np.ones(len(X)),np.zeros(len(train))])
vec=fit.coef_[0];vec/=np.linalg.norm(vec)
# Scalar nonzero previous commanded action, measured by the student's existing input.
# Choose a direction maximizing separation from zero at the lowest training quantile.
vecs=np.r_[vec[None],np.eye(22),rng.normal(size=(75,22))]
vecs/=np.linalg.norm(vecs,axis=1,keepdims=True)
i=np.quantile(abs(X@vecs.T),.003,axis=0).argmax()
u=vecs[i]
train_abs=abs(X@u);w=np.concatenate([a[1:]@u for a in frozen]);q=np.concatenate([a[50:]@u for a in frozen])
atomic(HERE/"action-clock-audit.json",dict(train_episodes=len(train),holdout_episodes=len(frozen),late_holdout_frames=len(q),direction=u.tolist(),
    training_abs_lower_quantiles=np.quantile(train_abs,[.0001,.001,.01,.5]).tolist(),
    mature_frames_at_1e_5=int((abs(q)<.00001).sum()),mature_frames_at_5e_5=int((abs(q)<.00005).sum()),
    heldout_actual_nonpadding_frames_near_zero=int((abs(w)<.00005).sum())))
