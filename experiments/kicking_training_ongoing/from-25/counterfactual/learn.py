"""Fit portable swing corrections from successful alternatives to the incumbent's own missed shots."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import INCUMBENT,HASH,digest,dump
torch.set_num_threads(1)
p=argparse.ArgumentParser();p.add_argument("limit",type=int);args=p.parse_args()
out=D/f"fit-{args.limit}";out.mkdir(exist_ok=True)
assert digest(INCUMBENT)==HASH
actor=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval()
base=torch.load(INCUMBENT,weights_only=True,map_location="cpu")
actor.load_state_dict(base["actor"])
rng=np.random.default_rng(4823)
x=[];mid=[];ys=[];weight=[];groups=[];positive=[]
@torch.inference_mode()
def add(obs,times,y,w,group,pos):
    h0=np.repeat(obs[:1],50,axis=0)
    h=torch.from_numpy(np.stack([observation_history(obs,int(t),h0) for t in times]))
    first=actor.encoder(h.flatten(1))
    preceding=actor.decoder[:4](torch.cat((h[:,0],first),1))
    hidden=actor.decoder[4:6](preceding)
    mid.append(preceding.numpy())
    x.append(hidden.numpy());ys.append(y);weight.extend(w);groups.extend([group]*len(times));positive.extend(pos)

sources=sorted((D/"train").glob("*/done.json"))[:args.limit]
assert len(sources)==args.limit
rescues=[]
for f in sources:
    record=json.loads(f.read_text());seed=record["seed"]
    with np.load(f.parent/"baseline-observations.npz") as z:obs=z["obs"]
    win=f.parent/"rescued-actions.npz"
    t=np.unique(np.r_[np.arange(min(55,len(obs)),step=4),rng.integers(len(obs),size=90)])
    if win.exists():
        with np.load(win) as z:
            ro=z["obs"];s=z["strength"];delta=z["delta"]
        selected=np.flatnonzero(s>.025); active=selected[selected<len(obs)]
        t=t[(t<selected.min()-2)|(t>selected.max()+2)]
        add(ro,selected,s[selected,None]*delta,np.full(len(selected),4.),seed,[True]*len(selected))
        # Expose the network to both the failing and rescued paths around the proven correction.
        if len(active):add(obs,active,s[active,None]*delta,np.full(len(active),2.),seed,[True]*len(active))
        rescues.append(seed)
    if len(t):add(obs,t,np.zeros((len(t),22),'f'),np.ones(len(t)),seed,[False]*len(t))

# Keep the earlier balance and long-range gait on complete training histories.
prev=D.parents[1]/"kicking-full-goal-20261206"
manifest=json.loads((prev/"training-goals.json").read_text())["trajectories"]
for r in manifest[::2]:
    with np.load(prev/r["trajectory"]) as z:obs=z["observations"]
    t=np.unique(np.r_[np.arange(min(40,len(obs)),step=5),rng.integers(len(obs),size=38)])
    add(obs,t,np.zeros((len(t),22),'f'),np.ones(len(t))*.6,r["seed"],[False]*len(t))
x=np.concatenate(x); y=np.concatenate(ys); w=np.asarray(weight); pos=np.asarray(positive); groups=np.asarray(groups)
assert len(rescues)>=3
mu=np.average(x,weights=w,axis=0);sigma=np.sqrt(np.average((x-mu)**2,weights=w,axis=0)).clip(.025)
xn=((x-mu)/sigma).astype('f')
fit=Ridge(alpha=36.).fit(xn,y,sample_weight=w)
raw=(fit.coef_/sigma).astype('f')
bias=(fit.intercept_-raw@mu).astype('f')
pred=x@raw.T+bias
# Cross-validate by entire rescued starts, keeping both branches of a start together.
cv=[]
for seed in rescues:
    train=groups!=seed
    reg=Ridge(alpha=36.).fit(xn[train],y[train],sample_weight=w[train])
    hold=pos&~train
    cv.append(float(np.sqrt(((reg.predict(xn[hold])-y[hold])**2).mean())))
stats=dict(scanned_starts=len(sources),rescued_training_starts=rescues,positive_frames=int(pos.sum()),anchor_frames=int((~pos).sum()),
           target_rmse=float(np.mean(y[pos]**2)**.5),fit_rmse=float(np.mean((pred[pos]-y[pos])**2)**.5),
           leave_one_rescue_out_rmse=float(np.mean(cv)),off_phase_output_rmse=float(np.mean(pred[~pos]**2)**.5))
dump(out/"fit.json",stats)
for name,strength in [("conservative",.65),("full",1.20)]:
    saved=torch.load(INCUMBENT,weights_only=True,map_location="cpu")
    saved["actor"]["decoder.6.weight"].add_(torch.from_numpy(raw),alpha=strength)
    saved["actor"]["decoder.6.bias"].add_(torch.from_numpy(bias),alpha=strength)
    torch.save(saved,out/f"{name}.pt")
print(stats,flush=True)

# Reserve a few redundant hidden channels for contact-specific corrections. Full-episode
# native tests decide whether errors introduced by compression are acceptable.
u=np.concatenate(mid)
unique_targets=np.stack([np.load(D/"train"/str(s)/"rescued-actions.npz")["delta"] for s in rescues])
clusters=min(4,len(np.unique(unique_targets,axis=0)),len(rescues)//2)
if clusters<1:raise SystemExit
ids=KMeans(n_clusters=clusters,random_state=47,n_init=10).fit_predict(unique_targets)
seed_class=dict(zip(rescues,ids))
neg=~pos
off=x[neg].astype("d")
mean=off.mean(0);off-=mean
cov=off.T@off/len(off); inv=np.linalg.inv(cov+.003*np.eye(cov.shape[0]))
oldw=base["actor"]["decoder.6.weight"].numpy()
rank=np.argsort(np.linalg.norm(oldw,axis=0)/np.sqrt(np.diag(inv)))
reserved=rank[:2*clusters]; stay=np.sort(rank[2*clusters:])
lin=np.linalg.solve(cov[np.ix_(stay,stay)]+.0002*np.eye(len(stay)),cov[np.ix_(stay,reserved)])
offset=mean[reserved]-mean[stay]@lin
state=torch.load(INCUMBENT,weights_only=True,map_location="cpu")
a=state["actor"];outw=a["decoder.6.weight"];outbias=a["decoder.6.bias"]
old=outw[:,reserved].clone()
outw[:,stay]+=old@torch.tensor(lin.T,dtype=old.dtype)
outbias+=old@torch.tensor(offset,dtype=old.dtype)
outw[:,reserved]=0.
oldy=x@oldw.T+base["actor"]["decoder.6.bias"].numpy()
gap=oldy-(x@outw.numpy().T+outbias.numpy())
umean=u.mean(0); usigma=u.std(0).clip(.04)
std=((u-umean)/usigma).astype("f")
gates=[]
for k,(i,j) in enumerate(reserved.reshape(-1,2)):
    labels=np.array([seed_class.get(int(seed),-1)==k for seed in groups])&pos
    labels&=(np.abs(y).max(1)>.08)
    clf=LinearSVC(C=.002,dual="auto",class_weight="balanced",max_iter=3000).fit(std,labels)
    plane=(clf.coef_[0]/usigma)*5
    bias=float(clf.intercept_[0]*5-umean@plane)
    for n,shift in [(i,1.),(j,-1.)]:
        a["decoder.4.weight"][n]=torch.tensor(plane,dtype=outw.dtype)
        a["decoder.4.bias"][n]=bias+shift
    z=torch.tensor(u@plane+bias)
    g=(torch.nn.functional.elu(z+1)-torch.nn.functional.elu(z-1))/2
    gates.append(g.numpy())
G=np.stack(gates,1)
coef=Ridge(alpha=2,fit_intercept=False).fit(G,y+gap,sample_weight=w).coef_.astype("f")
for k,(i,j) in enumerate(reserved.reshape(-1,2)):
    outw[:,i]=torch.from_numpy(coef[:,k])*.5
    outw[:,j]=-outw[:,i]
torch.save(state,out/"selective.pt")
dump(out/"selective-fit.json",dict(gates=clusters,compression_rms=float(np.mean(gap[neg]**2)**.5),
     final_off_phase_rms=float(np.mean(((G@coef.T-gap)[neg])**2)**.5)))
