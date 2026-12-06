"""Train waist-yaw feedback for a physically mounted camera on legal observation histories."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from review import INCUMBENT,HASH,digest,dump
OLD=HERE.parents[1]/"kicking-full-goal-20261206"
AUDIT=HERE.parents[1]/"kicking-training-audit-20261205-2216/coverage"
torch.set_num_threads(1)
assert digest(INCUMBENT)==HASH
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
actor=VisionPolicy(cfg).eval()
saved=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
actor.load_state_dict(saved["actor"])
rng=np.random.default_rng(1450)
sources=[OLD/r["trajectory"] for r in json.loads((OLD/"training-goals.json").read_text())["trajectories"]]
sources+=sorted((AUDIT/"diagnostic_failures").glob("*.pt"))
sources+=sorted((HERE.parent/"counterfactual/train").glob("*/baseline-observations.npz"))
X=[];Y=[];I=[];T=[]
for f in sources:
    if f.suffix==".pt":
        d=torch.load(f,weights_only=False,map_location="cpu",mmap=True)
        obs=d["obs"].numpy(); hist=d["initial_history"].numpy();seed=int(f.stem)
    else:
        with np.load(f) as d:
            if "obs" in d:
                obs=d["obs"];hist=np.repeat(obs[:1],50,0);seed=int(f.parent.name)
            else:
                obs=d["observations"];hist=d["initial_history"];seed=int(f.stem)
    times=np.unique(np.r_[np.arange(min(80,len(obs)),step=3),rng.integers(0,len(obs),120)])
    h=torch.from_numpy(np.stack([observation_history(obs,t,hist) for t in times])).float()
    with torch.inference_mode():
        o=h[:,0]
        emb=actor.encoder(h.flatten(1))
        hidden=actor.decoder[:-1](torch.cat((o,emb),1))
        raw=actor.decoder[-1](hidden)
        no_sight=(1.-h[:,:14,8].mean(1))**2
        launched=(h[:,28,35:57].abs().amax(1)>.0003).float()
        # Camera yaw moves with the controllable torso. The goal bearing supplies a fallback during occlusion.
        bearing=torch.atan2(o[:,10],o[:,9])
        physical=bearing.clamp(-.80,.80)/cfg["control"]["action_scale"][13]
        amount=no_sight*launched
        change=amount*(physical-raw[:,13]).clamp(-1.05,1.05)
        target=torch.stack((change,change*(bearing<-.22)),1)
    X.append(hidden.numpy());Y.append(target.numpy());I.extend([seed]*len(times));T.extend(times)
x=np.concatenate(X); y=np.concatenate(Y);ids=np.asarray(I);t=np.asarray(T)
learn=ids%7!=2
weights=np.where(t<28,5.,1.)
reg=Ridge(alpha=3.).fit(x[learn],y[learn],sample_weight=weights[learn])
stats=dict(episodes=len(sources),independent_seeds=len(set(ids[~learn])),train_frames=int(learn.sum()),
           test_frames=int((~learn).sum()),heldout_target_rms=np.sqrt((y[~learn]**2).mean(0)).tolist(),
           heldout_fit_rmse=np.sqrt(((reg.predict(x[~learn])-y[~learn])**2).mean(0)).tolist())
dump(HERE/"fit.json",stats)
for label,i,strength in [("both",0,.75),("right",1,.75),("right-soft",1,.38)]:
    data=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
    data["actor"]["decoder.6.weight"][13]+=strength*torch.from_numpy(reg.coef_[i])
    data["actor"]["decoder.6.bias"][13]+=strength*float(reg.intercept_[i])
    torch.save(data,HERE/f"{label}.pt")
print(stats,flush=True)
