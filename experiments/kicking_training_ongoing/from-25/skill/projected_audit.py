"""Check that the standard Actor's latent correction implements the fitted camera rule."""
import json
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panels import HERE,STUDY,BASE,atomic

torch.set_num_threads(1)
r=json.loads((HERE/"goal-projected-fit.json").read_text());q=r["parameters"]
model=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval().requires_grad_(False)
models=[]
for path in (BASE,HERE/"goal-projected.pt"):
    import copy
    x=copy.deepcopy(model);x.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["actor"]);models.append(x)
cz=json.loads((STUDY/"native_rl/routed.json").read_text())["lanes"][2]
files=json.loads((STUDY/"native_rl/strike-data.json").read_text())
rows=[HERE.parents[2]/x["trajectory"] for x in files if x["offline_holdout"]][:60]
out=[]
for path in rows:
    with np.load(path) as z:o=z["observations"];ini=z["initial_history"]
    t=np.r_[np.arange(0,52,2),np.linspace(55,len(o)-1,9,dtype=int)]
    h=torch.tensor(np.stack([observation_history(o,int(i),ini) for i in t])).float()
    true=models[1].encode_history(h) if hasattr(models[1],"encode_history") else models[1].encoder(h.flatten(1))
    base=models[0].encoder(h.flatten(1));actual=(true-base)[:,cz]
    def smooth(x):return .5*(F.elu(x+1)-F.elu(x-1))
    def clock(lags):return F.elu(-(2**20)*(1+h[:,lags,2]))
    phase=(clock([12,25,37,43])-clock([8,16,24,28])).mean(1)
    cam=h[:,::2,:][:,:16,6:9];x,y,v=cam.mean(1).T;gx,gy=h[:,0,9:11].T
    neg=smooth(4*(-gy-np.tan(np.pi/6)*gx));pos=smooth(4*(gy-np.tan(np.pi/6)*gx))
    want=torch.zeros_like(phase)
    for deg,S,amp in zip((-60,0,60),(neg,1-neg-pos,pos),r["sector_strengths"]):
        rad=np.deg2rad(deg);k=q["steepness"]
        z=k*(np.cos(rad)*x+np.sin(rad)*y)+q["confidence"]*(1-v)
        g=smooth(z-k*q["lower"]*v)-smooth(z-k*q["upper"]*v)
        R=g+2*(S-1)-q["margin"]
        want+=amp*(F.elu(70*R)-F.elu(70*(R-phase)))/70
    out.extend(torch.stack((actual,want,v,phase),1).tolist())
a,w,v,p=np.array(out).T
err=float(np.max(np.abs(a-w)))
assert err<2e-5,err
atomic(HERE/"projected-compile.json",dict(episodes=len(rows),frames=len(a),native_latent_compile_max_abs=err,
  max_correction_below_three_sights=float(np.abs(a[v<3/16]).max()),
  max_correction_after_launch=float(np.abs(a[p==0]).max()),active_windows=int((a>.01).sum())))
print(err)
