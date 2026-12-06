"""Fit a conditional launch duration from paired, whole-episode native rewards."""
import json
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panels import BASE,HERE,STUDY,atomic

torch.set_num_threads(1)
rng=np.random.default_rng(329812)
ck=torch.load(BASE,map_location="cpu",weights_only=True)
model=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval().requires_grad_(False)
model.load_state_dict(ck["actor"])
ids,clockrow=json.loads((STUDY/"native_rl/routed.json").read_text())["lanes"][:2]
counter=[]
for f in sorted((HERE/"train/incumbent").glob("[0-9]*.json")):
    old=json.loads(f.read_text());new=json.loads((HERE/"train/slow-release"/f.name).read_text())
    case=old["initial_conditions"]; heading=case["base_case"]["heading_degrees"]+case["yaw_offset_deg"]
    gd=np.linalg.norm(np.array([7.,0.])-case["robot_xy"])
    g=np.r_[gd*np.cos(np.deg2rad(heading)), -gd*np.sin(np.deg2rad(heading))]
    def reward(r):
        return float(r["success"])+.12*float(r["effective_kick"])-.16*float(r["fall"])
    diff=reward(new)-reward(old)
    target=.90 if diff>.3 else .08 if diff<-.3 else .70 if diff>.03 else .20 if diff<-.03 else .40
    counter.append((g,target,old["seed"],diff))
def smooth(x):
    e=lambda z:np.expm1(min(z,0.))+max(z,0.)
    return (e(x+1)-e(x-1))/2
grid=np.linspace(-6.,1.,500)
xs=np.stack([g/8. for g,_,_,_ in counter]);ys=np.array([grid[np.argmin(abs(np.array([smooth(v) for v in grid])-y))] for _,y,_,_ in counter])
# Mirror-symmetric or fixed heading is not assumed. Four paired outcomes favoring either
# timing carry more weight than a pair in which both policies miss the goal.
fit=Ridge(alpha=.8).fit(xs,ys,sample_weight=[1+3*min(1,abs(d)) for _,_,_,d in counter])
bearing=torch.tensor(fit.coef_/8,dtype=torch.float);intercept=float(fit.intercept_)
bank=json.loads((STUDY/"training-goals.json").read_text())["trajectories"]
a=[];late_out=[];source=[]
for row in bank:
    f=STUDY/row["trajectory"]
    with np.load(f) as z:o=z["observations"];ini=z["initial_history"]
    t=np.unique(np.r_[np.arange(0,48,4),rng.integers(48,len(o),min(24,len(o)-48))])
    h=torch.tensor(np.stack([observation_history(o,int(i),ini) for i in t])).float()
    a.append(model.encoder[:2](h.flatten(1))); source.append((f,t))
    if len(late_out)<12:late_out.append((h,model(h)))
a=torch.cat(a).double();mean=a.mean(0);a-=mean
W=model.encoder[2].weight
cov=a.T@a/len(a);p=torch.linalg.inv(cov+torch.eye(len(mean))*.001)
priority=(W.norm(dim=0)/p.diag().sqrt()).argsort().tolist()
redirect=[i for i in priority if i not in ids][:16]
keep=[i for i in range(len(mean)) if i not in redirect]
mat=torch.linalg.solve(cov[keep][:,keep]+torch.eye(len(keep))*.001,cov[keep][:,redirect]).float()
removed=W[:,redirect].clone();W[:,keep]+=removed@mat.T
model.encoder[2].bias+=removed@(mean[redirect].float()-mean[keep].float()@mat)
W[:,redirect]=0.
err=sum((model(h)-y).square().sum().item() for h,y in late_out)/sum(y.numel() for _,y in late_out)
first=model.encoder[0]
# E(c+1)-E(c-1) tracks visibility of the initial upright pose. When both the
# nominal and delayed sample are mature the signed pair cancels again.
for j,i in enumerate([1,3,5,6]):
    oldlag=(i+1)*4;newlag=round(oldlag*1.55)
    for k,(lag,shift,sign) in enumerate([(newlag,1,1),(newlag,-1,-1),(oldlag,1,-1),(oldlag,-1,1)]):
        neuron=redirect[j*4+k]
        first.weight[neuron]=0
        first.weight[neuron,lag*79+2]=-(2**20)
        first.weight[neuron,9:11]=bearing
        first.bias[neuron]=-(2**20)+intercept+shift
        W[clockrow,neuron]=sign/(2*4)
torch.save({**ck,"actor":model.state_dict()},HERE/"adaptive-release.pt")
receipt=dict(paired_training_episodes=2*len(counter),surplus_units=redirect,calibration_episodes=len(bank),
             compression_action_rmse=err**.5,gate_coefficients=bearing.tolist(),gate_intercept=intercept,
             launch_examples=[dict(seed=s,extra_reward=d,desired_slow_share=float(y),fit_slow_share=float(smooth(fit.predict([g/8.])[0]))) for g,y,s,d in counter])
atomic(HERE/"adaptive-fit.json",receipt);print(receipt,flush=True)
