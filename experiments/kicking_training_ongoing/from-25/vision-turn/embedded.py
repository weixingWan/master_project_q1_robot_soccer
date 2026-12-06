"""Distill the camera-seeking reflex into a narrow, sensor-driven path inside the course network."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import INCUMBENT,HASH,digest,dump
sys.path.insert(0,str(D.parent/"contact"))
from gaze_policy import waist_delta
PREV=D.parents[1]/"kicking-full-goal-20261206"
torch.manual_seed(8422);torch.set_num_threads(1)
assert digest(INCUMBENT)==HASH
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
base=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
pol=VisionPolicy(cfg).eval().requires_grad_(False)
pol.load_state_dict(base["actor"])
clock=json.loads((PREV/"native_rl/routed.json").read_text())["lanes"]
files=[PREV/r["trajectory"] for r in json.loads((PREV/"training-goals.json").read_text())["trajectories"]][::2]
files+=sorted((D.parent/"counterfactual/train").glob("*/baseline-observations.npz"))
files+=sorted((D.parents[1]/"kicking-training-audit-20261205-2216/coverage/diagnostic_failures").glob("*.pt"))[::3]
rng=np.random.default_rng(190)
selected_inputs=[5,8,9,10,11,12,26,48,70]
parts=[[] for _ in range(9)]
for f in files:
    if f.suffix==".pt":
        ep=torch.load(f,weights_only=False,mmap=True,map_location="cpu")
        obs=ep["obs"].numpy();hist=ep["initial_history"].numpy();seed=int(f.stem)
    else:
        with np.load(f) as ep:
            if "obs" in ep:
                obs=ep["obs"];hist=np.repeat(obs[:1],50,0);seed=int(f.parent.name)
            else:
                obs=ep["observations"];hist=ep["initial_history"];seed=int(f.stem)
    times=np.unique(np.r_[np.arange(min(90,len(obs)),step=4),rng.integers(len(obs),size=55)])
    h=torch.from_numpy(np.stack([observation_history(obs,int(t),hist) for t in times]))
    with torch.inference_mode():
        h0=pol.encoder[:2](h.flatten(1));h1=pol.encoder[2:4](h0);z=pol.encoder[4](h1)
        d0=pol.decoder[:2](torch.cat((h[:,0],z),1));d1=pol.decoder[2:4](d0);d2=pol.decoder[4:6](d1)
        y=waist_delta(h[:,0],h,pol.decoder[6](d2))
        # The new encoder channel carries the real recent camera dropout fraction.
        inp=torch.cat((h[:,0,selected_inputs],(1-h[:,:14,8].mean(1,keepdim=True)),z[:,clock[2]:clock[2]+1]),1)
    for dst,v in zip(parts,[h0,h1,z,d0,d1,d2,inp,y[:,None],torch.full((len(y),),seed)]):dst.append(v)
h0,h1,z,d0,d1,d2,inputs,labels,ids=[torch.cat(v) for v in parts]
del parts
train=ids%8!=1
assert train.any() and (~train).any()

def reserve(orig,W,b,n,protected):
    v=orig[train].double();mean=v.mean(0);v-=mean
    cov=v.T@v/len(v)
    inv=torch.linalg.inv(cov+.0007*torch.eye(len(mean)))
    rank=(W.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
    drop=[k for k in rank if k not in protected][:n]
    keep=[k for k in range(orig.shape[1]) if k not in drop]
    C=torch.linalg.solve(cov[keep][:,keep]+.00015*torch.eye(len(keep)),cov[keep][:,drop]).float()
    offset=mean[drop].float()-mean[keep].float()@C
    old=W[:,drop].clone()
    W[:,keep]+=old@C.T;b+=old@offset;W[:,drop]=0
    return drop

E,A=pol.encoder,pol.decoder
width=8
ea=reserve(h0,E[2].weight,E[2].bias,1,clock[0])[0]
eb=reserve(h1,E[4].weight,E[4].bias,1,[clock[1]])[0]
ez=reserve(z,A[0].weight[:,79:],A[0].bias,1,[clock[2]])[0]
da=reserve(d0,A[2].weight,A[2].bias,width,[clock[3]])
db=reserve(d1,A[4].weight,A[4].bias,width,[clock[4]])
dc=reserve(d2,A[6].weight,A[6].bias,width,clock[5])
for layer,row,prev in [(E[0],ea,None),(E[2],eb,ea),(E[4],ez,eb)]:
    layer.weight[row]=0.;layer.bias[row]=0.
    if prev is None:
        layer.weight[row,torch.arange(14)*79+8]=-1/14;layer.bias[row]=1.
    else:layer.weight[row,prev]=1.
mean=inputs[train].mean(0);scale=inputs[train].std(0).clamp_min(.05)
x=(inputs-mean)/scale
small=nn.Sequential(nn.Linear(x.shape[1],width),nn.ELU(),nn.Linear(width,width),nn.ELU(),
                    nn.Linear(width,width),nn.ELU(),nn.Linear(width,1,bias=False))
opt=torch.optim.Adam(small.parameters(),lr=.003)
active=(labels[:,0].abs()>.05)&train
regular=train.nonzero().flatten();positive=active.nonzero().flatten()
for _ in range(2600):
    idx=torch.cat((regular[torch.randint(len(regular),(160,))],positive[torch.randint(len(positive),(64,))]))
    loss=(small(x[idx])-labels[idx]).square().mean()
    opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():
    F=small[0];layer=A[0]
    layer.weight[da]=0
    cols=selected_inputs+[79+ez,79+clock[2]]
    layer.weight[torch.tensor(da)[:,None],torch.tensor(cols)]=F.weight/scale
    layer.bias[da]=F.bias-(F.weight/scale)@mean
    for layer,rows,cols,F in [(A[2],db,da,small[2]),(A[4],dc,db,small[4])]:
        layer.weight[rows]=0
        layer.weight[torch.tensor(rows)[:,None],torch.tensor(cols)]=F.weight
        layer.bias[rows]=F.bias
    A[6].weight[13,dc]=small[6].weight[0]
    err=small(x[~train])-labels[~train]
    obj=dict(episodes=len(files),samples=len(labels),held_out_seeds=len(set(ids[~train].tolist())),
             held_out_waist_rmse=float(err.square().mean().sqrt()),held_out_target_rms=float(labels[~train].square().mean().sqrt()),
             inserted_hidden_channels=[ea,eb,ez,da,db,dc])
    # Verify the final exported network on complete natural windows, including startup and late gait.
    base_pol=VisionPolicy(cfg).eval().requires_grad_(False);base_pol.load_state_dict(base["actor"])
    op=[];orig=[];teacher=[]
    for path in files[:30]:
        with np.load(path) as ep:obs=ep["observations"];hist=ep["initial_history"]
        times=np.unique(np.r_[np.arange(min(40,len(obs)),step=4),np.linspace(0,len(obs)-1,25,dtype=int)])
        h=torch.from_numpy(np.stack([observation_history(obs,int(t),hist) for t in times]))
        before=base_pol(h);after=pol(h)
        op.append(after-before);orig.append(before);teacher.append(waist_delta(h[:,0],h,before))
    delta=torch.cat(op);ref=torch.cat(teacher)
    obj.update(nonwaist_rms=float(torch.cat((delta[:,:13],delta[:,14:]),1).square().mean().sqrt()),
               action_waist_rms=float((delta[:,13]-ref).square().mean().sqrt()))
    base["actor"]=pol.state_dict();torch.save(base,D/"embedded.pt");dump(D/"embedded-fit.json",obj);print(obj)
