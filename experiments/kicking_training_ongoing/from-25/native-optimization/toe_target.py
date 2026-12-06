"""Fit a leg-selective striking-foot correction from physical geometry on training trajectories."""
from collections import Counter
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from sklearn.linear_model import Ridge
import torch
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from check import HERE,PARENT,PREV

ROOT=HERE.parents[2]
OLD=ROOT/"logs/kicking-training-audit-20261205-2216"
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
frozen=torch.load(PARENT,map_location="cpu",weights_only=True)
pol=VisionPolicy(cfg).eval().requires_grad_(False)
pol.load_state_dict(frozen["actor"])
torch.set_num_threads(1)
parser=argparse.ArgumentParser()
parser.add_argument("--square-only",action="store_true")
args=parser.parse_args()
model=mujoco.MjModel.from_xml_path(str(EXPERT/cfg["asset"]["mujoco_file"]))
data=mujoco.MjData(model)
feet=[model.body(n).id for n in cfg["asset"]["foot_names"]]
scale=np.array(cfg["control"]["action_scale"])
dofs=[model.joint(n).dofadr[0] for n in cfg["asset"]["dof_names"]]
toe=np.mean(cfg["asset"]["foot_collision_bounds"],axis=0)
toe[0]=cfg["asset"]["foot_collision_bounds"][1][0]

def at_contact(q):
    data.qpos[:]=q
    mujoco.mj_kinematics(model,data)
    mujoco.mj_comPos(model,data)
    centers=np.stack([data.xpos[f]+data.xmat[f].reshape(3,3)@toe for f in feet])
    ball=q[29:32]
    side=int(np.linalg.norm(centers-ball,axis=1).argmin())
    pos=centers[side]
    direction=np.array([7.,0.])-ball[:2]
    direction/=np.linalg.norm(direction)
    lateral=np.array([-direction[1],direction[0],0.])
    desired=ball-np.r_[direction*.11,0.]
    # Move the front-center of the foot toward the rear equator of the ball.
    # Two independent axes retain the distinction between centering and elevation.
    J=np.zeros((3,model.nv));rot=np.zeros_like(J)
    mujoco.mj_jac(model,data,J,rot,pos,feet[side])
    js=slice(side*6,(side+1)*6)
    jac=J[:,dofs[js]]
    task=np.stack([lateral@jac,jac[2],np.r_[direction,0.]@jac])
    err=desired-pos
    if args.square_only:
        front=data.xmat[feet[side]].reshape(3,3)[:,0]
        du=np.cross(rot[:,dofs[js]].T,front)
        yaw_jac=(front[0]*du[:,1]-front[1]*du[:,0])/max(.1,np.sum(front[:2]**2))
        yaw=np.arctan2(front[0]*direction[1]-front[1]*direction[0],front[:2]@direction)
        combined=np.vstack([task,.17*yaw_jac])
        # Local pad rotation with the impact point constrained in all three positions.
        target=np.array([[0.,err@lateral],[0.,err[2]],[0.,0.],[.17*np.clip(yaw,-.8,.8),.17*np.clip(yaw,-.8,.8)]])
        dq=np.clip(combined.T@np.linalg.solve(combined@combined.T+.003*np.eye(4),target),-.38,.38)/scale[js,None]
    else:
        constrained=np.linalg.solve(task@task.T+.006*np.eye(3),np.diag([err@lateral,err[2],0.]))
        dq=np.clip((task.T@constrained)[:,:2],-.30,.30)/scale[js,None]
    label=np.zeros((12,2))
    label[js]=dq
    return label.flatten(),side,float(err@lateral),float(err[2])

samples=json.loads((PREV/"native_rl/strike-data.json").read_text())
paths=[(ROOT/r["trajectory"],r["layout"],r["seed"]) for r in samples]
paths.extend((PREV/r["trajectory"],r["layout"],r["seed"]) for r in json.loads((PREV/"training-goals.json").read_text())["trajectories"])
paths.extend((f,(int(f.stem)%40)%24,int(f.stem)) for f in (OLD/"coverage/diagnostic_failures").glob("*.pt"))
xs=[];ys=[];weights=[];holds=[];phases=[];groups=Counter();current=[]
for f,layout,seed in paths:
    if f.suffix==".npz":
        m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f) as a:obs,initial,q=a["observations"],a["initial_history"],a["qpos"]
    else:
        e=torch.load(f,mmap=True,weights_only=False,map_location="cpu");m=e["meta"]
        st=e["states"].numpy();q=np.concatenate((st[:,:29],st[:,79:86]),axis=1)
        obs=e["obs"].numpy();initial=e["initial_history"].numpy()
    assert m["split"]=="train"
    t0=int(m["first_touch_s"]/.02) if m["first_touch_s"] is not None else -100
    t0=min(t0,len(obs)-1)
    active=6<=layout<12 and t0>=1
    tick=np.unique(np.r_[np.arange(0,min(30,len(obs)),4),np.linspace(0,len(obs)-1,min(32,len(obs)),dtype=int),
                        np.arange(max(0,t0-23),min(len(obs),t0+8),2)])
    h=torch.from_numpy(np.stack([observation_history(obs,int(i),initial) for i in tick])).float()
    hidden=pol.decoder[:-1](torch.cat((h[:,0],pol.encoder(h.flatten(1))),dim=1)).numpy()
    y=np.zeros((len(tick),24))
    ph=active&(tick>=19)&(tick>=t0-22)&(tick<=t0+3)
    if ph.any():
        targ,side,lat,up=at_contact(q[t0])
        envelope=np.clip(1-np.abs(tick-t0+6)/18,0,1)
        y[ph]=envelope[ph,None]*targ
        groups[(side,m["verified_success"])]+=1;current.append((lat,up))
    xs.append(hidden);ys.append(y);weights.append(np.where(ph,5.,1.));holds.append(np.full(len(tick),seed%7==0));phases.append(ph)
X,Y,W,H,A=map(np.concatenate,(xs,ys,weights,holds,phases))
reg=Ridge(alpha=15.).fit(X[~H],Y[~H],sample_weight=W[~H])
pred=reg.predict(X)
coef=np.concatenate((reg.coef_,reg.intercept_[:,None]),axis=1).reshape(12,2,-1)
if args.square_only:
    specs={"square-left":(1,0,1,0),"square-both":(1,1,1,0),"square-centered":(1,1,0,1)}
else:
    specs={"toe-left":(1,0,1,1),"toe-right":(0,1,1,1),"toe-both":(1,1,1,1),"toe-lateral":(1,1,1,0),"toe-height":(1,1,0,1)}
for name,(L,R,lateral,height) in specs.items():
    # Inverse-kinematics prediction is expressed in the Actor's normalized command units.
    delta=(coef[:,0]*lateral+coef[:,1]*height)*np.repeat([L,R],6)[:,None]
    a={k:v.clone() for k,v in frozen["actor"].items()}
    a["decoder.6.weight"][:12]+=torch.from_numpy(delta[:,:-1]).float()
    a["decoder.6.bias"][:12]+=torch.from_numpy(delta[:,-1]).float()
    torch.save({**frozen,"actor":a},HERE/(name+".pt"))
summary=dict(episodes=len(paths),contacting_foot_and_goal={str(k):v for k,v in groups.items()},
    lateral_and_vertical_mean_abs_error_m=np.mean(np.abs(current),axis=0).tolist(),
    target_rms_near=float(np.mean(Y[H&A]**2)**.5),heldout_fit_rms_near=float(np.mean((Y[H&A]-pred[H&A])**2)**.5),
    offphase_output_rms=float(np.mean(pred[H&~A]**2)**.5),arms=specs)
(HERE/("square-fit.json" if args.square_only else "toe-fit.json")).write_text(json.dumps(summary,indent=2))
print(summary)
