"""Learn swing-foot and directional-error axes in the existing Actor's final hidden features."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import mujoco
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from check import HERE,PREV,PARENT

torch.set_num_threads(1)
root=HERE.parents[2]
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
policy=VisionPolicy(cfg).eval().requires_grad_(False)
original=torch.load(PARENT,map_location="cpu",weights_only=True)
policy.load_state_dict(original["actor"])
model=mujoco.MjModel.from_xml_path(str(EXPERT/cfg["asset"]["mujoco_file"]))
data=mujoco.MjData(model)
feet=[model.body(n).id for n in cfg["asset"]["foot_names"]]
rows=json.loads((PREV/"native_rl/strike-data.json").read_text())
more=json.loads((PREV/"training-goals.json").read_text())["trajectories"]
cases=[(root/r["trajectory"],r["layout"],r["seed"]) for r in rows]
cases += [(PREV/r["trajectory"],r["layout"],r["seed"]) for r in more]
x=[];y=[];w=[];hold=[];phase=[];band=[];foot_counts=Counter()
for path,layout,seed in cases:
    meta=json.loads(path.with_suffix(".json").read_text())
    assert meta["split"]=="train" and meta["verified_success"]
    with np.load(path,allow_pickle=False) as z:
        obs=z["observations"]; history=z["initial_history"]; q=z["qpos"]
    touch=int(meta["first_touch_s"]/meta["control_dt"])
    t0=min(max(0,touch),len(obs)-1)
    def positions(t):
        data.qpos[:]=q[t]
        mujoco.mj_kinematics(model,data)
        return data.xpos[feet,:2].copy()
    body=positions(t0)
    which=np.linalg.norm(body-q[t0,29:31],axis=1).argmin()
    foot_counts[int(which)]+=1
    physical_vel=(positions(t0)[which]-positions(max(0,t0-4))[which])/.08
    target=np.array([7,0])-q[t0,29:31]
    direction=target/max(np.linalg.norm(target),1e-6)
    fly=physical_vel/max(np.linalg.norm(physical_vel),.15)
    aim=float(np.clip(fly[0]*direction[1]-fly[1]*direction[0],-1.,1.))
    tick=np.unique(np.r_[np.linspace(0,len(obs)-1,40,dtype=int),np.arange(0,min(35,len(obs)),4),
                       np.arange(max(0,t0-25),min(len(obs),t0+9),2)])
    h=torch.tensor(np.stack([observation_history(obs,int(i),history) for i in tick])).float()
    a=policy.decoder[:-1](torch.cat((h[:,0],policy.encoder(h.flatten(1))),dim=1)).numpy()
    on=(tick>=20)&(tick>=t0-24)&(tick<=t0+7)
    envelope=np.maximum(0,1-np.abs((tick-t0+7)/19))*on
    v=np.zeros((len(tick),4))
    v[:,which]=envelope
    # Learn a correction for the foot's travel direction at contact; rear anchor trajectories are zero.
    v[:,which+2]=envelope*aim
    inband=layout in range(6,12)
    scale=np.where(on&inband,3.,1.)
    if not inband:v*=0
    x.append(a);y.append(v);w.append(scale);phase.append(on);band.append(np.full(len(tick),inband))
    hold.append(np.full(len(tick),seed%7==0))
X,Y,W,H,active,b=np.concatenate(x),np.concatenate(y),np.concatenate(w),np.concatenate(hold),np.concatenate(phase),np.concatenate(band)
reg=Ridge(alpha=28.).fit(X[~H],Y[~H],sample_weight=W[~H])
pred=reg.predict(X)
basis=np.concatenate((reg.coef_,reg.intercept_[:,None]),axis=1)
np.save(HERE/"swing-basis.npy",basis)
stats=dict(paths=len(cases),held_frames=int(H.sum()),feet=dict(foot_counts),
    phase_rms_error=float(np.mean((pred[H&b&active]-Y[H&b&active])**2)**.5),
    unconditioned_phase_rms_error=float(np.mean(Y[H&b&active]**2)**.5),
    offband_activation_rms=float(np.mean(pred[H&~b]**2)**.5))
(HERE/"basis.json").write_text(json.dumps(stats,indent=2))
print(stats,flush=True)

def export(name,params):
    # Axes control swing direction, sagittal follow-through, and lateral placement relative to stance.
    aim,stroke,medial=params
    changes=np.zeros((22,4))
    for leg,base in enumerate((0,6)):
        changes[base+2,leg+2]=aim
        changes[base+1,leg+2]=-.45*aim
        changes[base,leg]=-.9*stroke
        changes[base+3,leg]=-.55*stroke
        changes[base+4,leg]=.35*stroke
        sign=1 if leg==0 else -1
        changes[base+1,leg]+=sign*medial
        changes[base+5,leg]-=sign*.50*medial
        changes[13,leg+2]=-.3*aim
    delta=torch.from_numpy(changes@basis).float()
    pol={k:v.clone() for k,v in original["actor"].items()}
    pol["decoder.6.weight"]+=delta[:,:-1];pol["decoder.6.bias"]+=delta[:,-1]
    dest=HERE/f"{name}.pt"
    torch.save({**original,"actor":pol},dest)
    return hashlib.sha256(dest.read_bytes()).hexdigest()

arms={"yaw-pos":(.65,0.,0.),"yaw-neg":(-.65,0.,0.),
      "extend":(0.,.40,0.),"retract":(0.,-.40,0.),
      "lateral-pos":(0.,0.,.32),"lateral-neg":(0.,0.,-.32)}
if __name__=="__main__":
    results={k:dict(coefficients=v,sha256=export(k,v)) for k,v in arms.items()}
    (HERE/"arms.json").write_text(json.dumps(results,indent=2))
