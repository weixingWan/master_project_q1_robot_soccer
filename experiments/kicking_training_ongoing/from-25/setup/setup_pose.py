"""Fit a transient physical preparation pose with the frozen Actor's existing causal launch signal."""
import json
import math
from pathlib import Path
import sys
import mujoco
import numpy as np
import torch
import yaml
from expert.runtime import ROOT as EXPERT

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from review import INCUMBENT,HASH,digest,dump
torch.set_num_threads(1)
assert digest(INCUMBENT)==HASH
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
model=mujoco.MjModel.from_xml_path(str(EXPERT/cfg["asset"]["mujoco_file"]))
joints=model.actuator_trnid[:12,0]
qidx=model.jnt_qposadr[joints]
vidx=model.jnt_dofadr[joints]
feet=[model.body(n).id for n in cfg["asset"]["foot_names"]]
clock=json.loads((HERE.parents[1]/"kicking-full-goal-20261206/native_rl/routed.json").read_text())["lanes"][-1]
scales=np.array(cfg["control"]["action_scale"][:12])
def pose(dx,dz,tilt,stagger):
    d=mujoco.MjData(model)
    q0=np.array([cfg["init_state"]["default_joint_angles"].get(model.actuator(i).name,0.) for i in range(12)])
    d.qpos[qidx]=q0
    mujoco.mj_forward(model,d)
    targets=d.xpos[feet].copy()
    targets[:,0]+=[stagger,-stagger]
    r0=d.xmat[feet].copy().reshape(2,3,3)
    d.qpos[0]+=dx;d.qpos[2]+=dz
    theta=math.radians(tilt)
    d.qpos[3:7]=[math.cos(theta/2),0.,math.sin(theta/2),0.]
    for _ in range(30):
        mujoco.mj_forward(model,d)
        for leg,f in enumerate(feet):
            j=slice(6*leg,6*leg+6)
            jp=np.zeros((3,model.nv));jr=np.zeros_like(jp)
            mujoco.mj_jacBody(model,d,jp,jr,f)
            r=d.xmat[f].reshape(3,3)
            rot=.5*sum(np.cross(r[:,k],r0[leg,:,k]) for k in range(3))
            err=np.r_[targets[leg]-d.xpos[f],.35*rot]
            jac=np.vstack((jp[:,vidx[j]],.35*jr[:,vidx[j]]))
            dq=np.linalg.solve(jac.T@jac+.00015*np.eye(6),jac.T@err)
            d.qpos[qidx[j]]=np.clip(d.qpos[qidx[j]]+np.clip(dq,-.08,.08),*model.jnt_range[joints[j]].T)
    mujoco.mj_forward(model,d)
    return (d.qpos[qidx]-q0)/scales,np.linalg.norm(targets-d.xpos[feet],axis=1).tolist()
configs={"make-space":(-.055,-.025,0.,0.),"look-down":(0.,-.020,14.,0.),
         "space-and-look":(-.065,-.03,12.,0.),"left-ready":(-.035,-.025,8.,.055),
         "right-ready":(-.035,-.025,8.,-.055)}
stats={}
# Two existing nonlinear outputs are g and exp(-4g)-1, with g declining as the launch completes.
grid=np.linspace(0,1,1001);den=1-math.exp(-4);normal=max((1-np.exp(-4*grid))/den-grid)
for name,params in configs.items():
    delta,err=pose(*params)
    saved=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
    w=saved["actor"]["decoder.6.weight"]
    offset=torch.tensor(delta,dtype=w.dtype)
    w[:12,clock[0]]-=offset/normal
    w[:12,clock[1]]-=offset/(den*normal)
    torch.save(saved,HERE/f"{name}.pt")
    stats[name]=dict(requested_pelvis_x_z_pitch_stagger=params,foot_position_residual_m=err,
                     max_joint_offset_rad=float(max(abs(delta*scales))))
dump(HERE/"targets.json",stats)
