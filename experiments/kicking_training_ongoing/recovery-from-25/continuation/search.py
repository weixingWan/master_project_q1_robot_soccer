"""Learn when a short change to the Actor's settling command rescues a real kick."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch
from course_evaluation.runner import kicking_verified_success
from evaluate_q1 import fixed_cases,has_foot_contact,place_case
from q1_soccer.play import StudentPlayback
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import BASE,SHA,TEACHER,digest,dump,read,split_for
PREV=D.parents[1]/"kicking-from25"
# Onsets and durations relative to the training parent's first foot contact.
ARMS={"approach":(-.34,.36,.30),"brace":(-.24,.45,.48),"retry":(.05,.62,.32),
      "release":(-.20,.32,-.15),"recover":(.22,.80,.49)}
CLOCK=read(D.parents[1]/"kicking-full-goal-20261206/native_rl/routed.json")["lanes"][4]

class Action(torch.nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.net=base.policy
        self.strength=0.
    def forward(self,obs,h):
        if self.strength==0.:return self.base(obs,h)
        net=self.net
        x=torch.cat((obs,net.encoder(h.flatten(1))),dim=1)
        v=net.decoder[:3](x);v[:,CLOCK]+=self.strength
        return net.decoder[3:](v)

def training_cases():
    result=[]
    prior=PREV/"review/timing-train/frozen"
    for f in sorted(prior.glob("[0-9]*.json")):
        m=read(f)
        if m["first_touch_s"] is not None:result.append(m)
    for f in sorted((PREV/"counterfactual/train").glob("*/baseline.json")):
        m=read(f.parent/"baseline.json")
        if m["first_touch_s"] is not None:result.append(m)
    assert all(split_for(m["seed"],TEACHER)=="train" for m in result)
    # Interleave falls and out/timeout states with successful controls, without
    # changing their true reset, controller state, or pre-contact histories.
    return sorted(result,key=lambda r:hashlib.sha256(str(r["seed"]).encode()).digest())

def init(p,m):
    ini=m["initial_conditions"];case=dict(fixed_cases()[m["layout"]])
    case.update(seed=m["seed"],position_offset_xy_m=ini["position_offset_xy_m"],yaw_offset_deg=ini["yaw_offset_deg"]);place_case(p,case)
    initial_distance=np.linalg.norm(p.data.qpos[p.ball_addr:p.ball_addr+2]-[7.,0.])
    return dict(initial=initial_distance,first=None,max_progress=0.,at_touch=0.,post=0.)

def advance(p,stats,feet,ball):
    xy=p.data.qpos[p.ball_addr:p.ball_addr+2]
    pr=stats["initial"]-np.linalg.norm(xy-[7.,0.])
    stats["max_progress"]=max(pr,stats["max_progress"])
    if stats["first"] is None and has_foot_contact(p,feet,ball):stats["first"]=p.physics_steps*p.model.opt.timestep;stats["at_touch"]=pr
    if stats["first"] is not None:stats["post"]=max(stats["post"],pr-stats["at_touch"])

ATTR=("actions","targets","history","ball_history","last_raw_action","physics_steps","control_steps","total_steps","goal_hold_steps","ball_delay","spawn_kind")
def save_state(p):
    return (copy.copy(p.data),copy.deepcopy(p.rng.bit_generator.state),{k:copy.deepcopy(getattr(p,k)) for k in ATTR if hasattr(p,k)})
def restore(p,snap):
    mujoco.mj_copyData(p.data,p.model,snap[0])
    p.rng.bit_generator.state=copy.deepcopy(snap[1])
    for k,v in snap[2].items():
        if isinstance(v,np.ndarray):getattr(p,k)[:]=v
        else:setattr(p,k,v)

def suffix(p,ctrl,stats,feet,ball,m,arm):
    first=m["first_touch_s"];xs=[];ys=[];initial=[]
    def observe(o,h,a):
        if not initial:initial.append(h.copy())
        xs.append(o);ys.append(ctrl.strength)
    dt=p.model.opt.timestep
    cause=None
    while p.physics_steps<round(60./dt):
        if p.physics_steps%p.decimation==0:
            ctrl.strength=0.
            if arm!="parent":
                onset,dur,amp=ARMS[arm];t=(p.physics_steps*dt-first-onset)/dur
                if 0.<t<1.:ctrl.strength=amp*math.sin(math.pi*t)**2
        cause=p.step(auto_reset=False,on_control=observe)
        if cause:break
        advance(p,stats,feet,ball)
    elapsed=p.physics_steps*dt
    success=kicking_verified_success(cause,stats["first"] is not None,stats["post"],stats["first"],elapsed)
    record=dict(cause=cause or "evaluation_horizon",steps=p.physics_steps,first=stats["first"],goal=bool(success),post=stats["post"],max_progress=stats["max_progress"])
    return record,dict(obs=np.stack(xs),initial=initial[0],strength=np.array(ys,dtype=np.float32))
def main():
    pa=argparse.ArgumentParser();pa.add_argument("worker",type=int);pa.add_argument("parts",type=int);args=pa.parse_args()
    torch.set_num_threads(1);assert digest(BASE)==SHA
    p=StudentPlayback(BASE,reset_mode="default").player;ctrl=Action(p.policy);p.policy=ctrl
    feet={g for g,body in enumerate(p.model.geom_bodyid) if body in {p.model.body(n).id for n in p.cfg["asset"]["foot_names"]} and p.model.geom_contype[g]}
    ball=p.model.geom("soccer_ball").id
    for idx,m in enumerate(training_cases()):
        if idx%args.parts!=args.worker:continue
        output=D/"train"/str(m["seed"]);output.mkdir(parents=True,exist_ok=True)
        if (output/"done.json").exists():continue
        ctrl.strength=0.;stats=init(p,m)
        stop=max(0,math.floor((m["first_touch_s"]-.40)/.02))*p.decimation
        while p.physics_steps<stop:
            assert not p.step(auto_reset=False);advance(p,stats,feet,ball)
        assert stats["first"] is None
        snap=save_state(p);records={}
        for arm in ["parent",*ARMS]:
            restore(p,snap)
            record,trace=suffix(p,ctrl,stats.copy(),feet,ball,m,arm)
            records[arm]=record
            if arm=="parent":
                assert record["cause"]==m["terminal_cause"] and record["goal"]==m["verified_success"] and record["steps"]==m["steps"],(m["seed"],record,m)
                assert record["first"]==m["first_touch_s"] and abs(record["post"]-m["post_touch_progress_m"])<1e-7
            if arm=="parent" or record["goal"]:
                np.savez_compressed(output/(arm+".npz"),**trace)
            if arm=="parent" and m["verified_success"]:break
        dump(output/"done.json",dict(seed=m["seed"],layout=m["layout"],snapshot_step=stop,records=records))
        print(idx,m["seed"],m["terminal_cause"],[k for k,v in records.items() if v["goal"]],flush=True)
if __name__=="__main__":main()
