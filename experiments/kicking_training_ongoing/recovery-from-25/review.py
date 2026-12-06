"""Evaluate a standard Actor on paired private starts and observe acquisition and reapproaches."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M,DEFAULT_YAW_JITTER_DEG
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.collect import split_for
from q1_soccer.play import StudentPlayback

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"protected/actor.pt"
SHA="c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c"
TEACHER="66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e"
PANELS={"common":(16_500_000,list(range(24))+[10,11]*3+[6,7,8,9,22,23],"validation"),
        "confirm":(16_510_000,[i%24 for i in range(40)],"validation"),
        "mixed":(16_600_000,[i%24 for i in range(40)],"test"),"close":(16_610_000,list(range(6,12))*4,"test"),
        "train-integrate":(16_400_000,list(range(24))+[10,11]*2+[8,9],"train")}
def read(p):return json.loads(p.read_text())
def dump(p,v):
    x=p.with_suffix(".tmp");x.write_text(json.dumps(v,indent=2)+"\n");x.replace(p)
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def starts(panel):
    base,layouts,split=PANELS[panel]
    rows=[]
    for i,l in enumerate(layouts):
        seed=base+i*100
        while split_for(seed,TEACHER)!=split:seed+=1
        rng=np.random.default_rng(seed);a=rng.uniform(0,2*math.pi);r=DEFAULT_POSITION_JITTER_M*math.sqrt(rng.random())
        rows.append((l,dict(seed=seed,case_id="private",position_offset_xy_m=[r*math.cos(a),r*math.sin(a)],
                            yaw_offset_deg=rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG))))
    return rows

def observed_episode(p,case,st):
    foot={p.model.body(n).id for n in p.cfg["asset"]["foot_names"]}
    feet=np.isin(p.model.geom_bodyid,list(foot)) & (p.model.geom_contype!=0)
    ball=p.model.geom("soccer_ball").id
    hits=[];speeds=[];sights=[];tilts=[];cross=None
    def physics():
        nonlocal cross
        pos=p.data.qpos[p.ball_addr:p.ball_addr+2]
        if cross is None and pos[0]>7 and abs(pos[1])<1.3:cross=p.data.time
        if p.data.ncon:
            pairs=p.data.contact.geom
            rows=np.flatnonzero((pairs[:,0]==ball)|(pairs[:,1]==ball))
            if any(feet[pairs[i,1] if pairs[i,0]==ball else pairs[i,0]] and p.data.contact.dist[i]<=0 for i in rows):
                hits.append(p.physics_steps)
        if p.physics_steps%10==0:
            speeds.append((p.physics_steps,float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]))))
    def control(o,h,a):
        sights.append(float(o[8]));tilts.append(float(np.degrees(np.arccos(np.clip(-o[2]/p.cfg["normalization"]["gravity"],-1,1)))))
    step=p.step
    def observer(*args,**kwargs):return step(*args,**kwargs,on_control=control,on_physics=physics)
    p.step=observer
    try:r=_kicking_episode(p,case,st,duration_s=60.)
    finally:p.step=step
    dt=p.model.opt.timestep
    assert (not hits and r["first_touch_s"] is None) or (hits and abs(hits[0]*dt-r["first_touch_s"])<1e-8)
    bouts=np.split(np.asarray(hits),np.flatnonzero(np.diff(hits)*dt>=.30)+1) if hits else []
    release=None
    if bouts:
        last=bouts[0][-1]*dt
        release=next((v for t,v in speeds if t*dt+1e-9>=last+.04),None)
    pre=int(math.ceil((r["first_touch_s"] or 60.)/.02))
    retry=bool(len(bouts)>1 and (cross is None or bouts[1][0]*dt<cross))
    lean=max(tilts[max(0,pre-15):pre],default=None) if hits else None
    return dict(**r,bouts=len(bouts),retry_before_crossing=retry,goal_after_retry=bool(retry and r["verified_success"]),
                first_release_speed_m_s=release,weak_first=release is not None and release<1.,
                fall_after_contact=bool(r["fall"] and hits),max_precontact_tilt_deg=lean,
                sighted_first_second=any(sights[:50]),first_sight_s=next((i*.02 for i,v in enumerate(sights) if v>.5),None))
def counts(rows):
    return dict(n=len(rows),goals=sum(r["verified_success"] for r in rows),contacts=sum(r["first_touch_s"] is not None for r in rows),
                falls=sum(r["fall"] for r in rows),postcontact_falls=sum(r["fall_after_contact"] for r in rows),retries=sum(r["retry_before_crossing"] for r in rows),
                goals_after_retry=sum(r["goal_after_retry"] for r in rows),weak=sum(r["weak_first"] for r in rows),
                weak_retry_goals=sum(r["weak_first"] and r["goal_after_retry"] for r in rows),sighted_1s=sum(r["sighted_first_second"] for r in rows),
                score=sum(10*r["verified_success"]+5*r["progress"] for r in rows)/len(rows))
def evaluate(panel,tag,checkpoint):
    torch.set_num_threads(1); assert digest(BASE)==SHA
    path=Path(checkpoint).resolve();sha=digest(path)
    out=ROOT/"review"/panel/tag;out.mkdir(parents=True,exist_ok=True)
    pairs=starts(panel);receipt=dict(panel=panel,tag=tag,sha256=sha,starts=pairs)
    if (out/"identity.json").exists():assert read(out/"identity.json")==json.loads(json.dumps(receipt))
    else:dump(out/"identity.json",receipt)
    missing=[(l,s) for l,s in pairs if not(out/f'{s["seed"]}.json').exists()]
    if missing:
        p=StudentPlayback(path,reset_mode="default").player;cases=fixed_cases()
        for l,s in missing:
            r=observed_episode(p,cases[l],s);dump(out/f'{s["seed"]}.json',dict(layout=l,**r))
    rows=[read(out/f'{s["seed"]}.json') for _,s in pairs]
    groups={k:counts(z) for k,z in {"all":rows,"close_right":[r for r in rows if r["layout"] in (10,11)],
            "far_right":[r for r in rows if r["layout"] in (22,23)],"close":[r for r in rows if 6<=r["layout"]<12]}.items() if z}
    dump(out/"summary.json",groups);print(panel,tag,groups,flush=True);return groups
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("panel");a.add_argument("tag");a.add_argument("actor",type=Path);x=a.parse_args();evaluate(x.panel,x.tag,x.actor)
