"""Read physical trajectories without altering the instructor's episode or its random stream."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M, DEFAULT_YAW_JITTER_DEG
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback

HERE=Path(__file__).resolve().parent
MODEL=HERE.parents[1]/"kicking-full-goal-20261206/course-submission/actor.pt"
EXPECTED="c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c"

def plan(seed):
    rand=np.random.default_rng(seed)
    a=rand.uniform(0,math.tau); r=DEFAULT_POSITION_JITTER_M*math.sqrt(rand.random())
    return dict(seed=seed,case_id="private-course-style",position_offset_xy_m=[r*math.cos(a),r*math.sin(a)],
                yaw_offset_deg=rand.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG))

def save_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)

def trace(player,layout,st):
    ball=player.model.geom("soccer_ball").id
    feet=[player.model.body(name).id for name in player.cfg["asset"]["foot_names"]]
    root=player.model.body(player.cfg["asset"]["base_name"]).id
    body={
        i:int(player.model.geom_bodyid[i]) for i in range(player.model.ngeom)
    }
    frames=[]; hits=[]; observed=[]
    def capture_control(obs,hist,raw):
        # These are the tensors already provided to the deployed Actor.
        observed.append(obs.copy())
    def capture_physics():
        d=player.data; t=player.physics_steps; pairs=d.contact.geom
        for idx in np.flatnonzero((pairs[:,0]==ball)|(pairs[:,1]==ball)):
            c=d.contact[int(idx)]
            other=int(c.geom[0]) if c.geom[1]==ball else int(c.geom[1])
            if c.dist>0 or body[other]==0: continue
            hits.append([t,body[other],*(d.qpos[player.ball_addr:player.ball_addr+3]),*(d.qvel[player.ball_vel_addr:player.ball_vel_addr+3]),*c.pos])
        if t==1 or t%10==0:
            # World positions, orientations, translational ball velocity, no derived simulation writes.
            frames.append(np.concatenate(([t],d.qpos[player.ball_addr:player.ball_addr+3],
                  d.qvel[player.ball_vel_addr:player.ball_vel_addr+3],d.xpos[root],d.xmat[root].reshape(3,3)[:,0],
                  d.xpos[feet].flatten(),d.xmat[feet].reshape(2,3,3)[:,:,0].flatten())))
    original=player.step
    def step(*args,**kwargs):
        return original(*args,**kwargs,on_control=capture_control,on_physics=capture_physics)
    player.step=step
    try:
        outcome=_kicking_episode(player,fixed_cases()[layout],st,duration_s=60.)
    finally:
        player.step=original
    names={int(i):player.model.body(int(i)).name for i in np.unique([r[1] for r in hits])}
    true_first=min((r[0]*player.model.opt.timestep for r in hits if r[1] in feet),default=None)
    assert true_first==outcome["first_touch_s"], (true_first,outcome["first_touch_s"])
    arrays=dict(frames=np.asarray(frames,dtype=np.float64),contacts=np.asarray(hits,dtype=np.float64).reshape(-1,11),
                observations=np.asarray(observed,dtype=np.float32))
    return arrays,dict(**outcome,layout=layout,foot_body_ids=feet,body_names=names,ball_delay=int(player.ball_delay))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--offset",type=int,default=0);p.add_argument("--count",type=int,default=36)
    args=p.parse_args()
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==EXPECTED
    torch.set_num_threads(1)
    player=StudentPlayback(MODEL,reset_mode="default").player
    tasks=[(.8,i) for i in range(args.offset,args.offset+args.count)]
    if args.offset==0: tasks += [(1.5,i) for i in range(12)]
    write_dir=HERE/"episodes"
    for distance,i in tasks:
        layout=(6 if distance==.8 else 12)+i%6
        st=plan(11_470_000+i)
        stem=f"{distance:.1f}-{st['seed']}"
        report=write_dir/(stem+".json")
        if report.exists():continue
        arrays,out=trace(player,layout,st)
        if i in (0,3,7):
            intact=_kicking_episode(player,fixed_cases()[layout],st,duration_s=60.)
            assert all(intact[k]==out[k] for k in intact)
            out["all_fields_equal_uninstrumented"]=True
        with (write_dir/(stem+".tmp")).open("wb") as f:
            np.savez_compressed(f,**arrays)
        (write_dir/(stem+".tmp")).replace(write_dir/(stem+".npz"))
        save_json(report,out)
        print(stem,layout,out["terminal_cause"],out["first_touch_s"],flush=True)
