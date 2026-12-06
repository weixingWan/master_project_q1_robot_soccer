"""Evaluate separately frozen policies with the original instructor single-episode function."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M, DEFAULT_YAW_JITTER_DEG
from course_evaluation.runner import _kicking_episode
from expert.collect import split_for
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]/"kicking-full-goal-20261206"
BASE=STUDY/"course-submission/actor.pt"
TEACHER="66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e"
CASES=fixed_cases()
PANELS={"train":(4930000,[6,7,8,9,10,11]*2),"focus":(9710000,[6,7,8,9,10,11]*3),
        "all":(9712000,list(range(24))),"repeat":(9714000,list(range(24)))}

def atomic(path, value):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,indent=2)+"\n")
    temp.replace(path)

def cases(panel):
    start, layouts = PANELS[panel]
    rows=[]
    for i,layout in enumerate(layouts):
        seed=start+i*30
        if panel=="train":
            while split_for(seed,TEACHER)!="train":seed+=1
        r=np.random.default_rng(seed)
        a=r.uniform(0.,2*math.pi); radius=DEFAULT_POSITION_JITTER_M*math.sqrt(r.random())
        rows.append(dict(seed=seed,layout=layout,case_id="private-course-style",
                         position_offset_xy_m=[radius*math.cos(a),radius*math.sin(a)],
                         yaw_offset_deg=float(r.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG))))
    return rows

def counts(rows):
    return dict(episodes=len(rows),goals=sum(r["verified_success"] for r in rows),
                touches=sum(r["first_touch_s"] is not None for r in rows),
                effective=sum(r["effective_kick"] for r in rows),falls=sum(r["fall"] for r in rows),
                outs=sum(r["out_of_bounds"] for r in rows),
                score=sum(10*r["verified_success"]+5*r["progress"] for r in rows)/len(rows))

def evaluate(name,phase):
    file=BASE if name=="incumbent" else HERE/(name+".pt")
    fingerprint=hashlib.sha256(file.read_bytes()).hexdigest()
    player=StudentPlayback(file,reset_mode="default").player
    target=HERE/phase/name
    target.mkdir(exist_ok=True,parents=True)
    seeds=cases(phase)
    rows=[]
    for st in seeds:
        f=target/f"{st['seed']}.json"
        if not f.exists():
            row=_kicking_episode(player,CASES[st["layout"]],st,duration_s=60.)
            atomic(f,{**row,"layout":st["layout"],"checkpoint_sha256":fingerprint})
        out=json.loads(f.read_text()); assert out["checkpoint_sha256"]==fingerprint
        rows.append(out)
    res=counts(rows)
    atomic(target/"summary.json",res)
    print(phase,name,res,flush=True)
    return res

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("panel",choices=PANELS);p.add_argument("arms",nargs="+")
    a=p.parse_args();torch.set_num_threads(1)
    for arm in a.arms:evaluate(arm,a.panel)
