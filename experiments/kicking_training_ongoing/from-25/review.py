"""Paired private evaluations with the unchanged course playback, geometry, and scoring code."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M,DEFAULT_YAW_JITTER_DEG
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.collect import split_for
from q1_soccer.play import StudentPlayback

ROOT=Path(__file__).resolve().parent
INCUMBENT=ROOT.parent/"kicking-full-goal-20261206/course-submission/actor.pt"
HASH="c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c"
TEACHER="66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e"
PANELS={
    "aim-train":(13_100_000,list(range(6,12))*2,"train"),
    "aim-dev":(13_110_000,list(range(24))+list(range(6,12)),"validation"),
    "turn-fit":(13_130_000,list(range(6,12))*2+[0,3,12,15,18,21],"train"),
    "qualify":(13_180_000,list(range(24))+list(range(6,12)),"validation"),
    "focus":(13_200_000,list(range(6,12))*4,"test"),
    "course-mix":(13_210_000,[i%24 for i in range(40)],"test"),
}

def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)

def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def starts(panel):
    base,layouts,split=PANELS[panel]
    result=[]
    for i,layout in enumerate(layouts):
        seed=base+i*100
        while split_for(seed,TEACHER)!=split:seed+=1
        rng=np.random.default_rng(seed)
        angle=rng.uniform(0,math.tau); r=DEFAULT_POSITION_JITTER_M*math.sqrt(float(rng.random()))
        row=dict(seed=seed,case_id="private",position_offset_xy_m=[r*math.cos(angle),r*math.sin(angle)],
                 yaw_offset_deg=float(rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG)))
        result.append((layout,row))
    assert len({s["seed"] for _,s in result})==len(result)
    return result

def counts(rows):
    return dict(n=len(rows),goals=sum(r["success"] for r in rows),contacts=sum(r["first_touch_s"] is not None for r in rows),
                effective=sum(r["effective_kick"] for r in rows),falls=sum(r["fall"] for r in rows),
                outs=sum(r["out_of_bounds"] for r in rows),timeouts=sum(r["timeout"] for r in rows),
                score=sum(10*r["success"]+5*r["progress"] for r in rows)/len(rows))

def evaluate(panel,tag,ckpt):
    torch.set_num_threads(1)
    case_list=fixed_cases()
    d=ROOT/"review"/panel/tag;d.mkdir(exist_ok=True,parents=True)
    ckpt=Path(ckpt).resolve()
    identity=dict(actor=tag,sha256=digest(ckpt),panel=panel,starts=starts(panel))
    if ckpt==INCUMBENT: assert identity["sha256"]==HASH
    if (d/"identity.json").exists():
        assert json.loads((d/"identity.json").read_text())==json.loads(json.dumps(identity))
    dump(d/"identity.json",identity)
    missing=[(layout,st) for layout,st in identity["starts"] if not (d/f"{st['seed']}.json").exists()]
    if missing:
        player=StudentPlayback(ckpt,reset_mode="default").player
        for layout,st in missing:
            row=_kicking_episode(player,case_list[layout],st,duration_s=60.)
            dump(d/f"{st['seed']}.json",dict(layout=layout,**row))
    rows=[json.loads((d/f"{st['seed']}.json").read_text()) for _,st in identity["starts"]]
    summary=counts(rows)
    summary["by_distance"]={str(dist):counts([r for r in rows if r["initial_conditions"]["base_case"]["distance"]==dist])
                            for dist in sorted({r["initial_conditions"]["base_case"]["distance"] for r in rows})}
    dump(d/"summary.json",summary)
    print(panel,tag,{k:v for k,v in summary.items() if k!="by_distance"},flush=True)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=PANELS);p.add_argument("tag");p.add_argument("checkpoint",type=Path)
    a=p.parse_args();evaluate(a.panel,a.tag,a.checkpoint)
