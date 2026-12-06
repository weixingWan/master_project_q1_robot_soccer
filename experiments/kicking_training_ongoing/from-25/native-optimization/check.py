"""Full original-grader episodes for training, fresh focused validation, and transfer."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M, DEFAULT_YAW_JITTER_DEG
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.collect import split_for
from q1_soccer.play import StudentPlayback

HERE=Path(__file__).resolve().parent
PREV=HERE.parents[1]/"kicking-full-goal-20261206"
PARENT=PREV/"course-submission/actor.pt"
TEACHER="66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e"

def starts(panel):
    if panel in ("all","toe-all","square-all"):
        layouts=list(range(24))
    elif panel=="course-dist":
        layouts=list(range(24))+list(range(16))
    else:
        layouts=list(range(6,12))*(2 if panel in ("focus","train2","toe-focus","square-focus") else 1)
    base={"train":12480000,"train2":12483000,"focus":12490000,"all":12492000,"course-dist":12494500,
          "toe-focus":12496500,"toe-all":12497500,"square-focus":12499000,"square-all":12500000}[panel]
    out=[]
    for i,layout in enumerate(layouts):
        seed=base+i*40+layout
        if panel.startswith("train"):
            while split_for(seed,TEACHER)!="train":
                seed+=1
        rng=np.random.default_rng(seed)
        angle=rng.uniform(0,math.tau)
        radius=DEFAULT_POSITION_JITTER_M*math.sqrt(rng.random())
        out.append((layout,dict(seed=seed,case_id="private-native-optimization",
                   position_offset_xy_m=[radius*math.cos(angle),radius*math.sin(angle)],
                   yaw_offset_deg=rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG))))
    return out

def counts(rows):
    return dict(n=len(rows),goals=sum(r["success"] for r in rows),falls=sum(r["fall"] for r in rows),
        contact=sum(r["first_touch_s"] is not None for r in rows),effective=sum(r["effective_kick"] for r in rows),
        score=sum(10*r["success"]+5*r["progress"] for r in rows)/len(rows))

def evaluate(task):
    name,panel=task
    dest=HERE/panel/name
    dest.mkdir(exist_ok=True,parents=True)
    path=PARENT if name=="parent" else HERE/(name+".pt")
    torch.set_num_threads(1)
    scheduler=starts(panel)
    player=None
    rows=[]
    for layout,plan in scheduler:
        f=dest/f"{plan['seed']}.json"
        if not f.exists():
            if player is None:
                player=StudentPlayback(path,reset_mode="default").player
            result=_kicking_episode(player,fixed_cases()[layout],plan,duration_s=60.)
            t=f.with_suffix(".tmp")
            t.write_text(json.dumps({**result,"layout":layout},indent=2))
            t.replace(f)
        rows.append(json.loads(f.read_text()))
    info=counts(rows)
    (dest/"summary.json").write_text(json.dumps(info,indent=2))
    print(name,panel,info,flush=True)
    return info

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("panel")
    parser.add_argument("models",nargs="+")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.workers==1:
        for name in args.models:evaluate((name,args.panel))
    else:
        with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
            list(pool.map(evaluate,[(n,args.panel) for n in args.models]))
