"""Optimize foot placement on whole, independently perturbed episodes of the original instructor simulation."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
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
OUT=HERE/"shot-search"
BASE=HERE/"steering/routed-mixed.pt"
TEACHER="66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e"
ARMS={"incumbent":(0,0),"shorter":(-.24,0),"longer":(.24,0),
      "left":(0,.12),"right":(0,-.12),"long-left":(.24,.12),"long-right":(.24,-.12)}
CASES=fixed_cases()
def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)

def check_start(number,layout,phase):
    seed={"train":4_877_000,"confirmation":9_585_200,"all":9_587_200}[phase]+100*number+layout
    if phase=="train":
        while split_for(seed,TEACHER)!="train": seed+=1
    r=np.random.default_rng(seed)
    angle=r.uniform(0,math.tau); radius=DEFAULT_POSITION_JITTER_M*math.sqrt(r.random())
    return {"seed":seed,"case_id":"private-course-style","position_offset_xy_m":[radius*math.cos(angle),radius*math.sin(angle)],
            "yaw_offset_deg":r.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG)}

def evaluate(task):
    phase,arm=task
    torch.set_num_threads(1)
    folder=OUT/phase/arm;folder.mkdir(exist_ok=True,parents=True)
    path=OUT/(arm+".pt")
    if arm=="incumbent":
        path=BASE
    elif not path.is_file():
        saved=torch.load(BASE,map_location="cpu",weights_only=True)
        a=saved["actor"]; dx,dy=ARMS[arm]
        # An observation from a visible ball is corrected in the Actor's own frame.
        # Normals, simulated sensors and the camera visibility mask keep their physical values.
        for w in (a["encoder.0.weight"].view(-1,50,79),a["decoder.0.weight"][:,:79]):
            w[...,8].add_(dx*w[...,6]+dy*w[...,7])
        torch.save(saved,path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    player=StudentPlayback(path,reset_mode="default").player
    layouts=list(range(24)) if phase=="all" else list(range(6,12))*(2 if phase=="confirmation" else 1)
    rows=[]
    for i,layout in enumerate(layouts):
        st=check_start(i,layout,phase);f=folder/f"{st['seed']}.json"
        if not f.exists():
            row=_kicking_episode(player,CASES[layout],st,duration_s=60.)
            write(f,{**row,"layout":layout})
        rows.append(json.loads(f.read_text()))
    r=dict(n=len(rows),goals=sum(x["success"] for x in rows),contacts=sum(x["first_touch_s"] is not None for x in rows),
           effective=sum(x["effective_kick"] for x in rows),falls=sum(x["fall"] for x in rows))
    write(folder/"summary.json",r)
    print(phase,arm,r,flush=True)
    return r

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    write(OUT/"protocol.json",dict(arms=ARMS,control_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
         procedure="Whole-episode goal ranking on six hash-training starts. Confirm the winner against control on twelve independent 0.8 m starts. Check 24 fresh layouts if confirmed. More goals and at most one extra fall versus control at each stage. No public assessment episodes."))
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        train=dict(zip(ARMS,pool.map(evaluate,[("train",a) for a in ARMS])))
        base=train["incumbent"]
        wins=[a for a,r in train.items() if r["goals"]>base["goals"] and r["falls"]<=base["falls"]+1]
        if not wins:
            write(OUT/"decision.json",dict(status="No training improvement",train=train))
        else:
            best=min(wins,key=lambda a:(-train[a]["goals"],train[a]["falls"],-train[a]["effective"],a))
            result={"train":train,"challenger":best}
            for phase in ("confirmation","all"):
                b,c=list(pool.map(evaluate,[(phase,"incumbent"),(phase,best)]))
                result[phase]={"incumbent":b,best:c}
                if c["goals"]<=b["goals"] or c["falls"]>b["falls"]+1:
                    result["status"]=f"Rejected on {phase} starts"
                    break
            else:
                result["status"]="Passed independent focus and all-layout checks"
            write(OUT/"decision.json", result)
