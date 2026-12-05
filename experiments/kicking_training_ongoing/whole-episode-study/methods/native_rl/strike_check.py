"""Run paired private course-style starts through the unmodified instructor episode."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent
grader=D.parents[3]/"kicking-course-grader"
sys.path.insert(0,str(grader/"shared/supermimic"));sys.path.insert(0,str(grader/"shared/q1-mujoco"))
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M,DEFAULT_YAW_JITTER_DEG,NOMINAL_SEED_START
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback

torch.set_num_threads(1)
p=argparse.ArgumentParser();p.add_argument("panel",choices=("focus","all"));args=p.parse_args()
assert Path(_kicking_episode.__code__.co_filename).resolve().is_relative_to(grader)
base=9_487_200 if args.panel=="focus" else 9_488_640
layouts=[i for i,c in enumerate(fixed_cases()) if c["distance"]==.8]*2 if args.panel=="focus" else list(range(24))
out=D/f"strike-{args.panel}";out.mkdir(exist_ok=True)
starts=[]
for i,layout in enumerate(layouts):
    seed=base+i
    assert seed not in range(NOMINAL_SEED_START,NOMINAL_SEED_START+40)
    rng=np.random.default_rng(seed)
    ang=rng.uniform(0,math.tau);r=DEFAULT_POSITION_JITTER_M*np.sqrt(rng.random())
    start=dict(seed=seed,case_id="private-course-style",position_offset_xy_m=[r*math.cos(ang),r*math.sin(ang)],yaw_offset_deg=rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG))
    starts.append((layout,start))
(out/"starts.json").write_text(json.dumps(starts,indent=2))
allrows={}
for name,path in [("mixed",D.parent/"steering/routed-mixed.pt"),("strike-local",D/"strike-local.pt")]:
    player=StudentPlayback(path,reset_mode="default").player
    rows=[]
    for layout,st in starts:
        f=out/f"{name}-{st['seed']}.json"
        if f.is_file():r=json.loads(f.read_text())
        else:
            r=_kicking_episode(player,fixed_cases()[layout],st,duration_s=60.)
            r["layout"]=layout;f.write_text(json.dumps(r,indent=2))
        rows.append(r)
    allrows[name]=rows
    print(name,len(rows),sum(x["success"] for x in rows),flush=True)
def summarize(rows): return dict(n=len(rows),goals=sum(r["success"] for r in rows),contacts=sum(r["first_touch_s"] is not None for r in rows),falls=sum(r["fall"] for r in rows),score=sum(10*r["success"]+5*r["progress"] for r in rows)/len(rows))
result={k:summarize(v) for k,v in allrows.items()}
result["new_goals"]=sum((not b["success"]) and a["success"] for b,a in zip(*allrows.values()))
result["lost_goals"]=sum(b["success"] and (not a["success"]) for b,a in zip(*allrows.values()))
(out/"summary.json").write_text(json.dumps(result,indent=2));print(result,flush=True)
