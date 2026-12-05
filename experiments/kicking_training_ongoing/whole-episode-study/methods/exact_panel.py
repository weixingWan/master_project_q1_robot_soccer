"""Run the original grader's episode on independently sampled starts, outside its official 40."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M, DEFAULT_YAW_JITTER_DEG, NOMINAL_SEED_START
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases, place_case
from expert.control import BoundedSoccerPlayer
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import RuntimePolicy, VisionPolicy
from q1_soccer.play import StudentPlayback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
torch.set_num_threads(1)
def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)

def plan(seed):
    rng=np.random.default_rng(seed)
    angle=rng.uniform(0.,2.*math.pi)
    radius=DEFAULT_POSITION_JITTER_M*math.sqrt(float(rng.random()))
    return dict(seed=seed, case_id="private-course-style",
                position_offset_xy_m=[radius*math.cos(angle),radius*math.sin(angle)],
                yaw_offset_deg=float(rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG)))

p=argparse.ArgumentParser()
p.add_argument("actors", nargs="+", help="teacher or standard .pt paths")
p.add_argument("--base", type=int, default=9_333_600)
p.add_argument("--count", type=int, default=24)
p.add_argument("--audit-reset",action="store_true")
args=p.parse_args()
assert args.base%40==0 and set(range(args.base,args.base+args.count)).isdisjoint(range(NOMINAL_SEED_START,NOMINAL_SEED_START+40))
cases=fixed_cases()
folder=HERE/"exact-native"/f"{args.base}-{args.count}"
folder.mkdir(parents=True,exist_ok=True)
seeds=list(range(args.base,args.base+args.count))
rows=[dict(**plan(s), layout=((s-args.base)%40)%len(cases)) for s in seeds]
write(folder/"starts.json",rows)
for arg in args.actors:
    if arg=="teacher":
        ck=ROOT/"shared/supermimic/expert/checkpoints/model_17800.pth"
        cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
        actor=VisionPolicy(cfg,ck).eval()
        player=BoundedSoccerPlayer(seed=42,reset_mode="default",policy=RuntimePolicy(actor))
        tag="teacher"
    else:
        ck=Path(arg).resolve()
        player=StudentPlayback(ck,reset_mode="default").player
        tag=ck.parent.name+"-"+ck.stem
    with ck.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    dst=folder/tag
    dst.mkdir(exist_ok=True)
    identity=dst/"identity.json"
    if identity.exists():
        assert json.loads(identity.read_text())["sha256"]==digest
    write(identity,dict(name=tag,sha256=digest,checkpoint=str(ck),grader_episode_source=_kicking_episode.__code__.co_filename))
    if arg=="teacher" and args.audit_reset:
        old=BoundedSoccerPlayer(seed=0,reset_mode="default",training_spawns=False,policy=RuntimePolicy(actor))
        checks=[]
        for row in rows:
            case={**cases[row["layout"]],**row}
            for pl in (player,old): place_case(pl,case)
            checks.append(dict(seed=row["seed"],same_qpos=np.array_equal(player.data.qpos,old.data.qpos),
                    same_qvel=np.array_equal(player.data.qvel,old.data.qvel),
                    grader_delay=int(player.ball_delay),training_delay=int(old.ball_delay),
                    same_rng_state=bool(player.rng.bit_generator.state==old.rng.bit_generator.state)))
        write(folder/"reset-audit.json",checks)
        del old
    results=[]
    for row in rows:
        target=dst/f"{row['seed']}.json"
        if not target.exists():
            outcome=_kicking_episode(player,cases[row["layout"]],row,duration_s=60.)
            write(target,{**outcome,"layout":row["layout"]})
        results.append(json.loads(target.read_text()))
    report=dict(n=len(results),goals=sum(r["success"] for r in results),contacts=sum(r["first_touch_s"] is not None for r in results),
                falls=sum(r["fall"] for r in results),effective=sum(r["effective_kick"] for r in results),
                score=(10*sum(r["success"] for r in results)+5*sum(r["progress"] for r in results))/len(results))
    write(dst/"summary.json",report)
    print(tag,report,flush=True)
