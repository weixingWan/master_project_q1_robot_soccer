"""Native matched-seed evaluation of a plain checkpoint or a reference controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

import torch
import yaml
from expert.collect import atomic_json
from expert.control import BoundedSoccerPlayer
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import RuntimePolicy, VisionPolicy
from q1_soccer.rollout import _episode, PERTURBED_RESET_PROTOCOL
from q1_soccer.stage_selection import stage_counts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from mechanisms import Controller


class Hybrid:
    def __init__(self,teacher,actor,reference_first):
        self.teacher,self.actor,self.reference_first=teacher,actor,reference_first

    def reset(self,unused):
        self.tick=0

    def __call__(self,obs,history):
        t=self.tick
        self.tick+=1
        if (t<30)==self.reference_first:
            return self.teacher(history)*min(1.,max(0.,(t-5.)/25.))
        return self.actor(history)


def initialize(name):
    global player, model
    torch.set_num_threads(1)
    cfg = yaml.safe_load((EXPERT / "configs/Q1.yaml").read_text())
    model = VisionPolicy(cfg, ROOT / "shared/supermimic/expert/checkpoints/model_17800.pth").eval()
    if name in ("reference_first","student_first"):
        student=VisionPolicy(cfg).eval()
        student.load_state_dict(torch.load(HERE/"distill_refined.pt",weights_only=True,map_location="cpu")["actor"])
        model=Hybrid(model,student,name=="reference_first")
        policy=torch.nn.Identity()
    elif name == "settle":
        model = Controller(model, None, {}, {})
        policy = torch.nn.Identity()
    else:
        if name != "teacher":
            model.load_state_dict(torch.load(HERE / f"{name}.pt", weights_only=True, map_location="cpu")["actor"], strict=True)
        policy = RuntimePolicy(model)
    player = BoundedSoccerPlayer(seed=0,reset_mode="default",training_spawns=False,policy=policy)
    if name in ("settle","reference_first","student_first"):
        player.policy = model


def run(args):
    name, seed = args
    path = HERE / "native" / name / f"{seed}.json"
    if path.is_file():
        return json.loads(path.read_text())
    if name in ("settle","reference_first","student_first"):
        model.reset(name)
    row = _episode((seed, None, True, True, PERTURBED_RESET_PROTOCOL), player=player)
    atomic_json(path,row)
    return row


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+")
    p.add_argument("--base",type=int,default=9_273_600)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    assert a.base % 40 == 0
    for name in a.names:
        (HERE / "native" / name).mkdir(parents=True,exist_ok=True)
        seeds=[a.base+40*r+i for r in range(a.repeats) for i in range(24)]
        if a.workers==1:
            initialize(name)
            rows=[run((name,s)) for s in seeds]
        else:
            with ProcessPoolExecutor(a.workers,initializer=initialize,initargs=(name,),mp_context=multiprocessing.get_context("fork")) as pool:
                rows=list(pool.map(run,[(name,s) for s in seeds]))
        counts=stage_counts(rows)
        atomic_json(HERE / "native" / name / f"summary-{a.base}-{len(seeds)}.json",dict(seeds=seeds,counts=counts))
        print(name,counts,flush=True)
