"""Collect successful full episodes visiting pupil feedback states during launch."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import numpy as np
import torch
import yaml
from expert.collect import atomic_json,split_for
from expert.control import BoundedSoccerPlayer
from expert.dataset import validate_arrays
from expert.runtime import ROOT as EXPERT
from q1_soccer.adaptive_train import TEACHER_SHA256
from q1_soccer.models import VisionPolicy
from q1_soccer.rollout import _episode,PERTURBED_RESET_PROTOCOL
from q1_soccer.stage_objective import stage_success

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DST=HERE/"recovery-data"


class MixedRollin:
    def reset(self,seed):
        self.tick=0
        rng=np.random.default_rng(seed)
        self.weight=float(rng.uniform(.20,.95))
        self.stop=int(rng.choice([5,9,14,20,30]))
        self.offset=torch.tensor(rng.normal(size=(1,22)),dtype=torch.float32)*float(rng.uniform(0,.04))

    def __call__(self,obs,hist):
        t=self.tick;self.tick+=1
        alpha=min(1.,max(0.,(t-5.)/25.))
        reference=teacher(hist)*alpha
        if t<self.stop:
            return reference+self.weight*(student(hist)-reference)+self.offset
        return reference


def init():
    global teacher,student,controller,player
    torch.set_num_threads(1)
    cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
    teacher=VisionPolicy(cfg,ROOT/"shared/supermimic/expert/checkpoints/model_17800.pth").eval()
    student=VisionPolicy(cfg).eval()
    student.load_state_dict(torch.load(HERE/"distill_refined.pt",weights_only=True,map_location="cpu")["actor"])
    controller=MixedRollin()
    player=BoundedSoccerPlayer(seed=0,reset_mode="default",training_spawns=False,policy=torch.nn.Identity())
    player.policy=controller


def run(seed):
    meta=DST/f"{seed}.json"
    old_obs=None
    if meta.exists():
        previous=json.loads(meta.read_text())
        if not stage_success(previous,"kick_upright"):return previous
        with np.load(DST/f"{seed}.npz") as stored:
            if "raw_actions" in stored:return previous
            old_obs=stored["observations"]
    controller.reset(seed)
    arrays,row=_episode((seed,None,True,False,PERTURBED_RESET_PROTOCOL),player=player)
    if old_obs is not None:
        assert stage_success(row,"kick_upright") and np.array_equal(old_obs,arrays["observations"]),seed
        for key in ("seed","first_touch_s","termination","steps","duration_s","verified_success","stable_kick","initial_ball_xy_m","initial_robot_xy_m","ball_delay_steps"):
            assert previous[key]==row[key],(seed,key,previous[key],row[key])
    row.update(split="train",training_source="perturbed",collecting_actor="mixed-settle-rollin",student_fraction=controller.weight,rollin_stop=controller.stop)
    if stage_success(row,"kick_upright"):
        validate_arrays(arrays,row)
        tmp=DST/f"{seed}.partial"
        with tmp.open("wb") as f:
            np.savez_compressed(f,**arrays)
        tmp.replace(DST/f"{seed}.npz")
    atomic_json(meta,row)
    return row


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2);p.add_argument("--repeats",type=int,default=4)
    a=p.parse_args()
    DST.mkdir(exist_ok=True)
    seeds=[]
    for repeat in range(a.repeats):
        for layout in range(24):
            seed=6_884_000+repeat*1000+layout
            while split_for(seed,TEACHER_SHA256)!="train":seed+=40
            seeds.append(seed)
    selected=HERE.parent/"training-examples-index.json"
    if selected.is_file():
        priority={r["seed"] for r in json.loads(selected.read_text()) if r["source"]=="portable/recovery-data"}
        seeds.sort(key=lambda s:s not in priority)
    def report(results):
        goals=0
        for i,row in enumerate(results):
            goals+=int(stage_success(row,"kick_upright"))
            if i%12==11:print(i+1,goals,flush=True)
    if a.workers==1:
        init()
        report(map(run,seeds))
    else:
        with ProcessPoolExecutor(a.workers,initializer=init,mp_context=multiprocessing.get_context("fork")) as pool:
            report(pool.map(run,seeds))
