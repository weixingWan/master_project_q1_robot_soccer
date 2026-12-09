"""Collect or evaluate paired course simulations with disjoint start sets."""
import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from approach_student import OPTIONS, UNSTABLE_MOTION, load
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M, DEFAULT_YAW_JITTER_DEG
from course_evaluation.runner import KICKING_DURATION_S, _kicking_episode
from evaluate_q1 import fixed_cases, place_case
from expert.control import BoundedSoccerPlayer

CASES=fixed_cases()

def init():
    global player, original, candidate
    torch.set_num_threads(1)
    player=BoundedSoccerPlayer(seed=42,reset_mode="default",policy=torch.nn.Identity())
    original=load("phase.pt")
    candidate=None

def plan(case, seed):
    rng=np.random.default_rng(seed)
    angle=rng.uniform(0,2*math.pi)
    radius=DEFAULT_POSITION_JITTER_M*math.sqrt(rng.random())
    return dict(seed=seed, case_id=str(case),
                position_offset_xy_m=[radius*math.cos(angle),radius*math.sin(angle)],
                yaw_offset_deg=rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG))

def predict(case, seed):
    start = plan(case,seed)
    place_case(player,dict(CASES[case],**start))
    original.probe_option=None
    original.reset(seed)
    obs=player.observation()
    original.act(dict(observation=obs,history=np.repeat(obs[None],len(player.history),axis=0)))
    return original.chosen_option

def rollout(job):
    global candidate
    case,seed,mode=job
    if mode=="trained" and candidate is None:
        candidate=load("approach.pt")
    selected=candidate if mode=="trained" else original
    selected.reset(seed)
    selected.probe_option=OPTIONS.get(mode)
    initial=[]
    def act(obs,history):
        state=dict(observation=obs[0].numpy(),history=history[0].numpy())
        if selected.frame==0:
            initial.extend(state["observation"][9:13].tolist())
        return torch.from_numpy(selected.act(state)).unsqueeze(0)
    player.policy=act
    r=_kicking_episode(player,CASES[case],plan(case,seed),duration_s=KICKING_DURATION_S)
    return dict(case=case,seed=seed,mode=mode,obs=initial,option=selected.chosen_option,
                goal=r["verified_success"],touch=r["first_touch_s"],fall=r["fall"],
                out=r["out_of_bounds"],progress=r["progress"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("train","hard-check","mixed"))
    args=parser.parse_args()
    init()
    if args.phase in ("train","hard-check"):
        count=14 if args.phase=="train" else 12
        seed_base=10121000 if args.phase=="train" else 10131000
        selected=[]
        for i in range(1000):
            seed=seed_base+24*i+18
            if predict(18,seed)[1]==UNSTABLE_MOTION:
                selected.append((18,seed))
                if len(selected)==count: break
        assert len(selected)==count
        modes=("fitted",*OPTIONS) if args.phase=="train" else ("fitted","trained")
    else:
        selected=[(case,10141000+case+24*r) for r in range(2) for case in range(24)]
        modes=("fitted","trained")
    jobs=[(*item,mode) for item in selected for mode in modes]
    with Path(args.phase+".jsonl").open("x") as out, mp.get_context("fork").Pool(2,initializer=init) as pool:
        for index,row in enumerate(pool.imap_unordered(rollout,jobs),1):
            if args.phase in ("train","hard-check") and row["mode"]=="fitted":
                assert row["option"][1]==UNSTABLE_MOTION
            print(json.dumps(row),file=out,flush=True)
            if index%16==0 or index==len(jobs):
                print(args.phase,index,len(jobs),flush=True)

if __name__=="__main__":
    main()
