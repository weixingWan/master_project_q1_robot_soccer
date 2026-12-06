"""Collect full native positive trajectories on new hash-training seeds for the gaze reference."""
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.collect import EpisodeBuilder,split_for
from expert.dataset import validate_arrays
from gaze_policy import PhysicalGaze
from q1_soccer.play import StudentPlayback
from trace import HERE,MODEL,plan,save_json

torch.set_num_threads(1)
parser=argparse.ArgumentParser()
parser.add_argument("--near-right",action="store_true")
focus=parser.parse_args().near_right
D=HERE/("training-near-right" if focus else "training");D.mkdir(exist_ok=True)
TH="66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e"
SCHEDULE=[10,11,6,7,8,9,12,14,17,2,4,22]*4
if focus:SCHEDULE=[10,11]*8
player=StudentPlayback(MODEL,reset_mode="default").player
player.policy=PhysicalGaze(player.policy).eval()
attempts=[];goals=[]
for i,layout in enumerate(SCHEDULE):
    seed=(11_530_000 if focus else 11_499_000)+i*100+layout
    while split_for(seed,TH)!="train":seed+=1
    jp=D/f"{seed}.json";zp=jp.with_suffix(".npz")
    if not jp.exists():
        original=player.step
        builder=None
        def step(*args,**kwargs):
            global builder
            if builder is None:builder=EpisodeBuilder(player)
            return original(*args,**kwargs,on_control=builder.on_control,on_physics=builder.on_physics)
        player.step=step
        try:
            out=_kicking_episode(player,fixed_cases()[layout],plan(seed),duration_s=60.)
        finally:player.step=original
        meta=dict(**out,layout=layout,split="train",collecting_actor="causal-right-waist-gaze")
        if out["verified_success"]:
            arrays,labels=builder.finish("goal")
            assert labels["verified_success"] and labels["policy_imitation_eligible"] and labels["contact"]
            assert abs(labels["first_touch_s"]-out["first_touch_s"])<1.e-8
            labels.update(split="train",seed=seed,layout=layout,base_case_index=layout,collecting_actor=meta["collecting_actor"])
            validate_arrays(arrays,labels)
            with zp.with_suffix(".tmp").open("wb") as f:np.savez_compressed(f,**arrays)
            zp.with_suffix(".tmp").replace(zp)
            meta["native_metadata"]=labels
        save_json(jp,meta)
    m=json.loads(jp.read_text());attempts.append((seed,layout))
    if m["verified_success"]:
        assert zp.is_file()
        goals.append((seed,layout))
    print(len(attempts),len(goals),seed,layout,m["terminal_cause"],flush=True)
    # Complete at least two sweeps of all twelve planned settings. Cap collection at four.
    if focus and len(attempts)>=8 and len(goals)>=8:break
    if not focus and (i+1)%12==0 and len(attempts)>=24 and len(goals)>=12 and sum(l in (10,11) for _,l in goals)>=4:break
save_json(D/"manifest.json",dict(attempts=attempts,goals=goals,teacher_hash_for_split=TH,
    criteria="Grader verified goal, full EpisodeBuilder arrays, train hash, original perturbed default reset. Diagnostic and held-out seeds excluded."))
