"""Test physical rightward waist steering during occlusion, with the frozen submitted Actor."""
import json
from pathlib import Path
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.runtime import quat_mul,quat_rotate_inverse
from q1_soccer.play import StudentPlayback
from trace import HERE,MODEL,plan,save_json

DEST=HERE/"gaze";DEST.mkdir(exist_ok=True)
BASE=11_479_000
torch.set_num_threads(1)
players={a:StudentPlayback(MODEL,reset_mode="default").player for a in ("frozen","right-gaze")}
base_policy=players["right-gaze"].policy
class Gaze(torch.nn.Module):
    def forward(self,obs,hist):
        raw=base_policy(obs,hist)
        bearing=torch.atan2(obs[:,10],obs[:,9])
        if bearing.item()>=-.22 or hist[:,28,35:57].abs().amax().item()<=.0003:return raw
        missing=(1.-hist[:,:14,8].mean(1)).square()
        # Reproduce the intended target of the portable right-gaze residual exactly.
        desired=bearing.clamp(-.8,.8)/.6
        change=.75*missing*(desired-raw[:,13]).clamp(-1.05,1.05)
        raw[:,13]+=change
        return raw
players["right-gaze"].policy=Gaze().eval()
layout_schedule=[10,11,6,7,8,9]*2+[10,11]*3
save_json(DEST/"protocol.json",dict(frozen_sha256="c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c",
    seeds=[BASE+i for i in range(len(layout_schedule))],layouts=layout_schedule,
    purpose="Causal mechanism diagnostic on independent perturbed 0.8 m starts. Both runs use the same original course episode, starting conditions and physics.",
    rule="After genuine joint velocity appears 28 frames back, during missing sightings in the 14-frame history, add at most 0.75 × 1.05 normalized waist-yaw toward the observed goal if bearing is less than -0.22 radian. All other requested joints retain the frozen policy output.",
    primary="Paired +60-degree starts. Sighted time through 2 seconds; in-cone time through 2 seconds; foot contact, goal and fall through 60 seconds. Report causal reference separately from standard Actor."))

for i,layout in enumerate(layout_schedule):
    seed=BASE+i
    for variant,player in players.items():
        dest=DEST/f"{variant}-{seed}.json"
        if dest.exists():continue
        sight=[]
        def observe(obs,hist,raw):
            d=player.data
            quat=d.sensor("camera_orientation").data[[1,2,3,0]]
            rel=d.qpos[player.ball_addr:player.ball_addr+3]-d.sensor("camera_position").data
            v=quat_rotate_inverse(quat_mul(quat,[.5]*4),rel)
            h,vert=np.rad2deg(np.arctan2(v[:2],v[2]))
            inside=v[2]>0 and abs(h)<43.5 and abs(vert)<29
            sight.append([d.time,float(obs[8]),float(inside),float(abs(h)>=43.5),float(abs(vert)>=29),
                float(obs[26]),float(raw[13])])
        original=player.step
        def step(*args,**kwargs):
            return original(*args,**kwargs,on_control=observe)
        player.step=step
        try: r=_kicking_episode(player,fixed_cases()[layout],plan(seed),duration_s=60.)
        finally: player.step=original
        a=np.array(sight)
        extras={}
        for label,subset in [("early",a[a[:,0]<2.]),("full",a),("before_touch",a[a[:,0]<=(r["first_touch_s"] or 60.)])]:
            extras[label]=dict(zip(("sight","inside_cone","horizontal_out","vertical_out","waist_joint","waist_action"),
                                   subset[:,1:].mean(0).tolist()))
        visible=np.flatnonzero(a[:,1]>.5)
        save_json(dest,{**r,"layout":layout,"observation":extras,"first_sight_s":float(a[visible[0],0]) if len(visible) else None})
        print(variant,seed,layout,r["terminal_cause"],r["first_touch_s"],extras["early"]["inside_cone"],flush=True)
