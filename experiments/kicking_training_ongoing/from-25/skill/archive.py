"""Reproduce training-only goals that a new Actor recovered when the frozen Actor missed."""
import hashlib,json
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from expert.collect import EpisodeBuilder,split_for
from expert.dataset import validate_arrays
from q1_soccer.play import StudentPlayback
from panels import HERE,CASES,TEACHER,cases,atomic

torch.set_num_threads(1)
out=HERE/"recovered-training"
out.mkdir(exist_ok=True)
starts={r["seed"]:r for r in cases("train")}
control={int(p.stem):json.loads(p.read_text())["success"] for p in (HERE/"train/incumbent").glob("[0-9]*.json")}
manifest=[]
for arm in sorted((HERE/"train").iterdir()):
    if not arm.is_dir() or arm.name=="incumbent":continue
    rows=[json.loads(f.read_text()) for f in sorted(arm.glob("[0-9]*.json"))]
    recovered=[r for r in rows if r["success"] and not control[r["seed"]]]
    if not recovered:continue
    ck=HERE/(arm.name+".pt")
    player=StudentPlayback(ck,reset_mode="default").player
    for row in recovered:
        seed=row["seed"];assert split_for(seed,TEACHER)=="train"
        stem=f"{arm.name}-{seed}"; traj=out/(stem+".npz"); meta=out/(stem+".json")
        if not traj.is_file() or not meta.is_file():
            builder=None
            original=player.step
            def traced(*args,**kwargs):
                global builder
                if builder is None:builder=EpisodeBuilder(player)
                return original(*args,**kwargs,on_control=builder.on_control,on_physics=builder.on_physics)
            player.step=traced
            try:r=_kicking_episode(player,CASES[row["layout"]],starts[seed],duration_s=60.)
            finally:player.step=original
            assert r["success"] and r["steps"]==row["steps"] and r["terminal_cause"]=="goal"
            assert json.loads(json.dumps(r["initial_conditions"]))==row["initial_conditions"], (r["initial_conditions"], row["initial_conditions"])
            assert abs(r["first_touch_s"]-row["first_touch_s"])<1e-8, (r["first_touch_s"],row["first_touch_s"])
            arrays,m=builder.finish("goal")
            assert m["verified_success"] and m["recovered_after_touch"] and abs(m["first_touch_s"]-r["first_touch_s"])<1e-8
            assert len(arrays)==20 and validate_arrays(arrays,m)==m["steps"]
            touch=np.flatnonzero(arrays["foot_ball_contact"].any(1))[0]
            ball=arrays["qpos"][:,29:31]
            displacement=float(np.linalg.norm(ball[touch+1:]-ball[touch+1],axis=1).max())
            m.update(seed=seed,split="train",training_source="perturbed",collecting_actor=arm.name,
                     checkpoint_sha256=row["checkpoint_sha256"],base_case_index=row["layout"],
                     initial_conditions={**CASES[row["layout"]],"seed":seed},
                     initial_ball_xy_m=r["initial_conditions"]["ball_xy"],initial_robot_xy_m=r["initial_conditions"]["robot_xy"],
                     position_offset_xy_m=r["initial_conditions"]["position_offset_xy_m"],yaw_offset_deg=r["initial_conditions"]["yaw_offset_deg"],
                     post_touch_displacement_m=displacement,stable_kick=bool(displacement>=.1),
                     control_contract=player.control_contract,reset_protocol="instructor_default_spawn_mixture_then_place_case")
            with traj.with_suffix(".tmp").open("wb") as stream:np.savez_compressed(stream,**arrays)
            traj.with_suffix(".tmp").replace(traj);atomic(meta,m)
        manifest.append(dict(seed=seed,layout=row["layout"],actor=arm.name,trajectory=traj.name,metadata=meta.name,bytes=traj.stat().st_size))
atomic(out/"manifest.json",dict(training_goals=manifest,unique_recovered_starts=len({x["seed"] for x in manifest})))
print("saved",len(manifest),len({x["seed"] for x in manifest}))
