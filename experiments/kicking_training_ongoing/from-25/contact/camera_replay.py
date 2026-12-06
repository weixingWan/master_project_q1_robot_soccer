"""Observe the physical optical cone and ball spin on a prespecified subset of the same exact episodes."""
import json
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.runtime import quat_mul, quat_rotate_inverse
from q1_soccer.play import StudentPlayback
from trace import HERE,MODEL,plan,save_json

torch.set_num_threads(1)
player=StudentPlayback(MODEL,reset_mode="default").player
hf,vertical=np.array(player.cfg["asset"]["camera_fov"])/2.
out=[]
for i in range(12):
    seed=11_470_000+i
    expected=json.loads((HERE/"episodes"/f"0.8-{seed}.json").read_text())
    vals=[];frames=[]
    def observe(obs,hist,raw):
        d=player.data
        camera=d.sensor("camera_position").data
        quat=d.sensor("camera_orientation").data[[1,2,3,0]]
        b=d.qpos[player.ball_addr:player.ball_addr+3]
        v=quat_rotate_inverse(quat_mul(quat,[.5]*4),b-camera)
        h,vf=np.rad2deg(np.arctan2(v[:2],v[2]))
        vals.append([d.time,v[2],h,vf,v[2]>0 and abs(h)<hf and abs(vf)<vertical,obs[8],*d.qvel[player.ball_vel_addr+3:player.ball_vel_addr+6]])
    original=player.step
    def step(*args,**kwargs):
        return original(*args,**kwargs,on_control=observe)
    player.step=step
    try:
        row=_kicking_episode(player,fixed_cases()[6+i%6],plan(seed),duration_s=60.)
    finally:
        player.step=original
    assert all(expected[k]==v for k,v in json.loads(json.dumps(row)).items())
    a=np.asarray(vals)
    until=a[a[:,0] <= (row["first_touch_s"] or 60.)]
    angular=np.linalg.norm(a[:,6:9],axis=1)
    exitframe=until[-1]
    out.append(dict(seed=seed,layout=6+i%6,success=row["success"],first_touch_s=row["first_touch_s"],
                 in_cone_before_contact_fraction=float(until[:,4].mean()),in_cone_full_fraction=float(a[:,4].mean()),
                 horizontal_outside_before_contact=float((np.abs(until[:,2])>=hf).mean()),
                 vertical_outside_before_contact=float((np.abs(until[:,3])>=vertical).mean()),
                 ball_behind_camera_before_contact=float((until[:,1]<=0).mean()),
                 half_field_of_view_degs=[float(hf),float(vertical)],
                 last_precontact_frustum_angles_deg=exitframe[2:4].tolist(),peak_ball_spin_rad_s=float(angular.max()),
                 all_grader_fields_reproduced=True))
    save_json(HERE/"camera-audit.json",out)
    print(seed,round(out[-1]["in_cone_before_contact_fraction"],3),flush=True)
