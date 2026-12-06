"""Post-assessment diagnostic of the protected checkpoint using archived official starts."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from evaluate_q1 import fixed_cases
from expert.runtime import quat_mul, quat_rotate_inverse
from q1_soccer.play import StudentPlayback

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from trace import trace,save_json,MODEL,EXPECTED
from analyze import features

official=MODEL.with_name("kicking.json")
data=json.loads(official.read_text())
sha=hashlib.file_digest(MODEL.open("rb"),"sha256").hexdigest()
assert data["checkpoint"]["checkpoint_sha256"]==EXPECTED==sha
assert data["config"]["duration_s"]==60 and data["overall"]["successes"]==25
selected=[(i,e) for i,e in enumerate(data["episodes"]) if e["initial_conditions"]["base_case"]["distance"]==.8]
assert len(selected)==12
torch.set_num_threads(2)
player=StudentPlayback(MODEL,reset_mode="default").player
hf,vf=np.array(player.cfg["asset"]["camera_fov"])/2.
for i,expected in selected:
    p=D/f"{i:02d}-{expected['seed']}.json"
    if p.exists():continue
    conditions=expected["initial_conditions"]
    st={"case_id":expected["case_id"],"seed":expected["seed"],
        "position_offset_xy_m":conditions["position_offset_xy_m"],"yaw_offset_deg":conditions["yaw_offset_deg"]}
    layout=i%len(fixed_cases())
    assert json.loads(json.dumps({k:v for k,v in fixed_cases()[layout].items() if k!="seed"}))==conditions["base_case"]
    physical=[]
    step0=player.step
    def observer(*args,on_control,**kwargs):
        def with_frustum(obs,hist,action):
            on_control(obs,hist,action)
            d=player.data
            quat=d.sensor("camera_orientation").data[[1,2,3,0]]
            rel=d.qpos[player.ball_addr:player.ball_addr+3]-d.sensor("camera_position").data
            vec=quat_rotate_inverse(quat_mul(quat,[.5]*4),rel)
            ha,va=np.rad2deg(np.arctan2(vec[:2],vec[2]))
            physical.append((float(d.time),vec[2]>0 and abs(ha)<hf and abs(va)<vf,abs(va)>=vf,obs[8]))
        return step0(*args,on_control=with_frustum,**kwargs)
    player.step=observer
    try:
        arr,r=trace(player,layout,st)
    finally:
        player.step=step0
    course={k:v for k,v in r.items() if k not in ("layout","foot_body_ids","body_names","ball_delay")}
    course.update(episode=i,checkpoint={"checkpoint_path":str(MODEL.resolve()),"checkpoint_sha256":sha})
    actual=json.loads(json.dumps(course))
    diffs=[k for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k)]
    assert actual==expected,(i,diffs,[(k,expected.get(k),actual.get(k)) for k in diffs][:3])
    snapshots=np.asarray(physical)
    until=snapshots[snapshots[:,0]<=(r["first_touch_s"] or 60)]
    r.update(camera={"precontact_control_frames":len(until),"in_cone_frames":int(until[:,1].sum()),
                     "precontact_cone_fraction":float(until[:,1].mean()),
                     "precontact_vertical_out_fraction":float(until[:,2].mean()),
                     "precontact_delivered_visible_fraction":float(until[:,3].mean())},
             episode=i,matched_all_archived_grader_fields=True,matched_field_count=len(actual))
    with p.with_suffix(".tmp").open("wb") as f:np.savez_compressed(f,**arr,frustum=snapshots)
    p.with_suffix(".tmp").replace(p.with_suffix(".npz"))
    save_json(p,r)
    print(f"Verified {p.stem}",flush=True)
rows=[]
for i,expected in selected:
    p=D/f"{i:02d}-{expected['seed']}.json"
    r=json.loads(p.read_text())
    f=features(p)
    first=f["shots"][0] if f["shots"] else None
    no_foot=first is None
    weak=bool(first and first["speed_m_s"]<1.)
    wide=bool(first and first["projected_goal_y_m"] is not None and abs(first["projected_goal_y_m"])>=1.3)
    no_forward=bool(first and first["projected_goal_y_m"] is None)
    with np.load(p.with_suffix(".npz")) as a:
        frames=a["frames"]
        in_goal=frames[(frames[:,1]>7)&(abs(frames[:,2])<1.3)]
        first_goal_area_s=float(in_goal[0,0]*.002) if len(in_goal) else None
        time_after_entry=float((frames[-1,0]-in_goal[0,0])*.002) if len(in_goal) else None
    rows.append(dict(first_sampled_in_goal_s=first_goal_area_s,seconds_from_entry_to_end=time_after_entry,
            in_goal_control_samples=len(in_goal),episode=i,seed=r["seed"],heading=f["heading"],site=f["site"],goal=r["success"],
            terminal=r["terminal_cause"],foot=r["first_touch_s"] is not None,first_touch_s=r["first_touch_s"],foot_bouts=f["foot_bouts"],
            first_release=first,first_crossing_y=f["first_goal_cross_y"],camera=r["camera"],vision_fraction=f["vision_fraction"],
            first_release_class=("no foot" if no_foot else "weak" if weak else "wide" if wide else "no forward projection" if no_forward else "inside"),
            weak=weak,wide=wide,no_forward_ray=no_forward,
            all_fields_exact=r["matched_all_archived_grader_fields"],n_grader_fields=r["matched_field_count"]))
save_json(D/"summary.json",dict(checkpoint_sha256=sha,report=str(official),source_report_sha256=hashlib.file_digest(official.open("rb"),"sha256").hexdigest(),
    matched_episodes=len(rows),all_fields_exact=all(r["all_fields_exact"] for r in rows),
    weak_cutoff_m_s=1.0,half_goal_width_m=1.3,minimum_forward_velocity_for_projection_m_s=.05,
    release_measurement="First foot-contact bout (gaps up to 80 ms), horizontal ball velocity at the sampled frame nearest 40 ms after the end, before another bout.",
    first_release_class_order=["no foot","weak","wide","no forward projection","inside"],episodes=rows))
