"""Inspect how the changed launch altered the three paired training approaches that scored."""
import json,math,sys
import numpy as np
import torch
from panels import HERE,BASE,cases,atomic
from q1_soccer.play import StudentPlayback
sys.path.insert(0,str(HERE.parent/"contact"))
from trace import trace

torch.set_num_threads(1)
starts={r["seed"]:r for r in cases("train")}
select=[]
for p in sorted((HERE/"train/slow-release").glob("[0-9]*.json")):
    n=json.loads(p.read_text());o=json.loads((HERE/"train/incumbent"/p.name).read_text())
    if n["success"] and o["out_of_bounds"]:select.append(n["seed"])
report={}
for name,ck in (("incumbent",BASE),("slow-release",HERE/"slow-release.pt")):
    player=StudentPlayback(ck,reset_mode="default").player
    group=[]
    for seed in select:
        st=starts[seed];a,r=trace(player,st["layout"],st)
        orig=json.loads((HERE/"train"/name/f"{seed}.json").read_text())
        assert r["terminal_cause"]==orig["terminal_cause"] and r["steps"]==orig["steps"] and r["first_touch_s"]==orig["first_touch_s"]
        hit=a["contacts"]; hit=hit[np.isin(hit[:,1],r["foot_body_ids"])]
        appear=np.split(hit,np.where(np.diff(hit[:,0])>40)[0]+1)
        first=appear[0]; steps=a["frames"][:,0]
        target=min(first[-1,0]+20,appear[1][0,0]-1 if len(appear)>1 else steps[-1])
        f=a["frames"][np.abs(steps-target).argmin()]; xy=f[1:3]; vel=f[4:6]; direction=np.array([7.,0.])-xy
        ang=np.rad2deg(np.arctan2(direction[0]*vel[1]-direction[1]*vel[0],direction@vel))
        group.append(dict(seed=seed,layout=st["layout"],goal=r["success"],first_s=r["first_touch_s"],
                          foot=("left","right")[r["foot_body_ids"].index(int(first[0,1]))],bouts=len(appear),
                          first_ball_velocity_m_s=vel.tolist(),initial_shot_error_deg=float(ang),
                          projected_goal_cross_y_m=float(xy[1]+(7-xy[0])*vel[1]/vel[0]) if vel[0]>.05 else None))
    report[name]=group
atomic(HERE/"training-recovered-flights.json",report);print(report)
