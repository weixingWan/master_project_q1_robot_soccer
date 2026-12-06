"""Partition the observed 0.8 m failures by the actual launch, shot and recovery path."""
import collections
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
GOAL=np.array([7.,0.])

def orientation(u,v):
    return float(np.rad2deg(np.arctan2(u[0]*v[1]-u[1]*v[0],u@v)))

def ray(xy,v):
    speed=float(np.linalg.norm(v))
    target=GOAL-xy
    y=float(xy[1]+(7.-xy[0])*v[1]/v[0]) if v[0]>.05 else None
    return dict(speed_m_s=speed,error_angle_deg=orientation(target,v) if speed>.05 else None,
                projected_goal_y_m=y,aimed_inside=bool(speed>=.2 and y is not None and abs(y)<1.3))

def features(path):
    m=json.loads(path.read_text())
    with np.load(path.with_suffix(".npz")) as f:
        obs=f["observations"]; frames=f["frames"]; hits=f["contacts"]
    steps=frames[:,0]; ball=frames[:,1:3]; robot=frames[:,7:9]
    foot_ids=m["foot_body_ids"]; goal=bool(m["success"])
    mh=hits[np.isin(hits[:,1],foot_ids)]
    bouts=np.split(mh,np.where(np.diff(mh[:,0])>40)[0]+1) if len(mh) else []
    all_robot_bodies=collections.Counter(m["body_names"][str(int(i))] for i in hits[:,1])
    first_foot=int(mh[0,0]) if len(mh) else None
    shot=[]
    for i,bout in enumerate(bouts):
        foot_index=foot_ids.index(int(bout[0,1]))
        t0=int(bout[0,0]); t1=int(bout[-1,0]); following=int(bouts[i+1][0,0]) if i+1<len(bouts) else int(steps[-1])
        # Use the just-released flight (at most 40 ms after the bout, before the next bout).
        off=min(t1+20,following-1,int(steps[-1]))
        j=int(np.abs(steps-off).argmin()); k=int(np.abs(steps-t0).argmin())
        foot=frames[k,13+3*foot_index:15+3*foot_index]
        u=frames[k,19+3*foot_index:21+3*foot_index]
        u=u/max(float(np.linalg.norm(u)),1e-6)
        delta=bout[0,8:10]-foot
        cp=[float(u@delta),float(np.array([-u[1],u[0]])@delta)]
        # Foot approach direction before the impact, on a local 60 ms interval.
        j0=max(0,k-3)
        vfoot=(frames[k,13+3*foot_index:15+3*foot_index]-frames[j0,13+3*foot_index:15+3*foot_index])/(.002*max(1,steps[k]-steps[j0]))
        r=ray(ball[j],frames[j,4:6])
        quarter=int(np.abs(steps-min(t1+125,following-1,int(steps[-1]))).argmin())
        r["quarter_second_ray"]=ray(ball[quarter],frames[quarter,4:6])
        r["release_z_m"]=float(frames[j,3])
        r["contact_height_above_ball_center_m"]=float(bout[0,10]-bout[0,4])
        r["ball_at_touch_xy"]=bout[0,2:4].tolist()
        r["knee_overlap"]=bool(len(hits[(hits[:,0]>=t0-80)&(hits[:,0]<=t1+40)&~np.isin(hits[:,1],foot_ids)]))
        rid=frames[k,10:12]
        r.update(first_s=t0*.002,last_s=t1*.002,foot=("left","right")[foot_index],
                 robot_heading_error_deg=orientation(GOAL-ball[k],rid),
                 foot_heading_error_deg=orientation(GOAL-ball[k],u),
                 preimpact_foot_velocity_error_deg=orientation(GOAL-ball[k],vfoot),foot_speed_m_s=float(np.linalg.norm(vfoot)),
                 foot_contact_local_xy_m=cp, robot_ball_distance_m=float(np.linalg.norm(ball[k]-robot[k])),
                 release_robot_ball_distance_m=float(np.linalg.norm(ball[j]-robot[j])))
        shot.append(r)
    borders=np.flatnonzero(ball[:,0]>7.)
    before=seen=pre_obs=moving=None
    seen_idx=np.flatnonzero(obs[:,8]>.5)
    if first_foot is not None:
        knot=min(len(obs)-1,max(0,first_foot//10-1))
        pre_obs=obs[knot,6:13].tolist()
        root_yaw=frames[np.abs(steps-(knot+1)*10).argmin(),10:12]
        valid=obs[:knot+1,8]>.5
        seen=float(valid[max(0,knot-25):].mean())
        body_hits=hits[(hits[:,0]<first_foot)&~np.isin(hits[:,1],foot_ids)]
        before=bool(len(body_hits))
        pred=steps<first_foot
        moving=float(np.linalg.norm(ball[pred]-ball[0],axis=1).max()) if np.any(pred) else 0.
    classification=("goal" if goal else "no foot contact" if not shot else "fall after foot contact" if m["fall"]
                    else "out after foot contact" if m["out_of_bounds"] else "timeout after foot contact")
    return dict(seed=m["seed"],layout=m["layout"],distance=m["initial_conditions"]["base_case"]["distance"],
                heading=m["initial_conditions"]["base_case"]["heading_degrees"],site=m["initial_conditions"]["base_case"]["ball_xy"],
                first_touch_s=m["first_touch_s"],goal=goal,classification=classification,cause=m["terminal_cause"],
                first_sight_s=float(.02*seen_idx[0]) if len(seen_idx) else None,vision_fraction=float(np.mean(obs[:,8]>.5)),
                ball_y_range_m=[float(ball[:,1].min()),float(ball[:,1].max())],
                effective=m["effective_kick"],reached=m["reached_ball"],min_robot_ball_m=float(np.linalg.norm(ball-robot,axis=1).min()),
                terminal_ball_xy=ball[-1].tolist(),first_goal_cross_y=float(ball[borders[0],1]) if len(borders) else None,
                foot_bouts=len(bouts),first_body_before_foot=before,nonfoot_contact_bodies={k:v for k,v in all_robot_bodies.items() if k not in [m["body_names"].get(str(i)) for i in foot_ids]},
                pre_first_foot_displacement_m=moving,pre_first_halfsecond_vision_fraction=seen,first_touch_observed=pre_obs,shots=shot)

def stats(rd):
    touched=[x for x in rd if x["shots"]]
    vals={key:[x["shots"][0][key] for x in touched if x["shots"][0][key] is not None]
          for key in ["speed_m_s","error_angle_deg","robot_heading_error_deg","foot_heading_error_deg","foot_speed_m_s","preimpact_foot_velocity_error_deg","first_s"]}
    med={k:round(float(np.median(v)),4) if v else None for k,v in vals.items()}
    med_abs={k:round(float(np.median(np.abs(v))),4) if v else None for k,v in vals.items() if k.endswith("_deg")}
    return dict(n=len(rd),goals=sum(x["goal"] for x in rd),contacts=len(touched),effective=sum(x["effective"] for x in rd),
                foot_first_aimed=sum(x["shots"][0]["aimed_inside"] for x in touched),
                any_flight_aimed=sum(any(b["aimed_inside"] for b in x["shots"]) for x in touched),
                multiple_bouts=sum(x["foot_bouts"]>1 for x in rd),body_first=sum(bool(x["first_body_before_foot"]) for x in rd),
                first_foot=dict(collections.Counter(x["shots"][0]["foot"] for x in touched)),
                ends=dict(collections.Counter(x["cause"] for x in rd)),classifications=dict(collections.Counter(x["classification"] for x in rd)),
                first_shot_median=med,first_shot_median_absolute=med_abs)

if __name__=="__main__":
    episodes=[features(p) for p in sorted((HERE/"episodes").glob("*.json"))]
    groups={}
    for d in [.8,1.5]:
        rows=[r for r in episodes if r["distance"]==d]
        groups[str(d)]=dict(overall=stats(rows),goals=stats([r for r in rows if r["goal"]]),
            misses=stats([r for r in rows if not r["goal"]]),by_heading={str(int(h)):stats([r for r in rows if r["heading"]==h]) for h in [-60.,0.,60.]})
    out=dict(groups=groups,episodes=episodes)
    (HERE/"impact-analysis.json").write_text(json.dumps(out,indent=2)+"\n")
    for d,g in groups.items():
        print(d,g["overall"],flush=True)
