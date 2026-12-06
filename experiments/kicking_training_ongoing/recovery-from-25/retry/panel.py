"""Trace foot contacts and collect the frozen Actor's complete native training rollouts."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback
HERE=Path(__file__).resolve().parent
LOGS=HERE.parents[1]
sys.path.insert(0,str(LOGS/"kicking-from25"))
from review import HASH,INCUMBENT,digest,starts,PANELS,dump

PANELS["retry-fit"]=(16200000,[0,3,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,8,9,14,15],"train")
PANELS["retry-check"]=(16250000,list(range(24)),"validation")
PANELS["retry-more"]=(16270000,list(range(24)),"train")

def collect(player,layout,st,save_obs):
    ball=player.model.geom("soccer_ball").id
    feet={player.model.body(n).id for n in player.cfg["asset"]["foot_names"]}
    gids={i for i,g in enumerate(player.model.geom_bodyid) if g in feet and player.model.geom_contype[i]}
    step=player.step;bouts=[];last=-1000.;first_cross=None;frames=[];obs=[];raw=[];ini=[];prev_n=0
    def phys():
        nonlocal last,first_cross,prev_n
        data=player.data
        c=data.contact
        if len(c):
            for x,y in c.geom:
                if (x==ball and y in gids) or (y==ball and x in gids):
                    if data.time-last>.1:bouts.append([float(data.time),data.qpos[player.ball_addr:player.ball_addr+2].tolist(),int(player.control_steps)])
                    last=float(data.time);break
        p=data.qpos[player.ball_addr:player.ball_addr+2]
        if first_cross is None and p[0]>7 and abs(p[1])<1.3:first_cross=float(data.time)
        if prev_n!=player.control_steps:
            prev_n=player.control_steps
            frames.append([float(data.time),*p,*data.qvel[player.ball_vel_addr:player.ball_vel_addr+2],*data.qpos[player.root_addr:player.root_addr+3]])
    def control(o,h,a):
        if save_obs:
            obs.append(o);raw.append(a)
            if not ini:ini.append(h)
    player.step=lambda *a,**k:step(*a,**k,on_physics=phys,on_control=control)
    try:r=_kicking_episode(player,fixed_cases()[layout],st,duration_s=60.)
    finally:player.step=step
    ans=dict(**r,layout=layout,bouts=bouts,first_goal_line_crossing_s=first_cross)
    before=[b for b in bouts if first_cross is None or b[0]<first_cross]
    ans["bouts_before_goal_line"]=len(before)
    f=np.asarray(frames)
    recovery=[]
    for previous,current in zip(before,before[1:]):
        gap=current[0]-previous[0]
        if gap<.5:continue
        mid=f[(f[:,0]>=previous[0])&(f[:,0]<=current[0])]
        post=f[(f[:,0]>=current[0])&(f[:,0]<=current[0]+.18)]
        if len(mid)<3 or not len(post):continue
        distances=np.linalg.norm(mid[:,1:3]-mid[:,5:7],axis=1)
        clearance=float(distances.max()-max(distances[0],distances[-1]))
        incoming=mid[-1,3:5]
        impulse=float(np.linalg.norm(post[:,3:5]-incoming,axis=1).max())
        recovery.append(dict(gap_s=round(gap,3),extra_horizontal_separation_m=clearance,ball_velocity_change_m_s=impulse))
    ans["later_strikes"]=recovery
    if bouts:
        t0=bouts[0][0];f=np.asarray(frames)
        window=f[(f[:,0]>=t0)&(f[:,0]<=t0+.2)]
        ans["early_release_max_speed_m_s"]=float(np.linalg.norm(window[:,3:5],axis=1).max()) if len(window) else None
        ans["early_goalward_travel_m"]=float(np.linalg.norm(np.asarray(bouts[0][1])-[7,0])-np.linalg.norm(window[-1,1:3]-[7,0])) if len(window) else None
    assert (not bouts)==(r["first_touch_s"] is None)
    return ans,dict(observations=np.asarray(obs),raw_actions=np.asarray(raw),initial_history=np.asarray(ini[0]),frames=np.asarray(frames)) if save_obs else {}

def run(panel,tag,ckpt,idx=None,out=None,wrapper=None,collect_data=False):
    torch.set_num_threads(1)
    assert digest(INCUMBENT)==HASH
    root=(HERE if out is None else out)/panel/tag
    root.mkdir(exist_ok=True,parents=True)
    checkpoint_sha=digest(ckpt)
    player=StudentPlayback(ckpt,reset_mode="default").player
    if wrapper:player.policy=wrapper(player.policy)
    chosen=starts(panel)
    for j,(layout,st) in enumerate(chosen):
        if idx is not None and idx!=(j%2):continue
        f=root/(str(st['seed'])+".json")
        if f.exists():
            assert json.loads(f.read_text())['origin_sha256']==checkpoint_sha
            continue
        r,arr=collect(player,layout,st,collect_data)
        if arr:np.savez_compressed(f.with_suffix(".npz"),**arr)
        dump(f,dict(**r,origin_sha256=checkpoint_sha))
    rows=[json.loads(f.read_text()) for f in sorted(root.glob("[0-9]*.json"))]
    s=dict(n=len(rows),goals=sum(r["success"] for r in rows),falls=sum(r["fall"] for r in rows),
           foot_contacts=sum(bool(r["bouts"]) for r in rows),
           repeated_before_goal=sum(r["bouts_before_goal_line"]>=2 for r in rows),
           repeat_verified_goals=sum(r["success"] and r["bouts_before_goal_line"]>=2 for r in rows),
           weak_first=sum(r.get("early_goalward_travel_m") is not None and r["early_goalward_travel_m"]<.2 for r in rows),
           weak_first_repeat_goals=sum(r["success"] and r["bouts_before_goal_line"]>=2 and r["early_goalward_travel_m"]<.2 for r in rows))
    if len(rows)==len(chosen):dump(root/"summary.json",s)
    print(panel,tag,s,flush=True)
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("panel");p.add_argument("tag");p.add_argument("checkpoint",type=Path);p.add_argument("--shard",type=int);p.add_argument("--save",action="store_true")
    a=p.parse_args();run(a.panel,a.tag,a.checkpoint,a.shard,collect_data=a.save)
