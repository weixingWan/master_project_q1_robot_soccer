"""Measure distinct reapproaches and sustained camera sightings on paired final episodes."""
import argparse
from pathlib import Path
import math
import numpy as np
from review import ROOT,BASE,read,dump,starts,digest
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases,has_foot_contact
from q1_soccer.play import StudentPlayback
import torch

def replay(p,layout,st,row):
    ball=p.model.geom("soccer_ball").id;foot={p.model.body(n).id for n in p.cfg['asset']['foot_names']}
    feet={g for g,b in enumerate(p.model.geom_bodyid) if b in foot and p.model.geom_contype[g]}
    hits=[];positions=[];velocity=[];sights=[];cross=None
    def control(o,h,a):sights.append(o[8]>.5)
    def physics():
        nonlocal cross
        xy=p.data.qpos[p.ball_addr:p.ball_addr+2];t=p.physics_steps
        if cross is None and xy[0]>7 and abs(xy[1])<1.3:cross=t
        positions.append(float(np.linalg.norm(xy-p.data.qpos[p.root_addr:p.root_addr+2])))
        velocity.append(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2].copy())
        if has_foot_contact(p,feet,ball):hits.append(t)
    step=p.step;p.step=lambda *a,**k:step(*a,**k,on_control=control,on_physics=physics)
    try:r=_kicking_episode(p,fixed_cases()[layout],st,duration_s=60.)
    finally:p.step=step
    assert all(r[k]==row[k] for k in ('seed','steps','terminal_cause','verified_success','first_touch_s','post_touch_progress_m'))
    dt=p.model.opt.timestep
    bouts=np.split(np.array(hits,dtype=int),np.flatnonzero(np.diff(hits)*dt>=.30)+1) if hits else []
    attempts=[]
    for a,b in zip(bouts,bouts[1:]):
        end=int(a[-1]);nxt=int(b[0]);gap=(nxt-end)*dt
        if (cross is not None and nxt>=cross) or gap<.50:continue
        d=np.asarray(positions[end-1:nxt]);separation=float(max(d)-max(d[0],d[-1]))
        speeds=np.asarray(velocity);before=speeds[max(0,nxt-1-round(.01/dt))]
        impulse=float(np.linalg.norm(speeds[nxt-1:nxt+round(.18/dt)]-before,axis=1).max())
        if separation>=.10 and impulse>=.20:
            attempts.append(dict(recontact_time_s=nxt*dt,released_s=gap,extra_separation_m=separation,velocity_change_m_s=impulse))
    sampled=np.array(sights[::2],dtype=int)
    # Five independent measurement opportunities over 0.20 s. Adjacent controller
    # frames share the same camera reading and must never count as two detections.
    hits_window=np.convolve(sampled,np.ones(5,dtype=int),'valid') if len(sampled)>=5 else []
    acq=next(((i+4)*.04 for i,v in enumerate(hits_window) if v>=3),None)
    return dict(seed=st['seed'],layout=layout,success=r['verified_success'],terminal=r['terminal_cause'],
                weak_first=row['weak_first'],first_touch_s=row['first_touch_s'],attempts=attempts,
                first_sustained_sighting_s=acq,sustained_by_2s=acq is not None and acq<=2)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag');ap.add_argument('actor',type=Path)
    args=ap.parse_args();torch.set_num_threads(1);p=StudentPlayback(args.actor,reset_mode='default').player
    target=ROOT/'telemetry'/args.tag;target.mkdir(exist_ok=True,parents=True)
    for panel in ['mixed','close']:
        for layout,st in starts(panel):
            row=read(ROOT/'review'/panel/args.tag/(str(st['seed'])+'.json'))
            if layout not in (10,11,22,23) and not row['retry_before_crossing']:continue
            f=target/(str(st['seed'])+'.json')
            if f.exists():assert read(f)['sha256']==digest(args.actor);continue
            dump(f,dict(**replay(p,layout,st,row),panel=panel,sha256=digest(args.actor)))
    rows=[read(f) for f in target.glob('[0-9]*.json')]
    stats={}
    for panel in ['mixed','close']:
        z=[r for r in rows if r['panel']==panel];near=[r for r in z if r['layout'] in (10,11)];rr=[r for r in z if r['attempts']]
        stats[panel]=dict(replayed=len(z),close_right=len(near),right_sustained_by_2s=sum(r['sustained_by_2s'] for r in near),physically_distinct_retries=len(rr),verified_retry_goals=sum(r['success'] for r in rr),weak_first_distinct_retry_goals=sum(r['weak_first'] and r['success'] for r in rr))
    dump(target/'summary.json',stats);print(stats)
