"""Native instructor evaluation with passive first-release and upright-follow-through observations."""
import argparse
from pathlib import Path
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback
import importlib.util
D=Path(__file__).resolve().parent
previous=D.parent/'kicking-recovery-from25/review.py'
if not previous.is_file():previous=D.parent/'recovery-from-25/review.py'
spec=importlib.util.spec_from_file_location('prior_recovery_review',previous)
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
read,dump,digest=prior.read,prior.dump,prior.digest
START=D/'protected/starting-actor.pt';ORIG=D/'protected/original-actor.pt'
H='b9736b637fc232cb95c7b428d1f5022c1dd11c36f7f1bcb22fbff6a09b6acd79'
prior.PANELS.update({
 'screen':(18_010_000,list(range(24))+[10,11,6,8,16,23],'train'),
 'qualify':(18_510_000,list(range(24))+[0,4,6,8,10,11,12,14,16,18,22,23],'validation'),
 'confirm':(18_530_000,[i%24 for i in range(40)],'validation'),
 'mixed-a':(18_610_000,[i%24 for i in range(40)],'test'),
 'mixed-b':(18_650_000,[i%24 for i in range(40)],'test'),
})
starts=prior.starts
def episode(p,layout,st,extra_control=None):
    dt=p.model.opt.timestep
    foot={p.model.body(n).id for n in p.cfg['asset']['foot_names']}
    feet=np.isin(p.model.geom_bodyid,list(foot))&(p.model.geom_contype!=0)
    ball=p.model.geom('soccer_ball').id;hits=[];cross=None;speeds=[];sights=[];tilts=[]
    def phy():
        nonlocal cross
        k=p.physics_steps;xy=p.data.qpos[p.ball_addr:p.ball_addr+2]
        if cross is None and xy[0]>7. and abs(xy[1])<1.3:cross=k
        if p.data.ncon:
            pairs=p.data.contact.geom
            for i in np.flatnonzero((pairs[:,0]==ball)|(pairs[:,1]==ball)):
                other=pairs[i,1] if pairs[i,0]==ball else pairs[i,0]
                if feet[other] and p.data.contact.dist[i]<=0:
                    hits.append(k);break
        if k%5==0:speeds.append([k,*xy,*p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]])
    def control(o,h,a):
        sights.append(o[8]>.5);tilts.append(float(np.rad2deg(np.arccos(np.clip(-o[2]/p.cfg['normalization']['gravity'],-1,1)))))
        if extra_control is not None:extra_control(o,h,a)
    step=p.step;p.step=lambda *a,**k:step(*a,**k,on_control=control,on_physics=phy)
    try:r=_kicking_episode(p,fixed_cases()[layout],st,duration_s=60.)
    finally:p.step=step
    assert (not hits and r['first_touch_s'] is None) or (hits and abs(hits[0]*dt-r['first_touch_s'])<1e-8)
    first={};release={}
    before=np.array([k for k in hits if cross is None or k<cross])
    for gap in [.10,.30]:
        groups=np.split(before,np.flatnonzero(np.diff(before)*dt>=gap)+1) if len(before) else []
        first[str(gap)]=bool(r['verified_success'] and len(groups)==1)
        if gap==.10 and groups:
            k=groups[0][-1];v=np.array([x for x in speeds if k<x[0]<=k+.04/dt])
            if len(v):
                xy=v[0,1:3];vel=v[:,3:].mean(0);speed=np.linalg.norm(vel);toward=np.array([7.,0.])-xy
                angle=abs(np.rad2deg(np.arctan2(vel[0]*toward[1]-vel[1]*toward[0],vel@toward))) if speed>=.2 else None
                proj=float(xy[1]+(7.-xy[0])*vel[1]/vel[0]) if vel[0]>.2 else None
                release=dict(speed=float(speed),error_deg=angle,projected_y=proj,on_target=bool(proj is not None and abs(proj)<1.3))
    i=int(np.ceil(r['first_touch_s']/.02)) if hits else 0
    return dict(**r,layout=layout,first_strike=first['0.1'],first_strike_030=first['0.3'],sighted_2s=bool(sum(sights[:100:2])>=3),post_contact_fall=bool(r['fall'] and hits),release=release,pre_tilt=max(tilts[max(0,i-15):i],default=None),post_tilt=max(tilts[i:i+50],default=None) if hits else None)
def counts(rows):
    values=[r['release']['error_deg'] for r in rows if r['release'].get('error_deg') is not None]
    return dict(n=len(rows),goals=sum(r['verified_success'] for r in rows),first=sum(r['first_strike'] for r in rows),first030=sum(r['first_strike_030'] for r in rows),contact=sum(r['first_touch_s'] is not None for r in rows),falls=sum(r['fall'] for r in rows),post_falls=sum(r['post_contact_fall'] for r in rows),sighted=sum(r['sighted_2s'] for r in rows),on_target=sum(r['release'].get('on_target',False) for r in rows),angle_median=float(np.median(values)) if values else None,score=sum(10*r['verified_success']+5*r['progress'] for r in rows)/len(rows))
def evaluate(panel,tag,path):
    assert digest(START)==H and digest(ORIG)==prior.SHA
    out=D/'runs'/panel/tag;out.mkdir(exist_ok=True,parents=True);pairs=starts(panel);sha=digest(path)
    if panel.startswith('mixed') and tag not in ('starting','original'):
        assert read(D/'candidate/selection.json')['sha256']==sha
    receipt=dict(panel=panel,tag=tag,sha256=sha,seeds=[st['seed'] for _,st in pairs])
    if (out/'identity.json').exists():assert read(out/'identity.json')==receipt
    else:dump(out/'identity.json',receipt)
    pending=[(l,st) for l,st in pairs if not(out/f"{st['seed']}.json").exists()]
    if pending:
        torch.set_num_threads(1);p=StudentPlayback(Path(path).resolve(),reset_mode='default').player
        for l,st in pending:dump(out/f"{st['seed']}.json",episode(p,l,st))
    rows=[read(out/f"{st['seed']}.json") for _,st in pairs]
    groups={k:counts(z) for k,f in [('all',lambda r:True),('close_right',lambda r:r['layout'] in (10,11)),('near',lambda r:6<=r['layout']<12),('other',lambda r:r['layout'] not in (10,11))] if (z:=[r for r in rows if f(r)])}
    dump(out/'summary.json',groups);print(panel,tag,groups['all'],flush=True);return groups
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('panel');a.add_argument('tag');a.add_argument('checkpoint',type=Path);x=a.parse_args();evaluate(x.panel,x.tag,x.checkpoint)
