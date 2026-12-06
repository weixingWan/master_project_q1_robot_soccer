from pathlib import Path
import argparse,json,sys
import torch,numpy as np
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.collect import split_for
from q1_soccer.play import StudentPlayback
H=Path(__file__).resolve().parent;L=H.parents[1]
sys.path.insert(0,str(L/'kicking-recovery-from25'))
from review import read,dump,digest,starts,PANELS,TEACHER
BASE=L/'kicking-recovery-from25/candidate/actor.pt'
SHA='b9736b637fc232cb95c7b428d1f5022c1dd11c36f7f1bcb22fbff6a09b6acd79'
PANELS.update(mini=(18300000,[10,11,6,13,23,0,22,8,2,17,5,20],'train'),other=(18310000,[1,3,4,7,9,12,14,15,16,18,19,21,10,11,22,23],'train'),confirmation=(18330000,list(range(24))+[10,11,10,11],'train'))
def measured(p,layout,st,save):
    foot=[p.model.body(n).id for n in p.cfg['asset']['foot_names']]
    feet={g:foot.index(b) for g,b in enumerate(p.model.geom_bodyid) if b in foot and p.model.geom_contype[g]}
    ball=p.model.geom('soccer_ball').id;hits=[];first_side=None;xy=[];vel=[];obs=[];init=[];actions=[];cross=None
    def phys():
        nonlocal first_side,cross
        pos=p.data.qpos[p.ball_addr:p.ball_addr+2];t=p.physics_steps
        if cross is None and pos[0]>7 and abs(pos[1])<1.3:cross=t
        xy.append(pos.copy());vel.append(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2].copy())
        for c in p.data.contact:
            x,y=c.geom;side=feet.get(int(y)) if x==ball else (feet.get(int(x)) if y==ball else None)
            if side is not None and c.dist<=0:
                hits.append(t)
                if first_side is None:first_side=side
                break
    def control(o,h,a):
        if save:
            obs.append(o);actions.append(a)
            if not init:init.append(h)
    original=p.step;p.step=lambda *a,**k:original(*a,**k,on_control=control,on_physics=phys)
    try:r=_kicking_episode(p,fixed_cases()[layout],st,duration_s=60.)
    finally:p.step=original
    hits=np.asarray(hits,int);dt=p.model.opt.timestep
    assert (len(hits) and abs(hits[0]*dt-r['first_touch_s'])<1e-8) or (not len(hits) and r['first_touch_s'] is None)
    before=hits if cross is None else hits[hits<cross]
    bouts=np.split(before,np.flatnonzero(np.diff(before)*dt>=.1-1e-9)+1) if len(before) else []
    v=err=signed=None
    if bouts:
        i=int(bouts[0][-1]);j=min(i+round(.04/dt),len(xy),cross if cross else len(xy))
        if j>i:
            d=np.mean(vel[i:j],0);g=np.array([7,0])-xy[i];v=float(np.linalg.norm(d))
            if v>.2:
                signed=float(np.rad2deg(np.arctan2(d[0]*g[1]-d[1]*g[0],d@g)));err=abs(signed)
    row=dict(**r,layout=layout,first_side=first_side,n_bouts=len(bouts),first_bout_goal=bool(r['verified_success'] and len(bouts)==1),release_speed=v,abs_error=err,signed_error=signed)
    arr=dict(observations=np.asarray(obs),initial_history=init[0],raw_actions=np.asarray(actions)) if save else None
    return row,arr
def run(panel,tag,artifact,save=False,seq=None):
    torch.set_num_threads(1);assert digest(BASE)==SHA
    out=H/'runs'/panel/tag;out.mkdir(parents=True,exist_ok=True);seq=starts(panel) if seq is None else seq;sha=digest(artifact);p=StudentPlayback(artifact,reset_mode='default').player
    for l,s in seq:
        assert split_for(s['seed'],TEACHER)=='train'
        path=out/(str(s['seed'])+'.json')
        if path.exists():
            assert read(path)['sha256']==sha
            continue
        r,data=measured(p,l,s,save)
        if save:np.savez_compressed(path.with_suffix('.npz'),**data)
        dump(path,dict(**r,sha256=sha))
    rows=[read(out/(str(s['seed'])+'.json')) for _,s in seq]
    def counts(rr):
        e=[r['abs_error'] for r in rr if r['abs_error'] is not None];v=[r['release_speed'] for r in rr if r['release_speed'] is not None]
        return dict(n=len(rr),goals=sum(r['verified_success'] for r in rr),first=sum(r['first_bout_goal'] for r in rr),falls=sum(r['fall'] for r in rr),contacts=sum(r['first_touch_s'] is not None for r in rr),median_error=float(np.median(e)) if len(e) else None,median_speed=float(np.median(v)) if len(v) else None)
    stat=dict(all=counts(rows),right=counts([r for r in rows if r['layout'] in (10,11)]),far=counts([r for r in rows if r['layout']>=18]))
    dump(out/'summary.json',stat);print(panel,tag,stat,flush=True);return stat
if __name__=='__main__':
    op=argparse.ArgumentParser();op.add_argument('panel');op.add_argument('tag');op.add_argument('artifact',type=Path);op.add_argument('--save',action='store_true');a=op.parse_args();run(a.panel,a.tag,a.artifact,a.save)
