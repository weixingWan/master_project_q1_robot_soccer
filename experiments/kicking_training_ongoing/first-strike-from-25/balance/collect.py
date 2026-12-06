"""Record post-impact state and full legal history on fresh learning starts."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
D=Path(__file__).resolve().parent;OLD=D.parents[1]/'kicking-recovery-from25'
sys.path.insert(0,str(OLD/'continuation'))
import search as state
from review import read,dump,digest
import importlib.util
spec=importlib.util.spec_from_file_location('old_review',D.parents[1]/'kicking-from25/review.py')
panels=importlib.util.module_from_spec(spec);spec.loader.exec_module(panels)
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases,has_foot_contact
from q1_soccer.play import StudentPlayback
PARENT=OLD/'candidate/actor.pt';HASH='b9736b637fc232cb95c7b428d1f5022c1dd11c36f7f1bcb22fbff6a09b6acd79'
assert digest(PARENT)==HASH
panels.PANELS={'learn':(18_100_000,[2,14,10,12,3,15,11,5,16,6,4,13,1,17,9,0,18,7,2,14,12,3,15,4,16,5,13,1,17,0,10,11],'train'),'check':(18_130_000,list(range(24)),'train')}
def bounds(p):
    feet={g for g,b in enumerate(p.model.geom_bodyid) if b in {p.model.body(n).id for n in p.cfg['asset']['foot_names']} and p.model.geom_contype[g]}
    return feet,p.model.geom('soccer_ball').id
def observe(p,case,st,trace=False):
    feet,ball=bounds(p);obs=[];pad=[];t=[];hit=[];release=None;v=[];out=None
    def phys():
        nonlocal release,out
        if has_foot_contact(p,feet,ball):hit.append(p.physics_steps)
        if hit and release is None and p.physics_steps-hit[-1]>=20:
            release=hit[-1]*p.model.opt.timestep
            xy=p.data.qpos[p.ball_addr:p.ball_addr+2];vv=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2].copy()
            aim=np.array([7.,0.])-xy
            deg=float(np.rad2deg(np.arctan2(aim[0]*vv[1]-aim[1]*vv[0],aim@vv)))
            out=dict(release_s=release,verified_free_s=p.physics_steps*p.model.opt.timestep,speed=float(np.linalg.norm(vv)),signed_heading_deg=deg,
                     shot_vector=vv.tolist(),ball_xy=xy.tolist())
    def ctrl(o,h,a):
        if trace:
            if not pad:pad.append(h.copy())
            obs.append(o);t.append(p.data.time)
    step=p.step
    def wrapped(*a,**kw):return step(*a,**kw,on_control=ctrl,on_physics=phys)
    p.step=wrapped
    try:r=_kicking_episode(p,case,st,duration_s=60.)
    finally:p.step=step
    return dict(**r,first_release=out),dict(obs=obs,initial=pad[0] if pad else [],time=t)
def run(panel,tag):
    torch.set_num_threads(1);p=StudentPlayback(PARENT if tag=='parent' else D/(tag+'.pt'),reset_mode='default').player
    out=D/panel/tag;out.mkdir(exist_ok=True,parents=True)
    data=[]
    for lay,st in panels.starts(panel):
        f=out/(str(st['seed'])+'.json')
        if not f.exists():
            r,tr=observe(p,fixed_cases()[lay],st,trace=panel=='learn' and tag=='parent')
            if tr['obs']:np.savez_compressed(f.with_suffix('.npz'),**tr)
            dump(f,dict(layout=lay,**r))
        r=read(f);data.append(r);print(tag,st['seed'],lay,r['terminal_cause'],flush=True)
    dump(out/'summary.json',panels.counts(data));return data
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
