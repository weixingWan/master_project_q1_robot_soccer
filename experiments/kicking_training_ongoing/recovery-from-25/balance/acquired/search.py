"""Search bounded joint corrections at the acquisition Actor's actual close-right contacts."""
import copy
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/'continuation'))
import importlib.util
spec=importlib.util.spec_from_file_location('state_search',ROOT/'continuation/search.py')
state=importlib.util.module_from_spec(spec);spec.loader.exec_module(state)
from course_evaluation.runner import kicking_verified_success
from evaluate_q1 import has_foot_contact
from q1_soccer.play import StudentPlayback
from expert.collect import split_for
from review import TEACHER

class Act(torch.nn.Module):
    def __init__(self,parent):
        super().__init__();self.parent=parent;self.delta=torch.zeros(22)
    def forward(self,obs,h):
        return self.parent(obs,h)+self.delta

def actions():
    dirs={}
    for side in (-1.,1.):
        turn=np.zeros(22,dtype='f')
        for j in (0,6):
            turn[j+2]=side*.62;turn[j+1]=side*.28;turn[j+5]=-side*.20
        turn[13]=-side*.26
        dirs['rotate'+('L' if side<0 else 'R')]=turn
    support=np.zeros(22,dtype='f')
    for j in (0,6):
        support[j]=-.26;support[j+3]=.56;support[j+4]=-.42
    dirs['support']=support
    return dirs

def suffix(p,control,feet,ball,stats,row,pulse,start=0.):
    first=row['first_touch_s'];dt=p.model.opt.timestep
    initial=[];xs=[];amps=[];states=[];touch=[];cause=None
    def record(o,h,a):
        if not initial:initial.append(h.copy())
        xs.append(o);amps.append(control.delta.numpy().copy());states.append(np.r_[p.data.time,p.data.qpos[p.ball_addr:p.ball_addr+2],p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2],p.data.qpos[2],o[:6]])
    while p.physics_steps<round(60/dt):
        if p.physics_steps%p.decimation==0:
            phase=(p.physics_steps*dt-first+.30)/.36
            amp=math.sin(math.pi*phase)**2 if 0.<phase<1. else 0.
            control.delta=torch.from_numpy(pulse*amp)
        cause=p.step(auto_reset=False,on_control=record)
        if cause:break
        state.advance(p,stats,feet,ball)
        if has_foot_contact(p,feet,ball):touch.append(p.physics_steps*dt)
    r=dict(cause=cause or 'evaluation_horizon',steps=p.physics_steps,first=stats['first'],post=stats['post'])
    r['goal']=bool(kicking_verified_success(cause,stats['first'] is not None,stats['post'],stats['first'],p.physics_steps*dt))
    st=np.array(states);r['max_predicted_tilt']=float(np.max(np.linalg.norm(st[(st[:,0]<first+.25),6:8]+.1*st[st[:,0]<first+.25][:,[10,9]]*[1,-1],axis=1)))
    if touch:
        ts=np.array(touch); separation=np.where(np.diff(ts)>.018)[0]
        release=ts[separation[0] if len(separation) else -1]+.04
        ix=min(np.searchsorted(st[:,0],release),len(st)-1)
        bx,by,vx,vy=st[ix,1:5];direction=np.array([7.-bx,-by]);vel=np.array([vx,vy]);r['speed']=float(np.linalg.norm(vel));r['release_error_deg']=float(np.rad2deg(np.arctan2(direction[0]*vel[1]-direction[1]*vel[0],direction@vel)))
    return r,dict(obs=np.stack(xs),initial=initial[0],delta=np.stack(amps),physical=st)
def run():
    torch.set_num_threads(1)
    ac=ROOT/'acquisition';p=StudentPlayback(ac/'latent-strong.pt',reset_mode='default').player
    ctrl=Act(p.policy);p.policy=ctrl
    feet={g for g,b in enumerate(p.model.geom_bodyid) if b in {p.model.body(k).id for k in p.cfg['asset']['foot_names']} and p.model.geom_contype[g]};ball=p.model.geom('soccer_ball').id
    rows=[json.loads(f.read_text()) for f in sorted((ac/'review').glob('*/latent-strong/[0-9]*.json'))]
    rows=[r for r in rows if r['layout'] in (10,11)]
    assert all(split_for(r['seed'],TEACHER)=='train' for r in rows)
    for row in rows:
        dest=D/'train'/str(row['seed']);dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():continue
        ctrl.delta.zero_();st=state.init(p,row);stop=max(0,math.floor((row['first_touch_s']-.34)/.02))*p.decimation
        while p.physics_steps<stop:
            assert not p.step(auto_reset=False);state.advance(p,st,feet,ball)
        snap=state.save_state(p);results={}
        for tag,u in [('base',np.zeros(22,dtype='f')),*actions().items()]:
            state.restore(p,snap);res,trace=suffix(p,ctrl,feet,ball,st.copy(),row,u)
            if tag=='base':
                assert res['cause']==row['terminal_cause'] and res['steps']==row['steps'] and abs(res['post']-row['post_touch_progress_m'])<1e-7
            results[tag]=res
            if tag=='base' or res['goal']:np.savez_compressed(dest/(tag+'.npz'),**trace)
            if res['goal']:break
        (dest/'result.json').write_text(json.dumps(dict(seed=row['seed'],layout=row['layout'],arms=results),indent=2))
        print(row['seed'],row['layout'],[(k,v['cause'],round(v.get('release_error_deg',0))) for k,v in results.items()],flush=True)
if __name__=='__main__':run()
