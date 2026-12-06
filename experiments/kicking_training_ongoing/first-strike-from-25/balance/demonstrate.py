"""Change the post-release continuation only, then follow the normal terminal rule."""
import math
import numpy as np
import torch
from collect import D,PARENT,HASH,state,read,dump,panels,bounds,StudentPlayback
from course_evaluation.runner import kicking_verified_success
from evaluate_q1 import has_foot_contact

class Correction(torch.nn.Module):
    def __init__(self,policy):
        super().__init__();self.policy=policy;self.direction=None;self.amp=0.
    def forward(self,o,h):
        if self.direction is None or self.amp==0:return self.policy(o,h)
        net=self.policy.policy
        return net.decoder(torch.cat([o,net.encoder(h.flatten(1))+self.amp*self.direction],1))
def advance(p,stats,feet,ball,ctrl,meta,arm,at):
    dt=p.model.opt.timestep;xs=[];ys=[];pad=[];cause=None;skips=[]
    duration=1.18
    def cb(o,h,a):
        if not pad:pad.append(h.copy())
        xs.append(o);ys.append(ctrl.amp)
    while p.physics_steps<round(60/dt):
        if p.physics_steps%p.decimation==0:
            elapsed=p.physics_steps*dt-at
            ctrl.amp=min(1.,max(0.,elapsed/.12))*min(1.,max(0.,(duration-elapsed)/.36)) if arm!='parent' else 0.
        cause=p.step(auto_reset=False,on_control=cb)
        if cause:break
        state.advance(p,stats,feet,ball)
    goal=bool(kicking_verified_success(cause,stats['first'] is not None,stats['post'],stats['first'],p.physics_steps*dt))
    return dict(cause=cause or 'evaluation_horizon',goal=goal,steps=p.physics_steps,post=stats['post'],first=stats['first']),dict(obs=np.array(xs),initial=pad[0],amp=np.array(ys,dtype='f'))
if __name__=='__main__':
    torch.set_num_threads(1)
    p=StudentPlayback(PARENT,reset_mode='default').player;ctrl=Correction(p.policy);p.policy=ctrl;feet,ball=bounds(p)
    arms=np.load(D/'directions.npz')
    rows=[read(f) for f in sorted([*(D/'learn/parent').glob('[0-9]*.json'),*(D/'prior/parent').glob('[0-9]*.json')])]
    for r in rows:
        rel=r['first_release']
        if not rel:continue
        eligible=r['terminal_cause']=='fall' or (r['terminal_cause']!='goal' and rel['speed']>=.65 and abs(rel['signed_heading_deg'])<28)
        if not eligible:continue
        dest=D/'pairs'/str(r['seed']);dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():continue
        st=state.init(p,r);at=rel['verified_free_s'];ctrl.direction=None;ctrl.amp=0.;stop=int(math.ceil(at/.02-1e-7))*p.decimation
        while p.physics_steps<stop:
            assert not p.step(auto_reset=False);state.advance(p,st,feet,ball)
        snap=state.save_state(p);records={}
        for arm in ['parent','brake','bend','settle']:
            state.restore(p,snap);ctrl.direction=None if arm=='parent' else torch.tensor(arms[arm]);rr,tr=advance(p,st.copy(),feet,ball,ctrl,r,arm,at)
            if arm=='parent':assert rr['cause']==r['terminal_cause'] and rr['steps']==r['steps'] and abs(rr['post']-r['post_touch_progress_m'])<1e-7
            records[arm]=rr
            if arm!='parent' and rr['goal']:np.savez_compressed(dest/(arm+'.npz'),**tr)
        dump(dest/'result.json',dict(seed=r['seed'],layout=r['layout'],records=records,first_release=rel))
        print(r['seed'],r['terminal_cause'],[(k,v['cause']) for k,v in records.items()],flush=True)
