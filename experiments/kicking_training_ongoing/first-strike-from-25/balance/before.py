"""Test earlier recovery on observed falls that the after-release intervention missed."""
import math
import numpy as np
import torch
from collect import D,PARENT,read,dump,state,bounds,StudentPlayback
import sys
sys.path.insert(0,str(D))
from demonstrate import Correction,advance
torch.set_num_threads(1)
p=StudentPlayback(PARENT,reset_mode='default').player;ctrl=Correction(p.policy);p.policy=ctrl;feet,ball=bounds(p)
d=np.load(D/'directions.npz')
modes={k:d[k].copy() for k in d};modes['continue']=-.5*d['settle']
rows=[read(f) for folder in ['learn/parent','prior/parent'] for f in sorted((D/folder).glob('[0-9]*.json'))]
for r in rows:
    if not (r['fall'] and r['first_touch_s']):continue
    dest=D/'before'/str(r['seed']);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():continue
    at=r['first_touch_s']-.16;stop=int(math.floor(at/.02))*p.decimation;at=stop*p.model.opt.timestep
    ctrl.direction=None;ctrl.amp=0.;st=state.init(p,r)
    while p.physics_steps<stop:
        assert not p.step(auto_reset=False);state.advance(p,st,feet,ball)
    snap=state.save_state(p);records={}
    for arm in ['parent','brake','bend','settle','continue']:
        state.restore(p,snap);ctrl.direction=None if arm=='parent' else torch.tensor(modes[arm]);rr,tr=advance(p,st.copy(),feet,ball,ctrl,r,arm,at)
        if arm=='parent':assert rr['cause']==r['terminal_cause'] and rr['steps']==r['steps'] and abs(rr['post']-r['post_touch_progress_m'])<1e-7
        records[arm]=rr
        if arm!='parent' and rr['cause']!='fall':np.savez_compressed(dest/(arm+'.npz'),**tr)
    dump(dest/'result.json',dict(seed=r['seed'],layout=r['layout'],records=records,onset=at,original_first_release=r['first_release']))
    print(r['seed'],r['layout'],[(k,x['cause']) for k,x in records.items()],flush=True)
