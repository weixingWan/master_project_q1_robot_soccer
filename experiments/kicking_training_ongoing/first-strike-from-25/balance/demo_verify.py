"""Count actual first-strike goals after the learned support interventions on the recorded starts."""
import numpy as np
import torch
from collect import D,PARENT,read,dump,StudentPlayback
from panel import ev
import sys
sys.path.insert(0,str(D))
from demonstrate import Correction
torch.set_num_threads(1)
p=StudentPlayback(PARENT,reset_mode='default').player;policy=Correction(p.policy);p.policy=policy
directions=np.load(D/'directions.npz');rows=[]
for f in sorted((D/'before').glob('*/result.json')):
    trial=read(f);seed=trial['seed'];arms=trial['records']
    src=next(g for folder in ['learn/parent','prior/parent'] for g in (D/folder).glob(str(seed)+'.json'))
    r=read(src);st=dict(seed=seed,case_id='private',**{k:r['initial_conditions'][k] for k in ('position_offset_xy_m','yaw_offset_deg')});at=trial['onset']
    for arm in [k for k,v in arms.items() if v['goal']]:
        policy.direction=torch.tensor(-.5*directions['settle'] if arm=='continue' else directions[arm]);policy.amp=0.
        original=policy.forward
        def scheduled(o,h):
            elapsed=p.physics_steps*p.model.opt.timestep-at
            policy.amp=np.clip(elapsed/.12,0,1)*np.clip((1.18-elapsed)/.36,0,1)
            return original(o,h)
        policy.forward=scheduled
        try:res=ev.episode(p,trial['layout'],st)
        finally:policy.forward=original
        assert res['steps']==arms[arm]['steps'] and res['verified_success']
        rows.append(dict(seed=seed,layout=r['layout'],arm=arm,first_strike=res['first_strike'],first_strike_030=res['first_strike_030'],release=res['release'],
                         parent_first_touch_s=r['first_touch_s'],corrected_first_touch_s=res['first_touch_s'],parent_release=r['first_release'],parent=r['terminal_cause']))
dump(D/'demo-verified.json',rows);print(rows)
