"""Recover native positive foot paths from identical training resets."""
import mujoco
import numpy as np
import torch
from q1_soccer.play import StudentPlayback
from panel import P,e

torch.set_num_threads(1)
p=StudentPlayback(e.ORIG,reset_mode='default').player
feet=[p.model.body(n).id for n in p.cfg['asset']['foot_names']]
destination=P/'paired-reference';destination.mkdir(exist_ok=True)
attempts=[]
for layout,st in e.starts('fit'):
    old=e.read(P/'runs/fit/incumbent'/f"{st['seed']}.json");distance=old['initial_conditions']['base_case']['distance']
    if distance not in (.4,1.5) or old['first_strike']:continue
    file=destination/f"{st['seed']}.json"
    if not file.exists():
        raw=[];feet_xy=[];ball=[];legs=[]
        def capture(o,h,a):
            if len(raw)>=360:return
            raw.append(a);feet_xy.append(p.data.xpos[feet,:2].copy());ball.append(p.data.qpos[p.ball_addr:p.ball_addr+2].copy())
            current=[]
            for side,body in enumerate(feet):
                j=np.zeros((3,p.model.nv));mujoco.mj_jacBody(p.model,p.data,j,None,body)
                cols=p.vel_addrs[side*6:side*6+6]
                current.append(j[:2,cols].copy())
            legs.append(current)
        rec=e.episode(p,layout,st,capture);e.dump(file,rec)
        if rec['first_strike']:
            np.savez_compressed(file.with_suffix('.npz'),raw=raw,feet=feet_xy,ball=ball,jac=legs)
    out=e.read(file)
    attempts.append(dict(seed=st['seed'],distance=distance,incumbent=old['terminal_cause'],original=out['terminal_cause'],rescued=out['first_strike']))
e.dump(destination/'result.json',attempts);print('matched',len(attempts),'rescued',sum(r['rescued'] for r in attempts),flush=True)
