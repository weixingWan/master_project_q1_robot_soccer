"""Record unchanged acquisition approach prefixes for exact-onset preservation."""
import json
import numpy as np
from search import D, ROOT, state, StudentPlayback, torch
torch.set_num_threads(1)
p=StudentPlayback(ROOT/'acquisition/latent-strong.pt',reset_mode='default').player
out=D/'prefixes';out.mkdir(exist_ok=True)
for f in sorted((ROOT/'acquisition/review').glob('*/latent-strong/[0-9]*.json')):
    r=json.loads(f.read_text()); dest=out/f.with_suffix('.npz').name
    if dest.exists():continue
    state.init(p,r)
    seen=[];pad=[]
    def cap(o,h,a):
        seen.append(o)
        if not pad:pad.append(h.copy())
    hard=r['layout'] in (10,11)
    duration=r['first_touch_s']-.35 if hard else min(8.,(r['first_touch_s'] or 7.)+.8)
    while p.physics_steps*p.model.opt.timestep<duration:
        if p.step(auto_reset=False,on_control=cap):break
    np.savez_compressed(dest,obs=seen,initial=pad[0],layout=r['layout'])
