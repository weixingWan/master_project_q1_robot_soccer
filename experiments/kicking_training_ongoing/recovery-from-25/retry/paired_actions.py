"""Audit how the proposed recovery head commands the identical incumbent trajectories."""
from pathlib import Path
import json
import numpy as np
import torch
from panel import HERE
from q1_soccer.play import StudentPlayback
from expert.dataset import observation_history
player=StudentPlayback(HERE/'retry-phase-soft.pt',reset_mode='default').player
policy=player.policy.policy
records=[]
for f in sorted((HERE/'retry-fit/parent').glob("*.npz")):
    r=json.loads(f.with_suffix('.json').read_text())
    if not r['fall'] or not r['first_touch_s']:continue
    with np.load(f) as d:
        o=d['observations'];h=d['initial_history'];raw=d['raw_actions']
        first=int(r['first_touch_s']/.02)
        ix=np.arange(max(0,first-25),min(len(o),first+41))
        history=torch.tensor(np.stack([observation_history(o,j,h) for j in ix])).float()
        alternate=policy(history).numpy()
        lim=player.model.jnt_range[player.model.actuator_trnid[:,0]]
        def bounded(a):
            return (player.default_pos+np.clip(a,-1,1)*player.action_scale).clip(lim[:,0],lim[:,1])
        deviation=np.rad2deg(np.abs(bounded(alternate)-bounded(raw[ix]))).max(axis=1)
        records.append(dict(seed=r['seed'],max_before_deg=float(max(deviation[ix<first])),max_after_deg=float(max(deviation[ix>=first])),p90_after_deg=float(np.percentile(deviation[ix>=first],90))))
(HERE/'paired-actions.json').write_text(json.dumps(records,indent=2)+'\n')
print(records)
