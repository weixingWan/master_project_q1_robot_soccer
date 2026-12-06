"""Test whether the legal gated policy reproduces the demonstrator's rescued episodes."""
import json
import sys
import numpy as np
import torch
from search import D,ROOT,state
from evaluate_q1 import fixed_cases
from course_evaluation.runner import _kicking_episode
from q1_soccer.play import StudentPlayback
torch.set_num_threads(1)
tag=sys.argv[1] if len(sys.argv)>1 else 'steer'
candidate=StudentPlayback(D/(tag+'.pt'),reset_mode='default').player
areas=json.loads((D/'fit.json').read_text())['reserved_lanes']
rows=[]
seeds={int(f.parent.name) for f in (D/'train').glob('*/rotateL.npz')}
basegoals=[int(f.parent.name) for f in sorted((D/'train').glob('*/result.json')) if json.loads(f.read_text())['arms']['base']['goal']]
for seed in sorted(seeds|set(basegoals[:3])):
    f=next((ROOT/'acquisition/review').glob(f'*/latent-strong/{seed}.json'))
    src=json.loads(f.read_text());st=dict(seed=seed,case_id='private',**{k:src['initial_conditions'][k] for k in ('position_offset_xy_m','yaw_offset_deg')})
    es=[]; current=[]
    def hook(module,i,o):
        a,b=o[0,areas];es.append(float(.5*(a-b)))
    h=candidate.policy.policy.decoder[5].register_forward_hook(hook)
    try:res=_kicking_episode(candidate,fixed_cases()[src['layout']],st,duration_s=60.)
    finally:h.remove()
    arr=np.asarray(es);idx=np.flatnonzero(arr>.15);expected=src['first_touch_s']-.30
    rows.append(dict(seed=seed,layout=src['layout'],original=src['terminal_cause'],demonstrator='goal',student=res['terminal_cause'],student_first_touch_s=res['first_touch_s'],parent_first_touch_s=src['first_touch_s'],expected_bridge_start=expected,first_trigger_s=round(idx[0]*.02,2) if len(idx) else None,pre_event_peak=float(arr[:max(1,int(expected/.02)-2)].max()),pulse_peak=float(arr[max(0,int(expected/.02)):int((expected+.38)/.02)].max())))
    print(rows[-1],flush=True)
(D/('transfer.json' if tag=='steer' else 'transfer-'+tag+'.json')).write_text(json.dumps(rows,indent=2,default=lambda x:x.item()))
