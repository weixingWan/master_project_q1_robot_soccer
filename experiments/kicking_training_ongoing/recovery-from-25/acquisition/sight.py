"""Observe the first two seconds on existing training starts without advancing the RNG."""
import sys
import numpy as np
import torch
from panel import D,review
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback

class EndWindow(Exception):
    pass

torch.set_num_threads(1)
for tag in sys.argv[1:]:
    ckpt=review.INCUMBENT if tag=='frozen' else D/(tag+'.pt')
    player=StudentPlayback(ckpt,reset_mode='default').player
    result=[]
    for layout,st in review.starts('screen'):
        if layout not in [10,11,22,23]:continue
        seen=[]
        def capture(obs,h,raw):
            seen.append(int(obs[8]>.5))
            if len(seen)==100:raise EndWindow()
        orig=player.step
        def step(*args,**kwargs):return orig(*args,**kwargs,on_control=capture)
        player.step=step
        try:_kicking_episode(player,fixed_cases()[layout],st,duration_s=60.)
        except EndWindow:pass
        finally:player.step=orig
        result.append(dict(layout=layout,seed=st['seed'],frames=len(seen),sightings=sum(seen),
                           first_sight_s=.02*seen.index(1) if 1 in seen else None))
    review.dump(D/('sight-'+tag+'.json'),result)
    print(tag,[(group,[r['sightings'] for r in result if r['layout'] in layouts]) for group,layouts in [('close',[10,11]),('far',[22,23])]],flush=True)
