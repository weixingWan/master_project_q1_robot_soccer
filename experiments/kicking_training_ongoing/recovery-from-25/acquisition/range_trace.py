"""Audit visual confirmation, scanner shutoff, and renewed searches on real policy histories."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from panel import D,review
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback

class EndWindow(Exception):
    pass

tag=sys.argv[1]
protocol=json.loads((D/'range-fit.json').read_text())
gains=protocol['models'][tag]
torch.set_num_threads(1)
player=StudentPlayback(D/(tag+'.pt'),reset_mode='default').player
encoder=player.policy.policy.encoder
rows=protocol['early_encoder'];search=protocol['search_rows'];cont=protocol['continuation_rows']
results=[]
for layout,st in review.starts('screen'):
    if layout not in [10,11,22,23]:continue
    seen=[]
    def capture(obs,h,raw):
        seen.append(h.copy())
        if len(seen)>=160:raise EndWindow()
    original=player.step
    def step(*args,**kwargs):return original(*args,**kwargs,on_control=capture)
    player.step=step
    try:_kicking_episode(player,fixed_cases()[layout],st,duration_s=60.)
    except EndWindow:pass
    finally:player.step=original
    h=torch.from_numpy(np.stack(seen)).reshape(-1,50,79)
    with torch.inference_mode():
        a=encoder[:2](h.flatten(1));b=encoder[2](a)
        confidence=(a[:,rows[0]]-a[:,rows[1]])/2
        far=sum((a[:,rows[i]]-a[:,rows[i+1]])/2 for i in (2,4))
        scan=(F.elu(b[:,search[0]])-F.elu(b[:,search[1]]))/2
        near=(F.elu(b[:,cont[0]])-F.elu(b[:,cont[1]]))/2
        v=b[:,search[0]]-1+34*confidence
        shared_if_blind=(F.elu(v+1)-F.elu(v-1))*.5*gains['search']
        command=scan*gains['search']+near*gains['close_continuation']
        valid=(confidence>.8);far_frames=valid&(far>.8)
        cam=h[:100,0,8].bool()
        results.append(dict(seed=st['seed'],layout=layout,frames=len(h),delivered_2s=int(cam.sum()),
                            confirmed_frames=int(valid.sum()),far_confirmed_frames=int(far_frames.sum()),
                            confirmed_then_lost_reactivated=int(((valid.cumsum(0)>0)&(~valid)&(scan>.1)).sum()),
                            search_gain_before_far_handback=shared_if_blind[far_frames].tolist(),
                            actual_gain_after_far_handback=command[far_frames].tolist()))
review.dump(D/f'telemetry-{tag}.json',results)
print(tag,[(r['layout'],r['delivered_2s'],r['confirmed_frames'],r['far_confirmed_frames']) for r in results])
