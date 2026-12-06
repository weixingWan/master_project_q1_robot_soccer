"""Distill sensor-only active search, visual range handback, and reacquisition.

Before three delayed, distinct camera deliveries, a shared search uses the fitted
acquisition motor latent. After confirmation only the near continuation may act.
Both branches hand back to the gait when the trained search detector turns off.
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panel import D,OLD,review

torch.set_num_threads(1)
rng=np.random.default_rng(16129100)
assert review.digest(review.INCUMBENT)==review.HASH
source=D/'anchor-strong.pt'
receipt=json.loads((D/'anchor-fit.json').read_text())
assert review.digest(source)==receipt['families']['anchor-strong']['sha256']
checkpoint=torch.load(source,map_location='cpu',weights_only=True)
net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
net.load_state_dict(checkpoint['actor'])
encoder=net.encoder
archive=OLD.parent/'kicking-full-goal-20261206'
clock=json.loads((archive/'native_rl/routed.json').read_text())['lanes']
holdout=set(receipt['holdout_seeds'])
files=[(r['seed'],archive/r['trajectory']) for r in json.loads((archive/'training-goals.json').read_text())['trajectories']]
for tag in ('training','training-near-right'):
    folder=OLD/'contact'/tag
    files.extend((seed,folder/f'{seed}.npz') for seed,_ in json.loads((folder/'manifest.json').read_text())['goals'])
# Long-range and close-right approaches from the independently recorded teacher-training archive.
used={}
for row in json.loads((archive/'native_rl/strike-data.json').read_text()):
    layout=row['layout']
    if layout in [10,11,16,17,22,23] and used.get(layout,0)<10:
        files.append((row['seed'],archive.parents[1]/row['trajectory']))
        used[layout]=used.get(layout,0)+1
rows0=[];rows1=[];deltas=[]
for seed,path in files:
    if seed in holdout:continue
    with np.load(path) as f:o=f['observations'];initial=f['initial_history']
    times=np.unique(np.r_[np.arange(0,min(190,len(o)),5),rng.integers(len(o),size=26)])
    h=torch.from_numpy(np.stack([observation_history(o,int(t),initial) for t in times]))
    a=encoder[:2](h.flatten(1));b=encoder[2:4](a)
    rows0.append(a);rows1.append(b)
    delivered=h[:,0:42:2,6:9]
    num=delivered[:,:,2].sum(1)
    true=(delivered[:,:,:2].norm(dim=2)).sum(1)/num.clamp_min(1)
    projections=torch.stack([delivered[:,:,0],.5*delivered[:,:,0]-.8660254*delivered[:,:,1]])
    approx=projections.sum(2).amax(0)/num.clamp_min(1)
    ii=(num>=3)
    deltas.extend((approx[ii]-true[ii]).tolist())
def reserve(rows,down,num,protected):
    z=torch.cat(rows).double();mu=z.mean(0);z-=mu
    cov=z.T@z/len(z)
    inv=torch.linalg.inv(cov+.0007*torch.eye(len(mu)))
    order=(down.weight.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
    free=[i for i in order if i not in protected][:num]
    keep=[i for i in range(len(mu)) if i not in [*free,*protected]]
    coeff=torch.linalg.solve(cov[keep][:,keep]+.00005*torch.eye(len(keep)),cov[keep][:,free]).float()
    bias=mu[free].float()-mu[keep].float()@coeff
    old=down.weight[:,free].clone()
    down.weight[:,keep]+=old@coeff.T
    down.bias+=old@bias
    down.weight[:,free]=0
    return free
# The positive/negative ELU pair shares all source coefficients and differs only by bias.
middle=sorted([55,58],key=lambda i:-float(encoder[2].bias[i]))
assert abs(float(encoder[2].bias[middle[0]]-encoder[2].bias[middle[1]])-2)<.0001
delta=(encoder[4].weight[:,middle[0]]-encoder[4].weight[:,middle[1]])/1.32
new=reserve(rows1,encoder[4],2,{*middle,clock[1]})
freed=reserve(rows0,encoder[2],6,set(clock[0]))
a,b,c=encoder[0],encoder[2],encoder[4]
score=b.weight[middle[0]].clone();offset=b.bias[middle[0]].item()-1.
# Perpendicular projections cover ahead and right-forward bearings without world position.
# Missed deliveries have zero xy. Every other history item is a distinct sensor delivery.
lag=list(range(0,42,2))
specs=[(0.,0.,5.,-12.5),(2.1,0.,-2.1*1.38,-2.1*3.25),
       (2.1*.5,-2.1*.8660254,-2.1*1.38,-2.1*3.25)]
for j,(wx,wy,wvis,bias) in enumerate(specs):
    for i,off in zip(freed[2*j:2*j+2],[1.,-1.]):
        a.weight[i].zero_()
        for t in lag:
            a.weight[i,79*t+6]=wx
            a.weight[i,79*t+7]=wy
            a.weight[i,79*t+8]=wvis
        a.bias[i]=bias+off
def pairwire(ids,confirmed,far,intercept):
    for i,step in zip(ids,[1.,-1.]):
        b.weight[i]=score;b.bias[i]=offset+intercept+step
        for ids2,coefficient in [(freed[:2],confirmed),(freed[2:4],far),(freed[4:],far)]:
            b.weight[i,ids2]=torch.tensor([coefficient/2,-coefficient/2])
pairwire(middle,-34.,0.,0.)
pairwire(new,34.,-34.,-34.-1.4)
meta=dict(parent=review.HASH,source=str(source),fit=receipt['families']['anchor-strong'],fit_episodes=len(rows0),
          fit_frames=sum(len(z) for z in rows0),sensor_lags=lag,raw_inputs=[6,7,8],
          confirmed_at_three_distinct_deliveries=True,range_evidence='accumulated projections above 1.38 m; margin 3.25 m aggregated',
          recent_window_s=.84,close_continuation_score_penalty=1.4,
          range_projection_median_error_m=float(np.median(deltas)),range_projection_p90_abs_error_m=float(np.quantile(np.abs(deltas),.9)),
          early_encoder=freed,search_rows=middle,continuation_rows=new,models={})
for tag,search,continue_gain in [('ranged-shared',.96,.45),('ranged-reach',1.30,.70)]:
    for ids,scale in [(middle,search),(new,continue_gain)]:
        c.weight[:,ids[0]]=delta*scale*.5
        c.weight[:,ids[1]]=-delta*scale*.5
    checkpoint['actor']=net.state_dict()
    out=D/(tag+'.pt');torch.save(checkpoint,out)
    meta['models'][tag]=dict(search=search,close_continuation=continue_gain,sha256=review.digest(out))
review.dump(D/'range-fit.json',meta)
print(meta,flush=True)
