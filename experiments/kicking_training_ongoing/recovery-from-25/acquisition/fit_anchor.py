"""Learn a camera reacquisition signal and route it through the protected Actor's latent gait.

The encoder learns on whole-seed groups. Its output passes through the unmodified
course decoder so the commanded joints remain a coordinated function of the body state.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panel import D,OLD,review

torch.set_num_threads(1);torch.manual_seed(843221)
RNG=np.random.default_rng(38480)
SOURCE=review.INCUMBENT;assert review.digest(SOURCE)==review.HASH
archive=OLD.parent/'kicking-full-goal-20261206'
lanes=json.loads((archive/'native_rl/routed.json').read_text())['lanes']
net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
saved=torch.load(SOURCE,weights_only=True,map_location='cpu');net.load_state_dict(saved['actor'])
sys.path.insert(0,str(OLD/'contact'))
from gaze_policy import waist_delta
def lp(p):return json.loads(p.read_text())

# Features can be computed by simple weighted sums of the 50 causal input frames.
rows=[]
def feat(entries):
    x=torch.zeros(50,79)
    for t,j,v in entries:x[t,j]+=v
    rows.append(x.flatten())
def avg(lags,col,sign=1.):
    return [(i,col,sign/len(lags)) for i in lags]
for l in (range(0,12,2),range(12,28,2),range(28,48,2)):
    feat(avg(l,8))
for l in (range(0,12,2),range(14,36,2)):
    for col in (0,1,3,4,5,26,48,70):feat(avg(l,col))
# Yaw progress and horizontal head pose changes; no absolute field site or ball truth.
for col in (11,12):feat(avg(range(0,8,2),col)+avg(range(26,42,2),col,-1))
M=torch.stack(rows)
episodes={}
for row in lp(archive/'training-goals.json')['trajectories']:
    episodes[(row['seed'],row['trajectory'])]=(row['seed'],row['layout'],archive/row['trajectory'],False)
for tag in ('training','training-near-right'):
    f=OLD/'contact'/tag
    for seed,layout in lp(f/'manifest.json')['goals']:episodes[(seed,tag)]=(seed,layout,f/(str(seed)+'.npz'),True)
# Teacher goals: specially include teacher approaches that reach the ball from near and
# long +60, for which the corrective turn should hand back when sightings become stable.
bins={}
for row in lp(archive/'native_rl/strike-data.json'):
    n=row['layout']
    if n in (4,5,10,11,16,17,22,23):bins.setdefault(n,[]).append(row)
for n,rr in bins.items():
    for row in rr[:12]:
        f=archive.parents[1]/row['trajectory']
        episodes[(row['seed'],str(f))]=(row['seed'],n,f,False)
all_seeds=sorted({s for s,*_ in episodes.values()},key=lambda n:hashlib.sha256(f'search-state-{n}'.encode()).digest())
hold=set(all_seeds[::6])
# Sample densely during the first approach and include the full trajectory to learn a handback.
items=[]
for seed,layout,path,dem in episodes.values():
    with np.load(path) as e:o=e['observations'];pad=e['initial_history']
    t=np.unique(np.r_[np.arange(min(len(o),190),step=3),RNG.integers(len(o),size=48)])
    h=torch.from_numpy(np.stack([observation_history(o,int(i),pad) for i in t]))
    flat=h.flatten(1);x=flat@M.T
    e0=net.encoder[:2](flat);e1=net.encoder[2:4](e0);z=net.encoder[4](e1)
    u=net.decoder(torch.cat((h[:,0],z),1))
    y=waist_delta(h[:,0],h,u)
    bearing=3.0*(-h[:,0,10]-.23*h[:,0,9])
    angular=(F.elu(bearing+1)-F.elu(bearing-1))*.5
    # Explicit recent ball measurements and recent robot history provide the learner's cues.
    # Training stratum labels weight the reference target only, never go into the Actor.
    valid=(layout in (10,11)) & (t<200)
    target=np.where(valid,(-y.numpy()).clip(0,.79),0.)
    items.append([x,angular,1+e0[:,lanes[0]].mean(1),e0,e1,z,h[:,0],
                  torch.from_numpy(target).float(),torch.full((len(t),),layout),torch.tensor(t),
                  torch.full((len(t),),seed),torch.full((len(t),),dem)])
X,ang,clock,e0,e1,z,obs,y,L,T,S,dem=[torch.cat(col) for col in zip(*items)]
del items
tr=~torch.isin(S,torch.tensor(sorted(hold)));active=y>.08
near=(L==10)|(L==11);other=~near
mu=X[tr].mean(0);sd=X[tr].std(0).clamp_min(.035);x=(X-mu)/sd

# Use the frozen course encoder's entire first layer to preserve its off-task gait.
# Fit only a saturating scalar discriminator on existing causal history features.
from sklearn.linear_model import LogisticRegression
U0=e0
mu=U0[tr].mean(0);sd=U0[tr].std(0).clamp_min(.11);u=(U0-mu)/sd
fitidx=(tr & ((T<201) | (torch.arange(len(T))%4==0))).nonzero().flatten()
clf=LogisticRegression(C=.003,max_iter=600,class_weight='balanced').fit(u[fitidx],(y[fitidx]>.15))
w=nn.Parameter(torch.tensor(clf.coef_[0],dtype=torch.float32))
inter=nn.Parameter(torch.tensor(clf.intercept_[0],dtype=torch.float32))
opt=torch.optim.Adam([w,inter],lr=.0005)
trgroups=[tr&active,tr&near&~active,tr&~near&(L%6>=4),tr&~near]
which=[v.nonzero().flatten() for v in trgroups]
def compute(idx):
    val=u[idx]@w+inter-30*clock[idx]
    return .5*(F.elu(val+1)-F.elu(val-1))
best=None
for i in range(1301):
    idx=torch.cat([v[torch.randint(len(v),(n,))] for v,n in zip(which,(80,100,160,130))])
    pred=.79*compute(idx)
    off=(~near[idx]).float()
    loss=((pred-y[idx]).square()*(1+4*off)).mean()+.0004*w.square().sum()
    opt.zero_grad();loss.backward();opt.step()
    if i%50==0:
        with torch.no_grad():
            err=.79*compute(torch.arange(len(T)))-y
            stats=[float(err[v].square().mean().sqrt()) for v in [~tr&active,~tr&other,~tr&(T<26)]]
            merit=stats[0]+3*stats[1]+3*stats[2]
            if best is None or merit<best[0]:
                best=merit,i,stats,w.detach().clone(),inter.detach().clone()
with torch.no_grad():w.copy_(best[3]);inter.copy_(best[4])
g=compute(torch.arange(len(T))).detach()
# Fit one motor latent to the actual native successful action correction. Preserve all
# uncommanded joints with explicit supervised targets and protect the existing launch latent.
idx=(tr & active & (g>.10)).nonzero().flatten()
cpu=z.shape[1];delta=nn.Parameter(torch.zeros(cpu)); delta.data[lanes[2]]=0.
opt=torch.optim.Adam([delta],lr=.018)
baseinput=lambda ix,zz: torch.cat((obs[ix],zz),1)
before=net.decoder(baseinput(idx,z[idx])).detach()
for i in range(1200):
    j=torch.randint(len(idx),(128,));ii=idx[j]
    diff=net.decoder(baseinput(ii,z[ii]+g[ii,None]*delta))-before[j]
    err=diff.clone();err[:,13]+=y[ii]
    loss=(err[:,13].square().mean()+18*torch.cat((err[:,:13],err[:,14:]),1).square().mean()+.0001*delta.square().sum())
    opt.zero_grad();loss.backward();delta.grad[lanes[2]]=0;opt.step()
delta=delta.detach()
def reserve(feats,down,n,protect):
    q=feats[tr].double();mean=q.mean(0);q-=mean
    cov=q.T@q/len(q);eye=torch.eye(len(mean))
    inv=torch.linalg.inv(cov+.0007*eye)
    rank=(down.weight.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
    rem=[j for j in rank if j not in protect][:n];keep=[j for j in range(len(mean)) if j not in rem]
    coef=torch.linalg.solve(cov[keep][:,keep]+.00005*torch.eye(len(keep)),cov[keep][:,rem]).float()
    bias=mean[rem].float()-mean[keep].float()@coef;old=down.weight[:,rem].clone()
    down.weight[:,keep]+=old@coef.T;down.bias+=old@bias;down.weight[:,rem]=0
    return rem

middle=reserve(e1,net.encoder[4],2,[lanes[1]])
b,c=net.encoder[2],net.encoder[4]
for i,offset in zip(middle,[1.,-1.]):
    b.weight[i]=w.detach()/sd
    b.weight[i,lanes[0]]-=30./len(lanes[0])
    b.bias[i]=inter.detach()-(w.detach()/sd)@mu-30.+offset
report=dict(source_sha=review.HASH,seeds=len(set(S[tr].tolist())),holdout_seeds=sorted(hold),
            frames=len(X),train_active=int((active&tr).sum()),fit_epoch=best[1],holdout_waist_errors=best[2],
            calibration_episodes=len(episodes),active_latent_frames=len(idx),latent_norm=float(delta.norm()),families={})
assert torch.equal(net.decoder[6].weight,saved['actor']['decoder.6.weight'])
for name,factor in [('anchor-soft',.65),('anchor-full',1.),('anchor-strong',1.32)]:
    c.weight[:,middle[0]]=delta*factor*.5;c.weight[:,middle[1]]=delta*factor*(-.5)
    saved['actor']=net.state_dict();out=D/(name+'.pt');torch.save(saved,out)
    report['families'][name]=dict(factor=factor,sha256=review.digest(out))
review.dump(D/'anchor-fit.json',report);print(report,flush=True)
