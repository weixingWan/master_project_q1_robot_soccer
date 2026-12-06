"""Distill successful second-strike trajectories and fit late corrective movements."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import yaml
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

from panel import HERE,LOGS,INCUMBENT,HASH,digest,dump

def read(p):return json.loads(p.read_text())
torch.manual_seed(16242)
torch.set_num_threads(1)
rng=np.random.default_rng(16242)
assert digest(INCUMBENT)==HASH
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
model=VisionPolicy(cfg).eval().requires_grad_(False)
checkpoint=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
model.load_state_dict(checkpoint["actor"])
dec=model.decoder
origin=LOGS/"kicking-assessment-collection"
episodes={}
for r in read(origin/"goals.json")["online"]:
    m=read(LOGS.parent/r["metadata"])
    layout=m["base_case_index"]%24
    assert m["split"]=="train" and m["verified_success"]
    episodes.setdefault(layout,[]).append((r["seed"],LOGS.parent/r["trajectory"],True))
archive=LOGS/"kicking-full-goal-20261206"
episodes={k:[ls[i] for i in rng.permutation(len(ls))[:90 if k in (8,9,10,11) else 32]] for k,ls in episodes.items()}
for r in read(archive/"training-goals.json")["trajectories"]:
    episodes.setdefault(r["layout"],[]).append((r["seed"],archive/r["trajectory"],False))
# Never give different collecting controllers at the same start to different folds.
X=[];Y=[];H=[];T=[];phase=[];validation=[];trajid=[]
log=[]
for layout,files in sorted(episodes.items()):
    for seed,p,teacher in files:
        with np.load(p) as z:
            o=z["observations"];ini=z["initial_history"];raw=z["raw_actions"]
            contact=z["foot_ball_contact"].any(1); ids=np.flatnonzero(contact)
            if not len(ids):continue
            ball=z["qpos"][:-1,29:31]
            if len(ball)!=len(o):raise RuntimeError("Unexpected qpos")
            first_cross=np.flatnonzero((ball[:,0]>7)&(np.abs(ball[:,1])<1.3))
            end=int(first_cross[0]) if len(first_cross) else len(o)
            entries=ids[np.r_[True,np.diff(ids)>5]]
            entries=entries[entries<end];n=len(entries)
            if not n:continue
            retry_times=np.zeros(len(o),bool)
            if n>1:
                # Post-contact reorientation and every subsequent approach through last strike.
                retry_times[entries[0]+1:min(end,entries[-1]+11)]=True
            eligible=np.flatnonzero(retry_times)
            act=rng.choice(eligible,size=min(80,len(eligible)),replace=False) if len(eligible) else []
            support=np.unique(np.r_[np.arange(0,min(50,len(o)),6),np.linspace(0,len(o)-1,40,dtype=int),
                                    np.clip(entries[:,None]+np.arange(-10,10,2),0,len(o)-1).flatten()])
            tt=np.unique(np.r_[support,np.asarray(act,int)])
            window=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in tt])).float()
            inp=torch.cat([window[:,0],model.encoder(window.flatten(1))],1)
            x=dec[:4](inp);h=dec[4:6](x);y=(torch.from_numpy(raw[tt])-dec[6](h)).clamp(-1.3,1.3)
            pos=retry_times[tt];y[~pos]=0.
            X.append(x.numpy());H.append(h.numpy());Y.append(y.numpy())
            T.extend(tt.tolist());phase.extend(pos.tolist());validation.extend([int(seed)%7==0]*len(tt));trajid.extend([seed]*len(tt))
            log.append(dict(seed=int(seed),layout=layout,teacher=teacher,retry_bouts=n,is_holdout=int(seed)%7==0))
X=np.concatenate(X);Y=np.concatenate(Y);H=np.concatenate(H)
p=np.asarray(phase);v=np.asarray(validation);t=np.asarray(T);seeds=np.asarray(trajid)
fit=~v
# Weight the demonstrated recovery more than ubiquitous routine gait.
weight=np.where(p,3.0,np.where(t<50,2.5,1.0))
def rms(x):return float(np.mean(np.square(x,dtype=np.float64))**.5)
# A low-rank action residual controls the numerical size of changes outside the skill.
reg=Ridge(alpha=400.).fit(H[fit],Y[fit],sample_weight=weight[fit])
pred=reg.predict(H)
files={}
for n,s in (("retry-linear-soft",.4),("retry-linear",.85)):
    ck=torch.load(INCUMBENT,weights_only=True,map_location="cpu")
    ck["actor"]["decoder.6.weight"]+=torch.from_numpy(reg.coef_).float()*s
    ck["actor"]["decoder.6.bias"]+=torch.from_numpy(reg.intercept_).float()*s
    dest=HERE/(n+".pt");torch.save(ck,dest)
    files[n]=dict(sha256=digest(dest),retry_rmse=rms((pred*s-Y)[p&v]),anchor_rms=rms(pred[v&~p]*s))
# Four smooth gates specialized to observed approach/retry state using the existing
# penultimate representation. Each gate is representable by exactly two standard ELUs.
x=torch.from_numpy(X);h=torch.from_numpy(H);target=torch.from_numpy(Y);w=torch.tensor(weight,dtype=torch.float32)
mu=x[fit].mean(0);sd=x[fit].std(0).clamp_min(.08);xx=(x-mu)/sd
rank=4
pca=PCA(n_components=rank,random_state=2026).fit(Y[fit&p])
out=torch.nn.Parameter(torch.from_numpy(pca.components_.astype("f")).T.clone()*.4)
cf=torch.nn.Parameter(torch.randn(rank,xx.shape[1])*.01);bias=torch.nn.Parameter(torch.full((rank,),-1.))
opt=torch.optim.Adam([cf,bias,out],lr=.005)
f=torch.tensor(fit);pp=torch.tensor(p);vv=torch.tensor(v)
a=torch.where(pp&f)[0];b=torch.where(~pp&f)[0];early=torch.where(~pp&f&torch.tensor(t<50))[0]
def predict(i):
    linear=F.linear(xx[i],cf,bias)
    sigmoid=.5*(F.elu(linear+1)-F.elu(linear-1))
    return sigmoid@out.T
best=None
for i in range(1201):
    if i%100==0:
        with torch.no_grad():
            yp=predict(torch.where(vv&pp)[0]);yn=predict(torch.where(vv&~pp)[0])
            r=rms((yp-target[vv&pp]).numpy());z=rms(yn.numpy())
            score=r+1.6*z
            if best is None or score<best[0]:best=(score,i,cf.detach().clone(),bias.detach().clone(),out.detach().clone(),r,z)
    ids=torch.cat([a[torch.randint(len(a),(104,))],b[torch.randint(len(b),(150,))],early[torch.randint(len(early),(46,))]])
    y=predict(ids);loss=(y-target[ids]).square().mean()+1e-5*cf.square().mean()
    opt.zero_grad();loss.backward();opt.step()
_,i,coeff,bb,dir_,r,z=best
# Linear regression compresses only the eight old hidden channels we replace.
ht=h[fit].double();mean=ht.mean(0);ht-=mean
cov=ht.T@ht/len(ht);iv=torch.linalg.inv(cov+.0005*torch.eye(cov.shape[0]))
protected=read(archive/"native_rl/routed.json")["lanes"][5]
priority=(dec[6].weight.norm(dim=0)/iv.diag().sqrt()).argsort().tolist()
lanes=[k for k in priority if k not in protected][:rank*2]
kept=[k for k in range(len(mean)) if k not in lanes]
co=torch.linalg.solve(cov[kept][:,kept]+.00005*torch.eye(len(kept)),cov[kept][:,lanes]).float()
inter=(mean[lanes].float()-mean[kept].float()@co)
original=dec[6].weight[:,lanes].clone()
for n,s in (("retry-phase-soft",.55),("retry-phase",1.)):
    ck=torch.load(INCUMBENT,weights_only=True,map_location="cpu");state=ck['actor']
    k4="decoder.4.weight";k6="decoder.6.weight"
    state[k6][:,kept]+=original@co.T
    state["decoder.6.bias"]+=original@inter
    absolute_coef=coeff/sd;absolute_bias=bb-absolute_coef@mu
    for k in range(rank):
        idx=lanes[2*k:2*k+2]
        state[k4][idx]=absolute_coef[k]
        state["decoder.4.bias"][idx]=absolute_bias[k]+torch.tensor([1.,-1.])
        state[k6][:,idx]=s*dir_[:,k:k+1]@torch.tensor([[.5,-.5]])
    dest=HERE/(n+".pt");torch.save(ck,dest)
    model.load_state_dict(state)
    out=model.decoder[4:](x)
    original_actions=F.linear(h,checkpoint["actor"][k6],checkpoint["actor"]["decoder.6.bias"])
    delta=out-original_actions
    files[n]=dict(sha256=digest(dest),retry_rmse=rms((delta[vv&pp]-target[vv&pp]).numpy()),anchor_rms=rms(delta[vv&~pp].numpy()))
dump(HERE/"supervised-fit.json",dict(parent_sha256=HASH,episodes=len(log),unique_starts=len(set(seeds.tolist())),rows=len(x),
    train_retry_frames=int(sum(fit&p)),heldout_retry_frames=int(sum(v&p)),retry_episodes=sum(s['retry_bouts']>1 for s in log),
    true_distinct_retry_episodes=len({s['seed'] for s in log if s['retry_bouts']>1}),heldout_parent_retry_error=rms(Y[p&v]),epoch=i,gate_lanes=lanes,
    models=files,source_episodes=log))
print("trained",len(log),"episodes,",sum(s['retry_bouts']>1 for s in log),"with repeat bouts;",files,flush=True)
