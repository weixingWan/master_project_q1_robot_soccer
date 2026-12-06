"""Attenuate only the original blind-search latent after an unsuccessful initial scan.

A duplicate padding clock gives one exact first-layer channel. The new feature
uses leg/torso phase and distinct camera sightings only. Its scalar contribution
to the two search logits is always nonpositive, so it cannot amplify their gate.
"""
import json
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from expert.dataset import observation_history
from q1_soccer.play import StudentPlayback
from panel import P,e

torch.set_num_threads(1);torch.manual_seed(186249)
p=StudentPlayback(e.START,reset_mode='default').player;net=p.policy.policy;E=net.encoder
rows=[]
def avg(times,col):
    v=torch.zeros(50,79);v[list(times),col]=1/len(times);return v.flatten()
for lag in (range(0,8,2),range(12,26,2),range(28,40,2),range(42,50,2)):
    for col in (0,1,5,13,16,19,22,26,39,45,48):rows.append(avg(lag,col))
M=torch.stack(rows)
# Visibility at alternate ticks counts distinct 40 ms deliveries.
V=torch.stack([avg(range(0,12,2),8)*6,avg(range(12,36,2),8)*12])
rescued={r['seed'] for r in e.read(P/'paired-reference/result.json') if r['rescued']}
fitfolder=P/'runs/fit/incumbent'
archive=P.parents[1]/'kicking-from25/contact'
samples=[];rng=np.random.default_rng(1842200)
def append(o,ini,seed,layout,rescue,touch,success):
    ix=np.unique(np.r_[np.arange(0,min(len(o),100),2),rng.integers(len(o),size=32),np.arange(100,min(len(o),170),6)])
    h=torch.from_numpy(np.stack([observation_history(o,int(t),ini) for t in ix]));flat=h.flatten(1)
    x=flat@M.T;vis=flat@V.T
    b=E[2](E[:2](flat));v=b[:,113]-1.;g=(F.elu(v+1)-F.elu(v-1))*.5
    # Successful original first strikes supply labels for the interval when the
    # current approach is still blind. Sighted and ordinary successful frames are preservation targets.
    phase=np.clip((ix-34)/9.,0,1.)*np.clip((touch+4-ix)/7.,0,1.) if rescue else np.zeros(len(ix))
    stop=torch.tensor(phase).float()*torch.exp(-1.5*vis.sum(1))
    samples.append((x,vis,v,g,stop,torch.tensor(ix),torch.full((len(ix),),seed),
                    torch.full((len(ix),),layout),torch.full((len(ix),),success)))
for f in sorted(fitfolder.glob('[0-9]*.json')):
    r=e.read(f);seed=r['seed']
    with np.load(f.with_suffix('.npz')) as z:o=z['observations'];ini=z['initial_history']
    touch=round(e.read(P/'paired-reference'/f.name)['first_touch_s']/.02) if seed in rescued else 0
    append(o,ini,seed,r['layout'],seed in rescued,touch,r['first_strike'])
for subset in ('training','training-near-right'):
    folder=archive/subset
    for seed,layout in e.read(folder/'manifest.json')['goals']:
        with np.load(folder/f'{seed}.npz') as z:o=z['observations'];ini=z['initial_history']
        append(o,ini,seed,layout,False,0,True)
X,N,v,G,stop,T,S,L,succeeded=[torch.cat(x) for x in zip(*samples)]
active=(G*stop>.015)
positives=sorted(set(S[active].tolist()));assert len(positives)>=3
# Hold an entire effect-bearing close rescue and other entire starts out of fitting.
offseeds=sorted(set(S[~active].tolist())-set(positives))
hold={positives[-1],*offseeds[::6]}
tr=~torch.isin(S,torch.tensor(sorted(hold)))
mu=X[tr].mean(0);sd=X[tr].std(0).clamp_min(.045);x=(X-mu)/sd
clf=LogisticRegression(C=.05,max_iter=400,class_weight='balanced').fit(x[tr],active[tr])
w=torch.nn.Parameter(torch.tensor(clf.coef_[0],dtype=torch.float32))
bias=torch.nn.Parameter(torch.tensor(float(clf.intercept_[0])-1.,dtype=torch.float32))
# More sightings can only reduce inhibition, independent of the pose features.
camera=torch.tensor([1.80,.85]);strength=3.7
def predict(idx,scale=1.):
    score=x[idx]@w+bias-N[idx]@camera
    inhibit=strength*(1.+F.elu(score))
    shifted=v[idx]-scale*inhibit
    return .5*(F.elu(shifted+1)-F.elu(shifted-1))
ids=[(tr&mask).nonzero().flatten() for mask in (active,(G>.04)&~active&(T<34),(G>.04)&~active&(L%6>=4),~active)]
best=None;opt=torch.optim.Adam([w,bias],lr=.009)
target=G*(1-.95*stop)
for it in range(901):
    ix=torch.cat([group[torch.randint(len(group),(n,))] for group,n in zip(ids,(68,70,95,80))])
    y=predict(ix);loss=(y-target[ix]).square().mean()+.00003*w.square().sum()
    opt.zero_grad();loss.backward();opt.step()
    if it%30==0:
        with torch.no_grad():
            p1=predict(torch.arange(len(S)));err=p1-target
            groups=[(~tr)&active,(~tr)&~active&(G>.04)&(L%6>=4),(~tr)&(T<34)&(G>.04)]
            stat=[float(err[z].square().mean().sqrt()) for z in groups]
            merit=stat[0]+1.5*stat[1]+1.5*stat[2]
            if best is None or merit<best[0]:best=merit,it,stat,w.clone(),bias.clone()
with torch.no_grad():w.copy_(best[3]);bias.copy_(best[4])
A,B,C=E[0],E[2],E[4]
assert torch.equal(A.weight[189],A.weight[793]) and torch.equal(A.bias[189],A.bias[793])
assert torch.equal(B.weight[113],B.weight[23]) and torch.equal(C.weight[:,113],-C.weight[:,23])
# Reserve the duplicate exactly, without regressing or deleting any backbone function.
B.weight[:,189]+=B.weight[:,793];B.weight[:,793]=0.
A.weight[793]=w.detach()/sd@M-camera@V;A.bias[793]=bias.detach()-(w.detach()/sd)@mu
saved={}
ck=torch.load(e.START,map_location='cpu',weights_only=True)
original_bias=B.bias[[113,23]].clone()
for tag,gain in [('handback-gentle',.65),('handback-full',1.25)]:
    k=strength*gain;B.weight[[113,23],793]=-k;B.bias[[113,23]]=original_bias-k
    path=P/(tag+'.pt');torch.save({**ck,'actor':net.state_dict()},path)
    with torch.no_grad():g1=predict(torch.arange(len(S)),gain)
    assert (g1<=G+1e-5).all()
    groups={}
    for name,z in [('matched_blind',active),('early_search',(T<34)&(G>.04)),('close_right_control',((L==10)|(L==11))&(G>.04)),('far_right_control',((L==22)|(L==23))&(G>.04))]:
        groups[name]=dict(n=int(z.sum()),source=float(G[z].mean()),new=float(g1[z].mean()))
    saved[tag]=dict(sha256=e.digest(path),gain=gain,observed=groups)
e.dump(P/'handback-fit.json',dict(parent=e.H,search_ports=[113,23],duplicate_clock=[189,793],effect_seeds=positives,held_effect_seed=positives[-1],
    trained_on_native_rescues=len(rescued),fit_epoch=best[1],holdout_gate_rmse=best[2],legal_features='projected gravity, yaw rate, measured leg/waist position and velocity, delivered visibility counts',models=saved))
print(saved,flush=True)
