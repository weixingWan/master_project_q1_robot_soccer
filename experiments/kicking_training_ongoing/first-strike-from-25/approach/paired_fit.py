"""Train a task-space swing placement correction on matched native first-strike rescues."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
import torch
from expert.dataset import observation_history
from q1_soccer.play import StudentPlayback
from panel import P,e

torch.set_num_threads(1)
rng=np.random.default_rng(18210043)
p=StudentPlayback(e.START,reset_mode='default').player;model=p.policy.policy
swing_scale=np.broadcast_to(np.asarray(p.action_scale),(22,))
pairs=e.read(P/'paired-reference/result.json')
parts=[];shield=[];rep=[]
def hidden(o,ini,times):
    h=torch.from_numpy(np.stack([observation_history(o,int(t),ini) for t in times]))
    return model.decoder[:-1](torch.cat((h[:,0],model.encoder(h.flatten(1))),1)).detach().numpy()
def add(o,ini,t,y,weights,protect=False):
    a=hidden(o,ini,t);g=np.column_stack([a,np.ones(len(a))])
    parts.append((g,y,np.full(len(a),weights)))
    if protect:shield.append(g)
for f in sorted((P/'runs/fit/incumbent').glob('[0-9]*.json')):
    m=e.read(f);ds=m['initial_conditions']['base_case']['distance']
    with np.load(f.with_suffix('.npz')) as z:o=z['observations'];ini=z['initial_history']
    tm=np.unique(np.r_[np.arange(0,min(len(o),52),3),rng.integers(len(o),size=38)])
    add(o,ini,tm,np.zeros((len(tm),22)),4. if m['first_strike'] else .8)
    if m['first_strike'] and m['layout'] in [10,11,22,23]:
        tm=np.arange(0,min(len(o),int(m['first_touch_s']/.02)),2)
        add(o,ini,tm,np.zeros((len(tm),22)),8.,True)
old=P.parents[1]/'kicking-from25/contact/training-near-right'
for f in sorted(old.glob('*.npz')):
    with np.load(f) as z:
        o=z['observations'];ini=z['initial_history'];touch=np.flatnonzero(z['foot_ball_contact'].any(1))[0]
    tm=np.arange(0,min(len(o),touch),4);add(o,ini,tm,np.zeros((len(tm),22)),2.,True)
for pair in pairs:
    if not pair['rescued']:continue
    seed=pair['seed'];f=P/'paired-reference'/f'{seed}.json';ref=e.read(f)
    with np.load(f.with_suffix('.npz')) as r:pos=r['feet'];bf=r['ball'];jac=r['jac'];ur=r['raw']
    jf=P/'runs/fit/incumbent'/f'{seed}.npz'
    with np.load(jf) as z:o=z['observations'];ini=z['initial_history'];u=z['raw_actions'];foot=z['feet'];ball=z['ball']
    first=int(round(ref['first_touch_s']/.02))
    if first>=min(len(pos),len(foot))-3 or first<20:continue
    side=int(np.linalg.norm(pos[first]-bf[first],axis=1).argmin());leg=slice(side*6,(side+1)*6)
    ticks=np.arange(max(4,first-25),first-2)
    target=np.zeros((len(ticks),22));error_size=[]
    for i,t in enumerate(ticks):
        # Target the rescued swing foot's path relative to the same ball, including
        # a 40 ms velocity lead. Limit the desired displacement before solving IK.
        delta=(pos[t+2,side]-bf[t+2])-(foot[t+2,side]-ball[t+2])
        error_size.append(float(np.linalg.norm(delta)))
        delta*=min(1.,.04/max(1e-8,np.linalg.norm(delta)))
        J=jac[t,side]
        dq=J.T@np.linalg.solve(J@J.T+.006*np.eye(2),delta)
        command=np.clip(dq/swing_scale[leg],-.34,.34)
        movement=np.clip((ur[t,leg]-ur[ticks[0],leg])-(u[t,leg]-u[ticks[0],leg]),-.28,.28)
        target[i,leg]=(.8*command+.2*movement)*np.sin(np.pi*(t-first+26)/26.)**.8
    add(o,ini,ticks,target,45.)
    rep.append(dict(seed=seed,range=pair['distance'],side=side,median_swing_foot_mismatch_m=float(np.median(error_size)),target_rms=float(np.sqrt(np.mean(target**2)))))
if not rep:
    e.dump(P/'paired-fit.json',dict(source=e.H,rescues=0,models={}))
    raise SystemExit(0)
X,Y,W=[np.concatenate(z) for z in zip(*parts)]
shield=np.concatenate(shield);_,sv,vt=np.linalg.svd(shield,full_matrices=True)
rank=min(34,int(np.searchsorted(np.cumsum(sv**2)/sum(sv**2),.997))+1)
null=vt[rank:].T
reg=Ridge(alpha=6.,fit_intercept=False).fit(X@null,Y,sample_weight=W)
dq=reg.coef_@null.T
ck=torch.load(e.START,map_location='cpu',weights_only=True);base=ck['actor']
def last(state):return np.column_stack([state['decoder.6.weight'].numpy(),state['decoder.6.bias'].numpy()])
old=last(torch.load(P/'swing-line.pt',map_location='cpu',weights_only=True)['actor'])-last(base)
saved={}
for tag,delta in [('paired-placement',1.2*dq),('paired-line',1.45*dq+.8*old@null@null.T)]:
    state=dict(base);state['decoder.6.weight']=base['decoder.6.weight']+torch.tensor(delta[:,:-1]).float()
    state['decoder.6.bias']=base['decoder.6.bias']+torch.tensor(delta[:,-1]).float()
    out=P/(tag+'.pt');torch.save({**ck,'actor':state},out)
    saved[tag]=dict(sha256=e.digest(out),protected_close_action_rms=float(np.sqrt(np.mean((shield@delta.T)**2))),
                    active_action_rms=float(np.sqrt(np.mean((X[W==45]@delta.T)**2))))
e.dump(P/'paired-fit.json',dict(source=e.H,matched_rescues=rep,protected_space_rank=rank,
                              protected_space_energy=float(sum(sv[:rank]**2)/sum(sv**2)),models=saved))
print(rep,saved,flush=True)
