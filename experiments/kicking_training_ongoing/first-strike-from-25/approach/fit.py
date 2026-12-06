"""Match pre-impact motor progression to successful goal-directed first strikes.

Only the standard decoder's last linear layer learns. Geometry and impact results
select the training demonstrations; inference uses the untouched causal encoder.
"""
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from expert.dataset import observation_history
from expert.collect import split_for
from panel import P,e
from q1_soccer.play import StudentPlayback

torch.set_num_threads(1)
rng=np.random.default_rng(18200123)
study=P.parent.parent/'kicking-full-goal-20261206'
old=study.parent/'kicking-from25';linux=study.parents[1]
teacher='66faa8a2e8c9f4064477d5cb422bb14265996343e462ee4424a648de6ce9d65e'
player=StudentPlayback(e.START,reset_mode='default').player
model=player.policy.policy
feet=[player.model.body(n).id for n in player.cfg['asset']['foot_names']]
def features(o,foot,ball,t,side,t0):
    other=1-side
    rot=np.array([[o[t,11],o[t,12]],[-o[t,12],o[t,11]]])
    target=o[t,9:11]/max(np.linalg.norm(o[t,9:11]),1.)
    leg=13+6*side
    return np.r_[target/.35,(rot@(ball[t]-foot[t,side]))/[.15,.12],
                 (rot@(foot[t,side]-foot[t,other]))/[.22,.14],
                 (rot@(foot[t,side]-foot[t-3,side]))/[.10,.07],
                 o[t,leg:leg+6]/[.45,.30,.30,.75,.55,.35],o[t,:2]/.22,(t0-t)/8.]
def foot_side(foot,ball,t):
    return int(np.linalg.norm(foot[t]-ball[t],axis=1).argmin())
refs=[[],[]]; demos=[];native=[];archivefiles={}
for row in e.read(study/'training-goals.json')['trajectories']:
    archivefiles[(row['seed'],row['trajectory'])]=study/row['trajectory']
for d in [old/'contact/training',old/'contact/training-near-right',study.parent/'kicking-recovery-from25/continuation/whole-goals']:
    for f in d.glob('[0-9]*.npz'):archivefiles[(int(f.stem),str(f))]=f
# Expand the successful direction library with course-training demonstrations at every heading.
groups={}
bank=study.parent/'kicking-assessment-collection'
for r in e.read(bank/'goals.json')['online']:
    m=e.read(linux/r['metadata'])
    if m['split']=='train':groups.setdefault(m['base_case_index'],[]).append(r)
for rows in groups.values():
    for k in rng.permutation(len(rows))[:9]:
        r=rows[k];archivefiles[(r['seed'],r['trajectory'])]=linux/r['trajectory']
def add_reference(seed,o,act,foot,ball,t0):
    if t0<24 or t0+5>=len(o):return
    side=foot_side(foot,ball,t0);entry=t0-22
    for dt in range(4,22,2):
        t=t0-dt
        refs[side].append((features(o,foot,ball,t,side,t0),seed,act[t]-act[entry],act[t+3]-act[t-2]))
for (seed,_),file in archivefiles.items():
    if split_for(seed,teacher)!='train':continue
    with np.load(file) as z:
        hits=np.flatnonzero(z['foot_ball_contact'].ravel())
        if not len(hits):continue
        q=z['qpos'];ball=q[:,player.ball_addr:player.ball_addr+2]
        cross=np.flatnonzero((ball[:,0]>7)&(abs(ball[:,1])<1.3))
        if not len(cross):continue
        before=hits[hits<10*cross[0]]
        if not len(before) or (np.diff(before)>=50).any():continue
        t0=int(before[0]//10);end=min(int(before[-1]//10)+3,len(q)-1)
        vel=z['qvel'][end,player.ball_vel_addr:player.ball_vel_addr+2]
        if vel[0]<.5:continue
        ray=ball[end,1]+(7.-ball[end,0])*vel[1]/vel[0]
        if abs(ray)>1.45:continue
        o=z['observations'];act=z['raw_actions'];ini=z['initial_history']
    if t0<24 or t0+5>=len(o):continue
    foot=np.zeros((len(o),2,2))
    for t in range(t0-26,t0+2):
        player.data.qpos[:]=q[t];mujoco.mj_kinematics(player.model,player.data)
        foot[t]=player.data.xpos[feet,:2]
    add_reference(seed,o,act,foot,ball,t0)
    demos.append((seed,o,ini,t0))
for file in sorted((P/'runs/fit/incumbent').glob('[0-9]*.json')):
    m=e.read(file)
    with np.load(file.with_suffix('.npz')) as z:o=z['observations'];ini=z['initial_history'];act=z['raw_actions'];foot=z['feet'];ball=z['ball']
    t0=round(m['first_touch_s']/.02) if m['first_touch_s'] is not None else None
    if t0 is not None:t0=min(t0,len(o)-6)
    if m['first_strike'] and m['release'].get('on_target') and m['release']['speed']>.5 and t0 is not None:
        add_reference(m['seed'],o,act,foot,ball,t0)
    native.append((m,o,ini,act,foot,ball,t0))
assert len(native)>=30 and min(len(r) for r in refs)>25
NN=[]
for group in refs:
    NN.append(NearestNeighbors(n_neighbors=min(48,len(group)),algorithm='brute').fit([r[0] for r in group]))
parts=[]
def append(seed,o,ini,t,phase,steer,weight):
    h=torch.tensor(np.stack([observation_history(o,int(i),ini) for i in t])).float()
    hidden=model.decoder[:-1](torch.cat((h[:,0],model.encoder(h.flatten(1))),1)).detach().numpy()
    parts.append((hidden,phase,steer,np.asarray(weight),np.full(len(t),seed)))
for seed,o,ini,t0 in demos:
    t=np.unique(np.r_[np.arange(0,min(32,len(o)),4),np.arange(t0-17,t0+1,4),rng.integers(len(o),size=17)])
    append(seed,o,ini,t,np.zeros((len(t),22)),np.zeros((len(t),22)),np.full(len(t),.65))
courses=[]
for m,o,ini,act,foot,ball,t0 in native:
    seed=m['seed'];dist=m['initial_conditions']['base_case']['distance']
    anchor=np.unique(np.r_[np.arange(0,min(42,len(o)),3),rng.integers(len(o),size=45)])
    if t0 is not None and t0>=23 and m['first_strike']:anchor=np.unique(np.r_[anchor,np.arange(t0-22,t0+2,2)])
    append(seed,o,ini,anchor,np.zeros((len(anchor),22)),np.zeros((len(anchor),22)),
           np.full(len(anchor),4. if m['first_strike'] or dist==.8 else 2.))
    if t0 is None or t0<24 or m['first_strike']:continue
    flight=m['release']
    if flight.get('on_target') and flight.get('speed',0.)>1.:continue
    side=foot_side(foot,ball,t0);leg=list(range(6*side,6*side+6))
    stance=list(range(6*(1-side),6*(1-side)+6));entry=t0-22
    frame=np.arange(entry+1,t0-2)
    x=np.stack([features(o,foot,ball,t,side,t0) for t in frame])
    dist_nn,ind=NN[side].kneighbors(x)
    phase=np.zeros((len(frame),22));steer=np.zeros_like(phase)
    for k,t in enumerate(frame):
        ids=[];used={seed}
        for dist2,i in zip(dist_nn[k],ind[k]):
            row=refs[side][i]
            if row[1] in used:continue
            used.add(row[1]);ids.append((dist2,row))
            if len(ids)==4:break
        ws=1/(.4+np.array([dr for dr,_ in ids]))**2;ws/=ws.sum()
        movement=sum(w*row[2] for w,(_,row) in zip(ws,ids))
        slope=sum(w*row[3] for w,(_,row) in zip(ws,ids))
        native_slope=(act[t+3]-act[t-2])/5.
        offset=.65*(movement-(act[t]-act[entry]))+.35*(slope-5*native_slope)
        delta_t=np.clip(np.dot(offset[leg],native_slope[leg])/(np.dot(native_slope[leg],native_slope[leg])+.008),-3.5,3.5)
        gain=np.sin(np.pi*(t-entry)/22.)**.75
        # Apply the goal demonstration's phase correction along this robot's own swing.
        phase[k,leg]=np.clip(delta_t*native_slope[leg],-.34,.34)*gain
        phase[k,stance]=np.clip(.18*delta_t*native_slope[stance],-.08,.08)*gain
        sidefix=np.clip(offset[leg]-delta_t*native_slope[leg],-.32,.32)
        steer[k,leg]=sidefix*np.array([.30,.70,.80,.25,.35,.55])*gain
        steer[k,13]=np.clip(offset[13],-.16,.16)*.35*gain
    append(seed,o,ini,frame,phase,steer,np.full(len(frame),28. if dist in (.4,1.5) else 15.))
    courses.append(dict(seed=seed,side=side,range=dist,target_phase_rms=float(np.sqrt(np.mean(phase**2))),target_steer_rms=float(np.sqrt(np.mean(steer**2)))))
X,Y,Z,W,S=[np.concatenate(z) for z in zip(*parts)]
active=(abs(Y).sum(1)+abs(Z).sum(1))>.001
holdset=set(sorted(set(S[active]),key=lambda s:hashlib.sha256(f'phase-{s}'.encode()).digest())[::5])
hold=np.isin(S,list(holdset))
train=~hold
def ridge(target):
    fit=Ridge(alpha=16.,fit_intercept=True).fit(X[train],target[train],sample_weight=W[train])
    return np.column_stack([fit.coef_,fit.intercept_])
phase=ridge(Y);steer=ridge(Z)
ck=torch.load(e.START,map_location='cpu',weights_only=True)
saved={};x1=np.column_stack([X,np.ones(len(X))])
for tag,a,b in [('swing-phase',1.0,0.),('swing-line',.7,.8),('swing-drive',1.65,1.35)]:
    coef=a*phase+b*steer;pred=x1@coef.T;target=a*Y+b*Z
    state=dict(ck['actor']);state['decoder.6.weight']=state['decoder.6.weight']+torch.tensor(coef[:,:-1]).float()
    state['decoder.6.bias']=state['decoder.6.bias']+torch.tensor(coef[:,-1]).float()
    path=P/(tag+'.pt');torch.save({**ck,'actor':state},path)
    saved[tag]=dict(phase=a,steer=b,sha256=e.digest(path),corrective_rms=float(np.sqrt(np.mean(pred[hold&active]**2))),
                    held_target_rms=float(np.sqrt(np.mean(target[hold&active]**2))),off_rms=float(np.sqrt(np.mean(pred[~active]**2))))
report=dict(source=e.H,native_episodes=len(native),ref_episodes=len(demos),native_missed_releases=len(courses),
            reference_windows=[len(r) for r in refs],holdout_native_starts=sorted(map(int,holdset)),matched=courses,models=saved)
e.dump(P/'fit.json',report);print({k:v for k,v in report.items() if k!='matched'},flush=True)
