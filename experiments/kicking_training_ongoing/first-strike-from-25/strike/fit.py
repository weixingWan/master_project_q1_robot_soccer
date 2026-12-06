"""Learn the two feet's first-strike phases from complete training goals; keep the policy portable."""
import numpy as np,torch,mujoco
from collections import defaultdict,Counter
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from panel import *
rng=np.random.default_rng(183315)
p=StudentPlayback(BASE,reset_mode='default').player; model=p.policy.policy
feet=[p.model.body(n).id for n in p.cfg['asset']['foot_names']]
gids=[[g for g,b in enumerate(p.model.geom_bodyid) if b==i and p.model.geom_contype[g]] for i in feet]
archive=L/'kicking-assessment-collection';groups=defaultdict(list)
for r in read(archive/'goals.json')['online']:
    m=read(L.parent/r['metadata']);assert m['split']=='train' and m['verified_success']
    groups[m['base_case_index']%24].append((r['seed'],L.parent/r['trajectory']))
inputs=[];targets=[];weights=[];fold=[];all_labels=[]
def add(o,ini,first,side,seed,layout,amplitude=1.):
    # Peak 100 ms before impact, return to zero by 60 ms afterwards.
    f=np.arange(len(o));s=np.clip((f-first+13)/16,0.,1.)
    pulse=np.sin(np.pi*s)**2 if first>=0 else np.zeros(len(o))
    ts=np.unique(np.r_[np.linspace(0,len(o)-1,min(40,len(o)),dtype=int),np.arange(0,min(len(o),45),3),np.arange(max(0,first-23),min(len(o),first+15)) if first>=0 else np.empty(0,int)])
    y=np.zeros((len(ts),6),'f')
    if first>=0:
        gate=pulse[ts];bearing=o[ts,10]/np.maximum(.1,np.linalg.norm(o[ts,9:11],axis=1))
        y[:,side]=gate;y[:,2+side]=gate*bearing;y[:,4+side]=gate*np.abs(bearing)
    for ids in np.array_split(np.arange(len(ts)),max(1,int(np.ceil(len(ts)/64)))):
        ss=ts[ids];h=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in ss])).float()
        h=model.decoder[:6](torch.cat([h[:,0],model.encoder(h.flatten(1))],1))
        inputs.append(h.numpy());targets.append(y[ids]);weights.extend((amplitude*np.where(pulse[ss]>.04,2.,1.)).tolist());fold.extend([seed%7==0]*len(ss))
    all_labels.append(dict(seed=seed,layout=layout,side=side,first=first))
for l,seq in groups.items():
    for ix in rng.permutation(len(seq))[:22 if l in (6,7,8,9,10,11,22,23) else 10]:
        seed,file=seq[ix]
        with np.load(file) as d:
            c=np.flatnonzero(d['foot_ball_contact'].any(1))
            if not len(c):continue
            k=int(c[0]);p.data.qpos[:]=d['qpos'][min(k+1,len(d['qpos'])-1)]
            mujoco.mj_forward(p.model,p.data)
            ball_xy=p.data.geom_xpos[p.model.geom('soccer_ball').id]
            side=int(np.argmin([min(np.linalg.norm(p.data.geom_xpos[g]-ball_xy) for g in side) for side in gids]))
            add(d['observations'],d['initial_history'],k,side,int(seed),l)
for panel in ('mini','other'):
    for file in sorted((H/'runs'/panel/'parent').glob('*.npz')):
        r=read(file.with_suffix('.json'))
        with np.load(file) as d:add(d['observations'],d['initial_history'],int(r['first_touch_s']/.02) if r['first_side'] is not None else -1,r['first_side'],r['seed'],r['layout'],2.)
X=np.vstack(inputs);Y=np.vstack(targets);w=np.array(weights);v=np.array(fold);mu=X[~v].mean(0);sd=np.maximum(X[~v].std(0),.04);u=(X-mu)/sd
# A linear head in the native last-layer features can be compiled exactly into the actor.
rr=Ridge(alpha=160.).fit(u[~v],Y[~v],sample_weight=w[~v]);coef=rr.coef_/sd;inter=rr.intercept_-coef@mu
D=rr.predict(u);active=(Y[:,:2].max(1)>.4);inactive=(Y[:,:2].max(1)<.02)
np.savez(H/'phase-head.npz',coef=coef,inter=inter)
dump(H/'phase-fit.json',dict(episodes=len(all_labels),labels=all_labels,examples=len(X),first_side_counts=dict(Counter(str(r['side']) for r in all_labels)),active_holdout=len(D[v&active]),inactive_holdout=len(D[v&inactive]),holdout_active_pred=float(np.mean(D[v&active,:2].max(1))),holdout_off_pred=float(np.mean(abs(D[v&inactive,:2]).max(1))),median_on_wave=float(np.median(D[v&active,:2].max(1)))))
print(len(all_labels),float(D[v&active,:2].max(1).mean()),float(abs(D[v&inactive,:2]).max(1).mean()))
