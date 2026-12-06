"""Fit a course Actor to verified long reapproaches with balanced layout weights."""
from pathlib import Path
import json
from collections import defaultdict,Counter
import numpy as np
import torch
from scipy.linalg import eigh
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from q1_soccer.play import StudentPlayback
from panel import HERE,LOGS,INCUMBENT,HASH,digest,dump
rng=np.random.default_rng(16285)
p=StudentPlayback(INCUMBENT,reset_mode="default").player.policy.policy
groups=defaultdict(list)
for r in json.loads((HERE/'all-training-recoveries.json').read_text())['rows']:
    if not any(v['seed']==r['seed'] for v in groups[r['layout']]):groups[r['layout']].append(r)
xx=[];yy=[];w=[];train=[];tags=[];chosen=[]
def add(path,ix,weight,eligible,positive):
    with np.load(path) as d:
        o,ini=d['observations'],d['initial_history']
        raw=d['raw_actions'][ix] if positive else np.zeros((len(ix),22),'f')
        for j in range(0,len(ix),64):
            jj=ix[j:j+64];h=torch.tensor(np.stack([observation_history(o,int(k),ini) for k in jj])).float()
            z=p.decoder[:6](torch.cat([h[:,0],p.encoder(h.flatten(1))],1)); base=p.decoder[6](z).numpy()
            target=(raw[j:j+64]-base).clip(-1.,1.) if positive else raw[j:j+64]
            xx.append(z.numpy());yy.append(target);w.extend([weight]*len(jj));train.extend([eligible]*len(jj));tags.extend([positive]*len(jj))
for layout,rr in sorted(groups.items()):
    # Each observed layout has equal mass, with at most eight distinct start seeds.
    rg=[rr[i] for i in rng.permutation(len(rr))[:8]]
    for r in rg:
        path=LOGS/r['path'];best=max(r['retries'],key=lambda q:q['extra_separation_m'])
        a=best['end_bout_frame']+1;b=best['next_bout_frame']+5
        with np.load(path) as d:b=min(len(d['observations']),b)
        ix=np.linspace(a,b-1,min(96,b-a),dtype=int)
        # Whole-seed holdout used for diagnostics only. Native evaluation is on new starts.
        eligible=(r['seed']%7!=0)
        add(path,ix,1./len(rg)/len(ix),eligible,True)
        chosen.append(dict(seed=r['seed'],layout=layout,training=eligible,frames=len(ix),source=r['path']))
for file in sorted((HERE/'retry-fit/parent').glob('*.npz')):
    meta=json.loads(file.with_suffix('.json').read_text())
    with np.load(file) as d:n=len(d['observations'])
    stop=n if not meta['bouts'] else int(meta['first_touch_s']/.02)
    ix=np.unique(np.linspace(0,max(0,stop-1),min(stop,200),dtype=int))
    if len(ix):add(file,ix,1./24/len(ix),meta['seed']%7!=0,False)
x=np.vstack(xx).astype(float);y=np.vstack(yy).astype(float);wt=np.asarray(w);tt=np.array(train);pp=np.array(tags)
a=tt&~pp;b=tt&pp
mu=np.average(x[a],axis=0,weights=wt[a]);x-=mu
sd=np.sqrt(np.average(x[a]**2,axis=0,weights=wt[a])).clip(.02);x/=sd
def cov(sel):
    z=x[sel];v=wt[sel]/wt[sel].sum()
    return (z*v[:,None]).T@z
_,directions=eigh(cov(b),cov(a)+.10*np.eye(x.shape[1]))
basis=directions[:,-20:];u=x@basis
ww=np.where(pp,wt/wt[b].sum(),18*wt/wt[a].sum())
rr=Ridge(alpha=.10,fit_intercept=False).fit(u[tt],y[tt],sample_weight=ww[tt])
delta=rr.predict(u)
anchor95=float(np.percentile(np.max(np.abs(delta[~pp]),axis=1),95))
strength=min(.75,.012/max(anchor95,1e-9))
weight=(rr.coef_@basis.T)/sd;bias=-(weight@mu)
ck=torch.load(INCUMBENT,map_location='cpu',weights_only=True)
ck['actor']['decoder.6.weight']+=torch.tensor(weight*strength).float();ck['actor']['decoder.6.bias']+=torch.tensor(bias*strength).float()
out=HERE/'retry-balanced.pt';torch.save(ck,out)
rms=lambda z:float(np.mean(z**2)**.5)
dump(HERE/'balanced-fit.json',dict(parent=HASH,artifact_sha=digest(out),episodes=len(chosen),layout_counts=dict(Counter(r['layout'] for r in chosen)),training_frames=sum(b).item(),early_controls=sum(a).item(),strength=strength,anchor95_change=anchor95*strength,validation_goal_rmse_parent=rms(y[pp&~tt]),validation_goal_rmse_fit=rms((y-strength*delta)[pp&~tt]),episodes_consumed=chosen))
print(len(chosen),strength,anchor95*strength,rms(y[pp&~tt]),rms((y-strength*delta)[pp&~tt]),digest(out))
