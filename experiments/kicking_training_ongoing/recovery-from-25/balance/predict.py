"""Teach the Actor to anticipate its projected tilt from legal current proprioception."""
import json
import numpy as np
import torch
from sklearn.linear_model import Ridge
from screen import HERE,review
parts=[]
for f in sorted((HERE/'states').glob('*.npz')):
    ep=np.load(f);o=ep['obs']
    r=json.loads(f.with_suffix('.json').read_text())
    # Rising downward/pitch momentum receives more lead, while nominal walking remains a zero-change anchor.
    for t in range(3,len(o)-5,2):
        prev=o[t,:2];risk=np.clip((max(abs(prev[1])/.23,abs(prev[0])/.49,abs(o[t,3])/3,abs(o[t,4])/3)-.55)*1.4,0,1)
        delta=(o[t+4,:2]-prev)*risk
        parts.append((o[t],delta,int(f.stem)))
x,y,s=[np.stack(a) for a in zip(*parts)]
ids=np.r_[0:6,13:79]
xx=x[:,ids];mu=xx.mean(0);sd=np.maximum(.06,xx.std(0));z=(xx-mu)/sd
held=np.isin(s,np.unique(s)[::5]);regs=[]
for alpha in (100,400,1200):
    rr=Ridge(alpha=alpha).fit(z[~held],y[~held])
    regs.append((float(np.mean((rr.predict(z[held])-y[held])**2)),alpha))
reg=Ridge(alpha=min(regs)[1]).fit(z,y)
c=reg.coef_/sd;b=reg.intercept_-c@mu
ck=torch.load(review.INCUMBENT,weights_only=True,map_location='cpu')
for name,ratio in (('tilt-anticipate',.65),('tilt-anticipate-small',.26)):
    state={k:v.clone() for k,v in ck['actor'].items()}
    W=ck['actor']['decoder.0.weight'][:,:2]
    state['decoder.0.weight'][:,ids]+=ratio*(W@torch.from_numpy(c.T.copy()).T)
    state['decoder.0.bias']+=ratio*W@torch.from_numpy(b)
    torch.save({**ck,'actor':state},HERE/(name+'.pt'))
report=dict(source=review.HASH,starts=len(np.unique(s)),frames=len(y),holdout_mse=regs,
            holdout_mse_identity=float((y[held]**2).mean()),projection=ids.tolist())
review.dump(HERE/'predict.json',report);print(report)
