import json
from pathlib import Path
import numpy as np,torch
from expert.dataset import observation_history
from q1_soccer.play import StudentPlayback
from panel import P,e
torch.set_num_threads(1)
player=StudentPlayback(e.START,reset_mode='default').player;net=player.policy.policy
rows=[]
for f in sorted((P/'runs/fit/incumbent').glob('[0-9]*.json')):
    m=e.read(f);z=np.load(f.with_suffix('.npz'));o=z['observations'];ini=z['initial_history']
    ticks=np.arange(min(len(o),170));h=torch.from_numpy(np.stack([observation_history(o,int(t),ini) for t in ticks]))
    a=net.encoder[:2](h.flatten(1));b=net.encoder[2:4](a)
    g=(b[:,113]-b[:,23])*.5
    cat=torch.cat((h[:,0],net.encoder[4](b)),1)
    raw=net.decoder(cat);ab=b.clone();ab[:,[113,23]]=0
    bare=net.decoder(torch.cat((h[:,0],net.encoder[4](ab)),1))
    vis=h[:,::2,8].sum(1)
    rows.append(dict(seed=m['seed'],layout=m['layout'],times=ticks.tolist(),g=g.tolist(),waist_delta=(raw[:,13]-bare[:,13]).tolist(),sight=vis.tolist()))
e.dump(P/'scan-audit.json',rows)
for r in rows:
 if r['layout'] in (4,5,10,11,22,23):
    x=np.array(r['g']);d=np.array(r['waist_delta']);print(r['seed'],r['layout'],[(round(float(x[s:s+5].mean()),2),round(float(d[s:s+5].mean()),2)) for s in [30,35,40,45,50]],flush=True)
