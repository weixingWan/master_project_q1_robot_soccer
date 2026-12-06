"""Measure whether the single-gravity reset detector reactivates during ordinary gait."""
import json
import numpy as np
from panels import HERE,STUDY,atomic
rows=json.loads((STUDY/"native_rl/strike-data.json").read_text())
out={}
for row in rows:
    if not row["offline_holdout"]:continue
    p=HERE.parents[2]/row["trajectory"]
    with np.load(p) as z:g=z["observations"][:,2]
    t=np.arange(50,len(g))
    if not len(t):continue
    def val(lags):
        v=-(2**20)*(1+g[t[:,None]-np.array(lags)])
        return np.expm1(np.minimum(0.,v))+np.maximum(0.,v)
    d=(val([12,25,37,43])-val([8,16,24,28])).mean(1)
    group=out.setdefault(str(row["layout"]//6),dict(frames=0,active=0,positive=0,negative=0,episodes=0,episodes_with_reactivation=0,max_magnitude=0.))
    group["frames"]+=len(d);group["active"]+=int((abs(d)>.01).sum());group["positive"]+=int((d>.01).sum())
    group["negative"]+=int((d<-.01).sum());group["episodes"]+=1
    group["episodes_with_reactivation"]+=int((abs(d)>.01).any());group["max_magnitude"]=max(group["max_magnitude"],float(np.max(abs(d))))
atomic(HERE/"late-clock-audit.json",out);print(out)
