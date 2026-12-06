import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
logs=here.parents[1]
fit=json.loads((here/"supervised-fit.json").read_text())["source_episodes"]
teacher={r["seed"]:logs.parent/r["trajectory"] for r in json.loads((logs/"kicking-assessment-collection/goals.json").read_text())['online']}
archive=logs/"kicking-full-goal-20261206"
original={}
for r in json.loads((archive/"training-goals.json").read_text())['trajectories']:original.setdefault((r["seed"],r["layout"]),[]).append(archive/r['trajectory'])
out=[]
for r in fit:
    p=teacher[r["seed"]] if r["teacher"] else original[r["seed"],r["layout"]].pop(0)
    if r["retry_bouts"]<2:continue
    with np.load(p) as d:
        c=np.flatnonzero(d["foot_ball_contact"].any(1));q=d["qpos"]
        b=q[:-1,29:31];v=d["qvel"][:-1,28:30]
        goal=np.flatnonzero((b[:,0]>7)&(np.abs(b[:,1])<1.3));stop=goal[0] if len(goal) else len(b)
        entries=c[np.r_[True,np.diff(c)>5]];entries=entries[entries<stop]
        evidence=[]
        for first,k in zip(entries,entries[1:]):
            a=int(c[c<k][-1]);k=int(k)
            if k-a<25:continue
            dist=np.linalg.norm(q[a:k+1,:2]-b[a:k+1],axis=1)
            rebound=float(dist.max()-max(dist[0],dist[-1]))
            dv=float(np.linalg.norm(v[k:min(k+10,len(v))]-v[k-1],axis=1).max())
            evidence.append([round((k-a)*.02,3),round(rebound,3),round(dv,3)])
        out.append(dict(seed=r["seed"],layout=r["layout"],teacher=r["teacher"],long=evidence))
(here/"historical-repeat.json").write_text(json.dumps(out,indent=2)+"\n")
long=[r for r in out if len(r["long"])]
true=[r for r in long if any(b>=.1 and c>=.2 for _,b,c in r["long"])]
print(len(out),"repeated;",len(long),"with >=.5s spacing;",len(true),"with >=0.1m reapproach and +/-(0.2m/s) ball speed change",true[:4])
