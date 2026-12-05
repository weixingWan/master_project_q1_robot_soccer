"""Audit the ordered failure chain on 96 balanced teacher training starts."""
import collections
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"kicking-training-audit-20261205-2216"
records=[]
for p in sorted((OLD/"coverage/attempts").glob("*.json")):
    a=json.loads(p.read_text())
    if a["cohort"]!="balanced": continue
    seed=a["seed"]
    if a["upright_goal"]:
        path=OLD/"coverage/online"/f"{seed}.npz"
        m=json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as src:
            obs=src["observations"]; xy=src["qpos"][:,:2]; ball=src["qpos"][:,29:31]
    else:
        ep=torch.load(OLD/"coverage/diagnostic_failures"/f"{seed}.pt",weights_only=False,map_location="cpu",mmap=True)
        m=ep["meta"];obs=ep["obs"].numpy();states=ep["states"].numpy();xy=states[:,:2];ball=states[:,79:81]
    case=m["initial_conditions"]; seen=np.flatnonzero(obs[:,8]>.5)
    dist=np.linalg.norm(xy-ball,axis=1)
    r=dict(seed=seed,layout=a["case"],distance=case["distance"],heading=case["heading_degrees"],outcome=m["termination"],
           goal=a["upright_goal"],fall=m["termination"]=="fall",early_fall=m["termination"]=="fall" and m["duration_s"]<2.,
           duration=m["duration_s"],first_seen=round(float(seen[0])*.02,3) if len(seen) else None,
           seen1=bool(len(seen) and seen[0]<50),ever_seen=bool(len(seen)),contact=m["contact"],
           sight_fraction=float(np.mean(obs[:,8]>.5)),first_touch=m["first_touch_s"],
           min_distance=float(min(dist)),approached=bool(float(dist[0]-min(dist))>=.2),walked=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
           reached=bool(min(dist)<=.28),effective=m["effective_kick"],post_progress=m["post_touch_max_progress_m"])
    records.append(r)
assert len(records)==96 and all(v==4 for v in collections.Counter(r["layout"] for r in records).values())
def summary(rows):
    fields=("early_fall","fall","seen1","ever_seen","reached","contact","effective","goal")
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in fields},ends=dict(collections.Counter(r["outcome"] for r in rows)))
groups={k: {str(v):summary([r for r in records if r[k]==v]) for v in sorted({r[k] for r in records})}
        for k in ("distance","heading","layout")}
out=dict(overall=summary(records),groups=groups,episodes=records)
(HERE/"teacher-failure-chain.json").write_text(json.dumps(out,indent=2)+"\n")
print(out["overall"],groups["distance"],groups["heading"])
