"""Fit turn guidance with complete kick returns, with a bilateral gait as a control."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from review import INCUMBENT,HASH,digest,dump,evaluate
from envs.q1 import mirror_joints,mirror_observations

# (angular target rotation, lateral gain, angular-velocity prediction in seconds).
PARAMS={"frozen":(0,1,0),"anticipate":(0,1,.14),"lag":(0,1,-.14),
        "turn-in":(0,1.55,0),"turn-out":(0,.60,0),
        "aim-left":(9.,1,0),"aim-right":(-9.,1,0),"mirror":(0,1,0)}
def weights(name):
    if name=="frozen":return INCUMBENT
    target=HERE/f"{name}.pt"
    if target.exists():return target
    saved=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
    a=saved["actor"]
    enc=a["encoder.0.weight"].view(-1,50,79)
    dec=a["decoder.0.weight"][:,:79]
    if name=="mirror":
        for w in (enc,dec):w.copy_(mirror_observations(w))
        a["decoder.6.weight"]=mirror_joints(a["decoder.6.weight"].T).T.contiguous()
        a["decoder.6.bias"]=mirror_joints(a["decoder.6.bias"])
    else:
        deg,gain,turn=PARAMS[name]
        theta=math.radians(deg)
        m=torch.eye(79)
        m[9,9]=math.cos(theta);m[9,10]=-math.sin(theta)
        m[10,9]=math.sin(theta);m[10,10]=gain*math.cos(theta)
        # Goal range is usually several metres. A positive yaw rotates the target to the robot's right.
        m[10,5]=-7.*turn
        for w in (enc,dec):w.copy_(w@m)
    temp=target.with_suffix(".tmp")
    torch.save(saved,temp);temp.replace(target)
    return target

def run(job):
    panel,name=job
    return evaluate(panel,name,weights(name))

if __name__=="__main__":
    torch.set_num_threads(1)
    assert digest(INCUMBENT)==HASH
    dump(HERE/"protocol.json",dict(parent=HASH,parameters=PARAMS,training="12 hash-train 0.8 m starts per proposal",
         validation="Up to three highest training-goal proposals evaluated on 30 independent starts across all distances.",
         choice="More 0.8 m goals than incumbent, at least as many total goals and at most one extra fall on validation. Resort by focus goals then total goals, falls."))
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        names=list(PARAMS)
        train=dict(zip(names,pool.map(run,[("aim-train",n) for n in names])))
        baseline=train["frozen"]
        priority=sorted(names[1:],key=lambda n:(-train[n]["goals"],train[n]["falls"],-train[n]["effective"],n))
        shortlist=[n for n in priority if train[n]["goals"]>=baseline["goals"] and train[n]["goals"]>0][:3]
        active=["frozen",*shortlist]
        valid=dict(zip(active,pool.map(run,[("aim-dev",n) for n in active])))
        b=valid["frozen"]
        eligible=[n for n in shortlist if valid[n]["by_distance"]["0.8"]["goals"]>b["by_distance"]["0.8"]["goals"]
                  and valid[n]["goals"]>=b["goals"] and valid[n]["falls"]<=b["falls"]+1]
        best=min(eligible,key=lambda n:(-valid[n]["by_distance"]["0.8"]["goals"],-valid[n]["goals"],valid[n]["falls"],n)) if eligible else None
        dump(HERE/"selection.json",dict(train=train,validation=valid,selected=best))
