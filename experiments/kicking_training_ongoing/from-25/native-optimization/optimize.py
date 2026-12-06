"""Two-sided episodic policy search over four contact-conditioned motor axes."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import numpy as np
import torch
from check import HERE,PARENT,evaluate

PAIRS=[("yaw-pos","yaw-neg"),("extend","retract"),("lateral-pos","lateral-neg"),("clearance","low-foot")]
torch.set_num_threads(1)

def build_clearance():
    saved=torch.load(PARENT,weights_only=True,map_location="cpu")
    basis=torch.from_numpy(np.load(HERE/"swing-basis.npy")).float()
    for name,amplitude in (("clearance",.46),("low-foot",-.46)):
        a={k:v.clone() for k,v in saved["actor"].items()}
        delta=torch.zeros((22,basis.shape[1]))
        for leg,j in enumerate((0,6)):
            # Flexing the hip and knee together allows ankle lift without a long straight-leg sweep.
            delta[j]+=-.70*amplitude*basis[leg]
            delta[j+3]+=amplitude*basis[leg]
            delta[j+4]+=-.55*amplitude*basis[leg]
        a["decoder.6.weight"]+=delta[:,:-1];a["decoder.6.bias"]+=delta[:,-1]
        torch.save({**saved,"actor":a},HERE/(name+".pt"))

def fitness(r):
    return (r["goals"]+.09*r["effective"]+.03*r["contact"]-.12*r["falls"])/r["n"]

def assess(pool,names,panel):
    return dict(zip(names,pool.map(evaluate,[(n,panel) for n in names])))

def read(panel,name):
    return json.loads((HERE/panel/name/"summary.json").read_text())

def combine(name,amounts):
    saved=torch.load(PARENT,weights_only=True,map_location="cpu")
    a={k:v.clone() for k,v in saved["actor"].items()}
    for (positive,_),amount in zip(PAIRS,amounts):
        other=torch.load(HERE/(positive+".pt"),weights_only=True,map_location="cpu")["actor"]
        for k in ("decoder.6.weight","decoder.6.bias"):
            a[k]+=float(amount)*(other[k]-saved["actor"][k])
    torch.save({**saved,"actor":a},HERE/(name+".pt"))

def ranking(r):
    return (r["goals"],-r["falls"],r["effective"],r["contact"])

if __name__=="__main__":
    build_clearance()
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        assess(pool,["clearance","low-foot"],"train")
        train={n:read("train",n) for n in ["parent"]+[v for pair in PAIRS for v in pair]}
        grad=np.array([fitness(train[a])-fitness(train[b]) for a,b in PAIRS])
        vector=.9*grad/max(.01,float(np.linalg.norm(grad)))
        combine("reward-update",vector)
        top=max((n for n in train if n!="parent"),key=lambda n:ranking(train[n]))
        train2=assess(pool,["parent",top,"reward-update"],"train2")
        # Freeze one contender even when a small training draw fails to separate it from the parent.
        choices=[n for n in train2 if n!="parent" and train2[n]["falls"]<=train2["parent"]["falls"]+2]
        result={"train":train,"finite_difference":grad.tolist(),"update":vector.tolist(),"train2":train2}
        if choices:
            best=max(choices,key=lambda n:ranking(train2[n]))
            result["frozen"]=best
            (HERE/"freeze.json").write_text(json.dumps(result,indent=2))
            focus=assess(pool,["parent",best],"focus")
            result["focus"]=focus
            if focus[best]["goals"]>focus["parent"]["goals"] and focus[best]["falls"]<=focus["parent"]["falls"]+1:
                broad=assess(pool,["parent",best],"all")
                result["all"]=broad
                if broad[best]["goals"]>=broad["parent"]["goals"] and broad[best]["falls"]<=broad["parent"]["falls"]+1:
                    result["status"]="Passed independent focus and all-layout checks"
                else:
                    result["status"]="Focused improvement insufficient for all-layout deployment"
            else:
                result["status"]="Holdout focused goals or falls insufficient"
        else:
            result["status"]="Rejected for focused training transfer"
        (HERE/"result.json").write_text(json.dumps(result,indent=2))
        print(result["status"],flush=True)
