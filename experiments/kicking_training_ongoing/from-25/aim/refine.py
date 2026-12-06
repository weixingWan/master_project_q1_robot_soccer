"""Bounded second training generation for aiming gain, launch duration and physical camera steering."""
import json
from pathlib import Path
import sys
import torch
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import INCUMBENT,HASH,digest,dump,evaluate
torch.set_num_threads(1)
root=D.parent
settings={"frozen":(1.,False,False),"turn-in":(1.55,False,False),
          "turn-modest":(1.28,False,False),"turn-strong":(1.9,False,False),
          "turn-and-wait":(1.55,True,False),"turn-and-see":(1.55,False,True),
          "wait-and-see":(1.,True,True)}
def run(name):
    factor,slow,gaze=settings[name]
    if name=="frozen":path=INCUMBENT
    elif name=="turn-in":path=D/"turn-in.pt"
    else:
        path=D/f"{name}.pt"
        if not path.exists():
            parent=root/"skill/slow-release.pt" if slow else INCUMBENT
            obj=torch.load(parent,map_location="cpu",weights_only=True)
            a=obj["actor"]
            a["encoder.0.weight"].view(-1,50,79)[:,:,10]*=factor
            a["decoder.0.weight"][:,10]*=factor
            if gaze:
                waist=torch.load(root/"vision-turn/right.pt",map_location="cpu",weights_only=True)["actor"]
                for k in ("decoder.6.weight","decoder.6.bias"):
                    a[k][13]=waist[k][13]
            torch.save(obj,path)
    return evaluate("turn-fit",name,path)

if __name__=="__main__":
    assert digest(INCUMBENT)==HASH
    dump(D/"second-generation.json",dict(settings=settings,criterion="Select a new training child by focus goals, total goals, fewer falls. Require at least the parent's focus and overall goals. Use the 30-start qualification panel next."))
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        res=dict(zip(settings,pool.map(run,settings)))
    b=res["frozen"];prev=res["turn-in"]
    keep=[n for n,r in res.items() if n not in ("turn-in","frozen") and r["by_distance"]["0.8"]["goals"]>=max(b["by_distance"]["0.8"]["goals"],prev["by_distance"]["0.8"]["goals"]) and r["goals"]>=max(prev["goals"],b["goals"])]
    choice=min(keep,key=lambda n:(-res[n]["by_distance"]["0.8"]["goals"],-res[n]["goals"],res[n]["falls"],n)) if keep else None
    dump(D/"refinement.json",dict(selection=choice,training=res))
