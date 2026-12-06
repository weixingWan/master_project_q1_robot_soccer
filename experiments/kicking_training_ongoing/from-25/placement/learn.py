"""Optimize a visible ball aiming point using native whole-episode returns."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import HASH,INCUMBENT,digest,dump,evaluate
torch.set_num_threads(1)

# Raw ball XY equals zero if the detector returns no ball. Keeping the visibility
# multiplier in this transform also preserves every blind input on that frame.
def export(tag,xy):
    if tag=="frozen":
        return INCUMBENT
    dest=D/(tag+".pt")
    obj=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
    a=obj["actor"]
    cols=(a["encoder.0.weight"].view(-1,50,79),a["decoder.0.weight"][:,:79])
    for w in cols:
        w[...,8].add_(float(xy[0])*w[...,6]+float(xy[1])*w[...,7])
    torch.save(obj,dest)
    return dest

def test(entry):
    tag,xy=entry
    return evaluate("turn-fit",tag,export(tag,xy))

def utility(r):
    return (r["goals"]+1.25*r["by_distance"]["0.8"]["goals"]-.32*r["falls"])/18

if __name__=="__main__":
    assert digest(INCUMBENT)==HASH
    grid={"frozen":(0.,0.),"foot-deep":(.12,0.),"foot-shallow":(-.12,0.),
          "foot-left":(0.,.09),"foot-right":(0.,-.09),
          "foot-deep-left":(.085,.065),"foot-deep-right":(.085,-.065),
          "foot-shallow-left":(-.085,.065),"foot-shallow-right":(-.085,-.065)}
    dump(D/"protocol.json",dict(parent=HASH,training="18 matched native training starts, twelve at 0.8 m",units="Metres in the ordinary Actor's local forward and left ball input, scaled by its own observed visibility. No offset during a missing detection.",method="Direct search then two kernel ridge response-surface proposals. Choose by total goals plus 1.25 times 0.8 m goals minus 0.32 times falls."))
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        result=dict(zip(grid,pool.map(test,grid.items())))
        coords=np.array(list(grid.values()))
        scores=np.array([utility(row) for row in result.values()])
        model=KernelRidge(alpha=.10,kernel="rbf",gamma=1.2).fit(coords/.10,scores-scores.mean())
        lattice=np.array([(x,y) for x in np.linspace(-.13,.13,14) for y in np.linspace(-.11,.11,12)
                          if (.03<np.hypot(x,y)<.15 and min(np.linalg.norm(coords-[x,y],axis=1))>.023)])
        extra={}
        for ix in np.argsort(-model.predict(lattice/.10)):
            p=lattice[ix]
            if all(np.linalg.norm(p-q)>.065 for q in extra.values()):
                extra["foot-learned-"+str(len(extra)+1)]=p.tolist()
            if len(extra)==2:break
        grid.update(extra)
        result.update(zip(extra,pool.map(test,extra.items())))
    ranked=sorted((n for n in result if n!="frozen"),key=lambda n:(-utility(result[n]),result[n]["falls"],n))
    top=ranked[0]
    dump(D/"training.json",dict(parameters=grid,training=result,selected=top))
    if result[top]["by_distance"]["0.8"]["goals"]>result["frozen"]["by_distance"]["0.8"]["goals"]:
        evaluate("qualify",top,D/(top+".pt"))
