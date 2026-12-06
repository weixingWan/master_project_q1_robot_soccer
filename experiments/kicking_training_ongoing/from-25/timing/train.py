"""Calibrate how far the launch clock may change, with equal weight on the four course distances."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import INCUMBENT,HASH,PANELS,digest,dump,evaluate
torch.set_num_threads(1)
PANELS["timing-train"]=(13800000,list(range(24))*2,"train")
# The first-stage sensor fits are fixed. Only the amplitude of their actual clock increment changes.
options={"frozen":(None,0.),"heading-part":("adaptive",.43),"heading-mid":("adaptive",.72),"heading-full":("adaptive",1.),
         "range-part":("range",.50),"range-full":("range",1.),"range-plus":("range",1.40)}
def policy(tag):
    kind,k=options[tag]
    if not kind:return INCUMBENT
    src=D.parent/"skill"/(kind+"-release.pt")
    if k==1.:return src
    dest=D/(tag+".pt")
    if dest.is_file():return dest
    obj=torch.load(src,weights_only=True,map_location="cpu")
    a=obj["actor"]
    base=torch.load(INCUMBENT,weights_only=True,map_location="cpu")["actor"]
    # The newly routed, nearly binary first-layer units have very large weights
    # at new sites. This identifies just the added sensors, excluding the parent's clock.
    changed=(a["encoder.0.weight"]!=base["encoder.0.weight"]).any(1)
    assert int(changed.sum())==(16 if kind=="adaptive" else 32)
    clock=json.loads((D.parents[1]/"kicking-full-goal-20261206/native_rl/routed.json").read_text())["lanes"][1]
    a["encoder.2.weight"][clock,changed]*=k
    torch.save(obj,dest)
    return dest
def run(n):
    return evaluate("timing-train",n,policy(n))
if __name__=="__main__":
    assert digest(INCUMBENT)==HASH
    dump(D/"protocol.json",dict(training_seed_base=13800000,starts=48,options=options,rule="Require at least as many overall goals as the parent, more at 0.8 m and at most two extra falls. Rank by total, focus goals, then falls."))
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        rows=dict(zip(options,pool.map(run,options)))
    b=rows["frozen"]
    ok=[n for n,r in rows.items() if r["goals"]>=b["goals"] and r["by_distance"]["0.8"]["goals"]>b["by_distance"]["0.8"]["goals"] and r["falls"]<=b["falls"]+2]
    best=min(ok,key=lambda n:(-rows[n]["goals"],-rows[n]["by_distance"]["0.8"]["goals"],rows[n]["falls"])) if ok else None
    dump(D/"results.json",dict(training=rows,selected=best))
    if best:
        # Reuse the canonical qualification name for an existing full-strength actor.
        alias={"heading-full":"adaptive-release","range-full":"range-release"}.get(best,best)
        evaluate("qualify",alias,policy(best))
