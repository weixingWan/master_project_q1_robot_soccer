"""Test interaction of camera acquisition with range or heading dependent launch timing."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import HASH,INCUMBENT,PANELS,digest,dump,evaluate
torch.set_num_threads(1)
PANELS["combination-train"]=(13700000,list(range(6,12))*2+list(range(0,6))+list(range(12,24,2)),"train")
sources={"frozen":(None,None),"adaptive":("adaptive-release",None),"range":("range-release",None),
         "near":(None,"near-gate"),"heading-gaze":("adaptive-release","near-gate"),
         "range-gaze":("range-release","near-gate")}
def build(k):
    launch,gaze=sources[k]
    if not launch and not gaze:return INCUMBENT
    a=D.parent/"skill"/(str(launch)+".pt")
    b=D.parent/"contact"/(str(gaze)+".pt")
    if not launch:return b
    if not gaze:return a
    tar=D/(k+".pt")
    parent=torch.load(INCUMBENT,weights_only=True,map_location="cpu")["actor"]
    model=torch.load(a,weights_only=True,map_location="cpu")
    seek=torch.load(b,weights_only=True,map_location="cpu")["actor"]
    for key,x in model["actor"].items():
        if not torch.equal(parent[key],seek[key]):
            assert torch.equal(parent[key],x),key
            model["actor"][key]=seek[key]
    torch.save(model,tar)
    return tar

def run(k):
    return evaluate("combination-train",k,build(k))

if __name__=="__main__":
    assert digest(INCUMBENT)==HASH
    dump(D/"protocol.json",dict(rule="Choose a combined checkpoint with more 0.8 m goals and at least as many total goals as the 25-goal parent. Prefer total goals then focus goals then fewer falls.",training_starts=24,training_seed_base=13700000))
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context("fork")) as pool:
        rows=dict(zip(sources,pool.map(run,sources)))
    ref=rows["frozen"]
    ok=[n for n in ("heading-gaze","range-gaze") if rows[n]["goals"]>=ref["goals"] and rows[n]["by_distance"]["0.8"]["goals"]>ref["by_distance"]["0.8"]["goals"]]
    best=min(ok,key=lambda n:(-rows[n]["goals"],-rows[n]["by_distance"]["0.8"]["goals"],rows[n]["falls"])) if ok else None
    dump(D/"selection.json",dict(training=rows,selected=best))
    if best:evaluate("qualify",best,D/(best+".pt"))
