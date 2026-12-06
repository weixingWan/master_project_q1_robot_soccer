import json,sys
import torch
from panels import HERE,PANELS,evaluate,atomic
from expert.collect import split_for
import panels
from panels import TEACHER
torch.set_num_threads(1)
# Generate the common one-per-layout training panel using the same hash-train rule.
original_cases=panels.cases
def train_only(name):
    if name!="joint-train":return original_cases(name)
    PANELS["train"]=(4940000,list(range(24)))
    return original_cases("train")
panels.cases=train_only
p="joint-train";a=evaluate("incumbent",p);b=evaluate("joint-clock",p)
def near(tag):
    rows=[json.loads(f.read_text()) for f in (HERE/p/tag).glob("[0-9]*.json")]
    assert len(rows)==24 and all(split_for(r["seed"],TEACHER)=="train" for r in rows)
    return sum(r["success"] for r in rows if r["initial_conditions"]["base_case"]["distance"]==.8)
n0,n1=near("incumbent"),near("joint-clock")
passed=n1>n0 and b["goals"]>=a["goals"] and b["falls"]<=a["falls"]+2
atomic(HERE/"joint-screen.json",dict(incumbent=a,candidate=b,incumbent_near=n0,candidate_near=n1,advances=passed))
if passed:
    sys.path.insert(0,str(HERE.parent))
    from review import evaluate as qualify
    qualify("qualify","joint-clock",HERE/"joint-clock.pt")
