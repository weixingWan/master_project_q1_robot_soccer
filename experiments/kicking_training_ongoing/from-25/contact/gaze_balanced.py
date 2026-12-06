"""Check the fixed causal gaze controller on one new paired start per course layout."""
import json
from pathlib import Path
import sys
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.collect import split_for
from q1_soccer.play import StudentPlayback
from gaze_policy import PhysicalGaze
from trace import HERE, MODEL, plan, save_json

sys.path.insert(0,str(HERE.parent))
from review import counts, TEACHER

destination=HERE/"gaze-balanced"
destination.mkdir(exist_ok=True)
starts=[]
for layout in range(24):
    seed=11_483_000+layout*100
    while split_for(seed,TEACHER)!="validation":
        seed+=1
    starts.append((layout,seed))
save_json(destination/"protocol.json",dict(starts=starts,source=MODEL.name,hash_split="validation",
          rule="Same predeclared PhysicalGaze used in the prior diagnostic, with no changes to action, physics or start rules.",
          panel="One new hash-validation perturbation per course layout, original 60 s episodes for both policies."))
torch.set_num_threads(1)
players={tag:StudentPlayback(MODEL,reset_mode="default").player for tag in ("frozen","gaze")}
players["gaze"].policy=PhysicalGaze(players["gaze"].policy).eval()
rows={tag:[] for tag in players}
for layout,seed in starts:
    for tag,player in players.items():
        dest=destination/f"{tag}-{seed}.json"
        if not dest.exists():
            result=_kicking_episode(player,fixed_cases()[layout],plan(seed),duration_s=60.)
            save_json(dest,dict(layout=layout,**result))
        rows[tag].append(json.loads(dest.read_text()))
    assert rows["frozen"][-1]["initial_conditions"]==rows["gaze"][-1]["initial_conditions"]
    print(layout,rows["frozen"][-1]["terminal_cause"],rows["gaze"][-1]["terminal_cause"],flush=True)
out={}
for group,layouts in [("all",range(24))]+[(f"distance-{k}",range(k*6,k*6+6)) for k in range(4)]:
    a=[r for r in rows["frozen"] if r["layout"] in layouts]
    b=[r for r in rows["gaze"] if r["layout"] in layouts]
    out[group]={"frozen":counts(a),"gaze":counts(b),
        "gained_goals":sum(not x["success"] and y["success"] for x,y in zip(a,b)),
        "lost_goals":sum(x["success"] and not y["success"] for x,y in zip(a,b))}
save_json(destination/"summary.json",out)
print(out["all"])
