"""Summarize completed panels without pooling training, focused and all-layout starts."""
import json
import math
from pathlib import Path
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text())
def paired(old,new):
    def stats(seeds):
        gains=sum(bool(new[s]["success"] and not old[s]["success"]) for s in seeds)
        losses=sum(bool(old[s]["success"] and not new[s]["success"]) for s in seeds)
        n=gains+losses
        return dict(n=len(seeds),incumbent_goals=sum(old[s]["success"] for s in seeds),candidate_goals=sum(new[s]["success"] for s in seeds),
                    rescued=gains,lost=losses,exact_two_sided_p=min(1.,2*sum(math.comb(n,i) for i in range(min(gains,losses)+1))/2**n))
    assert old.keys()==new.keys()
    headings=sorted(set(r["initial_conditions"]["base_case"]["heading_degrees"] for r in old.values()))
    return dict(overall=stats(list(old)),by_heading={str(h):stats([s for s,r in old.items() if r["initial_conditions"]["base_case"]["heading_degrees"]==h]) for h in headings})
out={"baseline_sha256":"c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c","public_seeds_used":False}
for phase in ("train","focus","all","range-focus","range-all","projection-focus","joint-train"):
    path=HERE/phase
    if not (path/"incumbent/summary.json").is_file():continue
    old={int(f.stem):read(f) for f in (path/"incumbent").glob("[0-9]*.json")}
    out[phase]={}
    for d in sorted(path.glob("*/summary.json")):
        rows={int(f.stem):read(f) for f in d.parent.glob("[0-9]*.json")}
        out[phase][d.parent.name]={**read(d),"paired":paired(old,rows)}
for name,file in (("camera_fit","camera-fit.json"),("clock_decision","decision.json"),("adaptive_fit","adaptive-fit.json"),
                  ("adaptive_decision","adaptive-decision.json"),("range_fit","range-fit.json"),("goal_projection_fit","goal-projected-fit.json"),("goal_projection_compile","projected-compile.json"),("goal_projection_screen","projection-screen.json"),("clock_audit","joint-clock-audit.json"),("joint_clock","joint-clock-fit.json"),("joint_screen","joint-screen.json"),("range_decision","range-decision.json"),("flight_traces","training-recovered-flights.json"),("thread_check","thread-check.json"),("corrective_trajectories","recovered-training/manifest.json")):
    p=HERE/file
    if p.exists():
        info=read(p)
        if name=="camera_fit":info={k:v for k,v in info.items() if k!="train_trajectory_paths"}
        out[name]=info
shared=HERE.parent/"review/qualify"
out["common_qualification"]={n:read(shared/n/"summary.json") for n in ("frozen","slow-release","adaptive-release","range-release","goal-projected","joint-clock") if (shared/n/"summary.json").is_file()}
tmp=HERE/"results.tmp"
tmp.write_text(json.dumps(out,indent=2)+"\n")
tmp.replace(HERE/"results.json")
print({name: {arm:r["goals"] for arm,r in group.items()} for name,group in out.items() if name in ("train","focus","all","range-focus","range-all","projection-focus","joint-train")})
