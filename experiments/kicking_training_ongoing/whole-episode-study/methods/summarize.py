"""Build the reproducible experiment register from finished matched panels only."""
import csv
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent

def load(path):
    return json.loads(path.read_text())

def read_rows(path):
    return {r["seed"]:r for p in sorted(path.glob("[0-9]*.json")) if (r:=load(p))}

def goal(r):
    return bool(r["verified_success"] and r["stable_kick"] and r["termination"]=="goal"
                and r["task_success"] and r["contact"] and r["policy_imitation_eligible"])

def summary(rows):
    rr=list(rows.values())
    return dict(episodes=len(rr),upright_goals=sum(map(goal,rr)),contacts=sum(r["contact"] for r in rr),
                effective=sum(r["effective_kick"] for r in rr),falls=sum(r["termination"]=="fall" for r in rr),
                outs=sum(r["termination"]=="out" for r in rr),timeouts=sum(r["termination"]=="timeout" for r in rr))

def paired(a,b):
    won=sum(goal(a[s]) and not goal(b[s]) for s in a)
    lost=sum(goal(b[s]) and not goal(a[s]) for s in a)
    n=won+lost
    return dict(gained=won,lost=lost,exact_p=min(1.,2*sum(math.comb(n,k) for k in range(min(won,lost)+1))/2**n))

reg={}
cover={}
for panel, folders, n in (
    ("screen",["native/screen","approach/screen","native_rl/screen"],24),
    ("second-starts",["native/confirm","native_rl/confirm"],24),
    ("distillation",["portable/native"],24),
):
    byname={}
    for loc in folders:
        for d in sorted((HERE/loc).glob("*")):
            if not d.is_dir(): continue
            rows=read_rows(d)
            if len(rows)==n:
                byname[d.name]=rows
    if "teacher" not in byname: continue
    teacher=byname["teacher"]
    reg[panel]={}
    for name,rows in byname.items():
        if set(rows)!=set(teacher): continue
        result=summary(rows)
        result["paired_against_teacher"]=paired(rows,teacher)
        result["distance"]={str(dist):summary({s:r for s,r in rows.items() if r["initial_conditions"]["distance"]==dist})
                           for dist in sorted({r["initial_conditions"]["distance"] for r in rows.values()})}
        reg[panel][name]=result
    cover[panel]=dict(n=n,any_tested_policy_scored=sum(any(goal(rows[s]) for rows in byname.values() if s in rows) for s in teacher),
                      missing_layouts=sorted(teacher[s]["base_case_index"] for s in teacher if not any(goal(rows[s]) for rows in byname.values() if s in rows)))
exact={}
for cohort in sorted((HERE/"exact-native").glob("*")):
    for p in sorted(cohort.glob("*/summary.json")):
        exact.setdefault(cohort.name,{})[p.parent.name]=load(p)
out=dict(native_complete_panels=reg,retrospective_training_coverage=cover,
         instructor_episode_code_on_independent_starts=exact)
(HERE/"experiment-register.json").write_text(json.dumps(out,indent=2)+"\n")
teacher=load(HERE/"teacher-failure-chain.json")
with (HERE/"layout-audit.csv").open("w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(("layout","initial_distance_m","initial_heading_deg","ball_position","episodes","upright_through_first_2s","foot_contact","effective_kick","verified_upright_goal"))
    for i in range(24):
        rows=[r for r in teacher["episodes"] if r["layout"]==i]
        assert len(rows)==4
        writer.writerow((i,rows[0]["distance"],rows[0]["heading"],("(-1,0)","(1,1)")[i%2],4,
                         4-sum(r["early_fall"] for r in rows),sum(r["contact"] for r in rows),
                         sum(r["effective"] for r in rows),sum(r["goal"] for r in rows)))
    t=teacher["overall"]
    writer.writerow(("all","","","",t["n"],t["n"]-t["early_fall"],t["contact"],t["effective"],t["goal"]))
print("Finished arms including controls", {k:len(v) for k,v in reg.items()}, exact)
