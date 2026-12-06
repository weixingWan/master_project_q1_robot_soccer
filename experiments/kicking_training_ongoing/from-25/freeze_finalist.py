"""Freeze one native checkpoint before its independent paired evaluations."""
import argparse
import json
from pathlib import Path
from review import INCUMBENT,HASH,digest,dump
D=Path(__file__).resolve().parent
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name");p.add_argument("checkpoint",type=Path);args=p.parse_args()
    assert digest(INCUMBENT)==HASH
    files=sorted((D/"review/qualify").glob("*/summary.json"))
    def read(f):return json.loads(f.read_text())
    rows={f.parent.name:read(f) for f in files}
    b=rows["frozen"]
    def fg(r):return r["by_distance"]["0.8"]["goals"]
    eligible=[n for n,r in rows.items() if fg(r)>fg(b) and r["goals"]>=b["goals"] and r["falls"]<=b["falls"]+2]
    best=min(eligible,key=lambda n:(-rows[n]["goals"],rows[n]["falls"],-fg(rows[n]),n)) if eligible else args.name
    assert best==args.name,(best,args.name)
    dest=D/"finalist.json"
    selection=dict(parent_sha256=HASH,name=best,checkpoint=str(args.checkpoint.resolve().relative_to(D)),
                   sha256=digest(args.checkpoint.resolve()),eligible=eligible,exploratory=not bool(eligible),
                   qualification={n:dict(goals=r["goals"],focus_goals=fg(r),falls=r["falls"]) for n,r in rows.items()})
    picks=sorted((n for n in eligible if n!=best and rows[n]["goals"]>=b["goals"]+2 and fg(rows[n])>=fg(b)+2 and rows[n]["falls"]<=b["falls"]+1),
                 key=lambda n:(-rows[n]["goals"],rows[n]["falls"],-fg(rows[n]),n))
    if picks:
        runner=picks[0]
        runner_paths={"joint-clock":"skill/joint-clock.pt","goal-projected":"skill/goal-projected.pt","clock-only-strong":"clock-only/strong.pt"}
        runner_path=runner_paths[runner]
        sha=digest(D/runner_path)
        assert sha==read(D/"review/qualify"/runner/"identity.json")["sha256"]
        selection["runner_up"]=dict(name=runner,checkpoint=runner_path,sha256=sha)
    assert read(D/"review/qualify"/best/"identity.json")["sha256"]==selection["sha256"]
    if dest.exists():assert read(dest)==selection
    else:dump(dest,selection)
    print(selection)
