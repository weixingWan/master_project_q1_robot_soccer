"""Summarize matching seeds and save verified training/development outcomes."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
result={}
for panel in ("retry-fit","retry-check","retry-more","retry-balanced"):
    root=D/panel
    if not (root/"parent/summary.json").is_file():continue
    base={r["seed"]:r for f in (root/"parent").glob("[0-9]*.json") for r in [read(f)]}
    result[panel]={}
    for p in root.iterdir():
        if not (p/"summary.json").exists():continue
        rows=[read(f) for f in p.glob("[0-9]*.json")]; assert len(rows)==len(base)
        wins=[];lost=[]
        for r in rows:
            old=base[r["seed"]];assert r["initial_conditions"]==old["initial_conditions"]
            if r["success"] and not old["success"]:wins.append(r["seed"])
            if old["success"] and not r["success"]:lost.append(r["seed"])
        gaps=[r for r in rows if r['success'] and r['bouts_before_goal_line']>1 and any(b[0]-a[0]>=.5 for a,b in zip(r['bouts'],r['bouts'][1:]))]
        result[panel][p.name]=dict(**read(p/"summary.json"),gained=sorted(wins),lost=sorted(lost),possible_long_retry_scoring_seeds=[r["seed"] for r in gaps])
(D/"matched-results.json").write_text(json.dumps(result,indent=2)+"\n")
print({k:{n:(r["goals"],r["falls"],len(r["gained"]),len(r["lost"])) for n,r in v.items()} for k,v in result.items()})
