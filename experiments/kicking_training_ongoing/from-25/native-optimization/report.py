"""Summarize the completed paired checks without treating training seeds as test evidence."""
from collections import Counter
import json
from pathlib import Path

home=Path(__file__).resolve().parent
families={}
for name,source,panel in (("return-weighted","result.json","focus"),("toe-center","toe-result.json","toe-focus"),
                          ("toe-face","square-result.json","square-focus")):
    result=json.loads((home/source).read_text())
    winner=result["frozen"]
    def read(arm):
        return {r["seed"]:r for p in (home/panel/arm).glob("[0-9]*.json") if (r:=json.loads(p.read_text()))}
    a,b=read("parent"),read(winner)
    assert len(a)==12 and set(a)==set(b) and all(a[s]["initial_conditions"]==b[s]["initial_conditions"] for s in a)
    families[name]=dict(actor=winner,independent=result["focus"],status=result["status"],
        rescued=sum(b[s]["success"] and not a[s]["success"] for s in a),
        lost=sum(a[s]["success"] and not b[s]["success"] for s in a))
    if "all" in result:families[name]["all_layouts"]=result["all"]
outcomes=[]
for d in home.glob("*"):
    if d.is_dir() and (d.name.startswith("train") or d.name.endswith(("focus","all"))):
        for p in d.glob("*/[0-9]*.json"):
            r=json.loads(p.read_text())
            outcomes.append((d.name,p.parent.name,r))
summary=dict(parent_sha256="c3fde793f7b8dc39f4c9a48e3bcd90e7452784c58195bf46bfd0bebcb973977c",
             independently_checked_families=families,native_episodes_by_group=dict(Counter(group for group,_,_ in outcomes)),
             total_native_episodes=len(outcomes),unique_perturbations=len({r["seed"] for _,_,r in outcomes}),
             assessed_with_public_seeds=False)
(home/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary))
