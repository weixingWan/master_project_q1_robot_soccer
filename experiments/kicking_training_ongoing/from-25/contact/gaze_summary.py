"""Compare only completed pairs of the physical gaze intervention."""
import json
from pathlib import Path
from statistics import mean,median

D=Path(__file__).resolve().parent/"gaze"
def read(path):return json.loads(path.read_text())
def stats(rows):
    seen=[r["first_sight_s"] for r in rows if r["first_sight_s"] is not None]
    return dict(n=len(rows),goals=sum(r["success"] for r in rows),contacts=sum(r["first_touch_s"] is not None for r in rows),
        effective=sum(r["effective_kick"] for r in rows),falls=sum(r["fall"] for r in rows),
        out=sum(r["out_of_bounds"] for r in rows),timeout=sum(r["timeout"] for r in rows),
        mean_sighted_first_2s=mean(r["observation"]["early"]["sight"] for r in rows),
        mean_in_cone_first_2s=mean(r["observation"]["early"]["inside_cone"] for r in rows),
        mean_vertical_out_first_2s=mean(r["observation"]["early"]["vertical_out"] for r in rows),
        mean_horizontal_out_first_2s=mean(r["observation"]["early"]["horizontal_out"] for r in rows),
        median_first_sight_s=median(seen) if seen else None)
base={p.stem.removeprefix("frozen-"):read(p) for p in D.glob("frozen-*.json")}
gaze={p.stem.removeprefix("right-gaze-"):read(p) for p in D.glob("right-gaze-*.json")}
out={}
for group,check in [("all",lambda r:True),("plus60",lambda r:r["layout"]>=10),
        ("plus60-no-baseline-touch",lambda r:r["layout"]>=10 and r["first_touch_s"] is None),
        ("plus60-site-11",lambda r:r["layout"]==11),("others",lambda r:r["layout"]<10)]:
    seeds=[s for s in base.keys() & gaze.keys() if check(base[s])]
    if not seeds:continue
    a=[base[s] for s in seeds];b=[gaze[s] for s in seeds]
    out[group]=dict(seeds=sorted(seeds),frozen=stats(a),right_gaze=stats(b),
                    gained_goals=sum(not x["success"] and y["success"] for x,y in zip(a,b)),
                    lost_goals=sum(x["success"] and not y["success"] for x,y in zip(a,b)),
                    gained_contacts=sum(x["first_touch_s"] is None and y["first_touch_s"] is not None for x,y in zip(a,b)),
                    lost_contacts=sum(x["first_touch_s"] is not None and y["first_touch_s"] is None for x,y in zip(a,b)))
(D/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
print({k:[g["frozen"]["n"],g["frozen"]["goals"],g["right_gaze"]["goals"],g["frozen"]["contacts"],g["right_gaze"]["contacts"]] for k,g in out.items()})
