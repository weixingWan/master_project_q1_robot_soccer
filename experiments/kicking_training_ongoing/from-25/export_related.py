"""Archive auxiliary per-episode receipts without duplicating sampled physics timesteps."""
from pathlib import Path
import gzip,json
D=Path(__file__).resolve().parent
fields=("task","case_id","seed","initial_conditions","layout","verified_success","success","goal","effective_kick",
        "first_touch_s","reached_ball","fall","timeout","out_of_bounds","terminal_cause","progress","steps","checkpoint_sha256")
roots=["skill","native-optimization","contact","clock-only","counterfactual"]
n=0
with gzip.open(D/"related-episodes.jsonl.gz","wt",encoding="utf-8") as g:
    for root in roots:
        for path in sorted((D/root).rglob("*.json")):
            data=json.loads(path.read_text())
            if not isinstance(data,dict) or not all(k in data for k in ("initial_conditions","seed","success","terminal_cause")):continue
            entry={k:data[k] for k in fields if k in data}
            g.write(json.dumps(dict(source=str(path.relative_to(D)),episode=entry),separators=(",",":"))+"\n");n+=1
print(n,"auxiliary episode receipts")
