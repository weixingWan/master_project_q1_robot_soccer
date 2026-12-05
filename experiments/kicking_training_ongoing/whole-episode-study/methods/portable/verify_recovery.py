"""Verify every restored archive from disk and record its physical contact and terminal row."""
import json
from pathlib import Path
import numpy as np
from expert.collect import atomic_json
from expert.dataset import validate_arrays
from q1_soccer.stage_objective import stage_success

here=Path(__file__).resolve().parent
dst=here/"recovery-data"
receipts=[]
positive={p.stem for p in dst.glob("*.json") if stage_success(json.loads(p.read_text()),"kick_upright")}
assert len(positive)==32 and positive=={p.stem for p in dst.glob("*.npz")}
for key in sorted(positive):
    path=dst/f"{key}.npz"
    row=json.loads(path.with_suffix(".json").read_text())
    with np.load(path,allow_pickle=False) as f:
        data={name:f[name] for name in f.files}
    steps=validate_arrays(data,row)
    tc=int(np.flatnonzero(data["foot_ball_contact"].reshape(-1))[0])+1
    physics_first=float(data["time"][0]+tc*row["physics_dt"])
    assert abs(row["first_touch_s"]-physics_first)<1e-8
    assert data["terminated"][-1] and row["termination"]=="goal" and row["steps"]==steps
    receipts.append(dict(seed=row["seed"],layout=row["base_case_index"],steps=steps,archive_bytes=path.stat().st_size,
                         field_count=len(data),first_touch_s=row["first_touch_s"],physics_contact_time_s=physics_first,
                         terminal=row["termination"],verified_upright_goal=True))
atomic_json(here/"recovery-verification.json",dict(eligible_episodes=32,simulated_episodes=96,archives=receipts,
            restoration_checks="Unchanged per-frame observations, seed, first_touch_s, terminal, steps, duration_s, goal labels, initial poses and ball delay checked before atomic full-archive replacement."))
print("Verified",len(receipts),"full native goal archives",flush=True)
