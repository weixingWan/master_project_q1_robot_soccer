"""Index whole scoring trajectories from training panels, retaining the actual collecting policy."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from expert.collect import split_for
from expert.dataset import validate_arrays
from q1_soccer.adaptive_train import COURSE_SEEDS, TEACHER_SHA256
from q1_soccer.stage_objective import stage_success

HERE=Path(__file__).resolve().parent
rows=[]
for source in ("native/screen","approach/screen","native/launchdata","portable/recovery-data"):
    for p in sorted((HERE/source).rglob("*.npz")):
        m=json.loads(p.with_suffix(".json").read_text())
        assert m["seed"] not in COURSE_SEEDS and split_for(m["seed"],TEACHER_SHA256)=="train" and m["split"]=="train"
        assert stage_success(m,"kick_upright") and m["reset_protocol"]=="course_v3_ball_offset"
        with np.load(p,allow_pickle=False) as archive:
            arrays={k:archive[k] for k in archive.files}
        validate_arrays(arrays,m)
        del arrays
        rows.append(dict(seed=m["seed"],layout=m["base_case_index"],trajectory=str(p.relative_to(HERE)),
                         metadata=str(p.with_suffix(".json").relative_to(HERE)),bytes=p.stat().st_size,
                         source=source,actor=m.get("collecting_actor",p.parent.name),steps=m["steps"]))
bylayout=Counter(r["layout"] for r in rows)
manifest=dict(episodes=len(rows),unique_starts=len(set(r["seed"] for r in rows)),layout_counts=dict(sorted(bylayout.items())),
              criteria="Complete trajectory, verified stable-foot-contact goal, training hash. The confirmation and assessment panels are excluded.",
              episodes_by_source=dict(Counter(r["source"] for r in rows)),trajectories=rows)
temp=HERE/"training-goals.tmp"
temp.write_text(json.dumps(manifest,indent=2)+"\n")
temp.replace(HERE/"training-goals.json")
print(manifest["episodes"],manifest["unique_starts"],len(bylayout))
