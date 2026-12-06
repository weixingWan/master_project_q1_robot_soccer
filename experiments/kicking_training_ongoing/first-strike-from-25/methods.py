"""Build a compact record of native training evidence from per-arm summaries."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
out={}
for key,where in [('arm imitation','runs/arm-fit'),('posture and motor combinations','runs/screen'),('replay imitation','runs/replay-check'),('feedback training','search/search-fit'),('feedback training confirmation','search/search-check'),('camera development','vision/temporal/runs/temporal-select'),('camera development confirmation','vision/temporal/runs/temporal-confirm'),('balance confirmation','balance/runs/all-layout'),('strike confirmation','strike/runs/confirmation'),('local strike development','strike/runs/local-train'),('handback development','approach/runs/handback'),('shared validation','runs/qualify')]:
    group={}
    for f in sorted((D/where).glob('*/summary.json')):
        raw=read(f);a=raw.get('all',raw)
        group[f.parent.name]={k:a[k] for k in ('n','goals','first','first030','contact','falls','post_falls','on_target','angle_median','score') if k in a}
    if group:out[key]=group
(D/'training-panels.json').write_text(json.dumps(out,indent=2)+'\n')
