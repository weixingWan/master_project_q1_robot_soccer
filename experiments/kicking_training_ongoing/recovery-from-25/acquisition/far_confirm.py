"""Evaluate the far controls first. All episode files feed the regular matched 36."""
from pathlib import Path
import json
import sys
import torch
from panel import D,review
from q1_soccer.play import StudentPlayback
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases

torch.set_num_threads(1)
starts=review.starts('confirm')
for tag in sys.argv[1:]:
    path=D/(tag+'.pt');directory=D/'review/confirm'/tag
    directory.mkdir(exist_ok=True,parents=True)
    identity=dict(actor=tag,sha256=review.digest(path),panel='confirm',starts=starts)
    ip=directory/'identity.json'
    if ip.exists(): assert json.loads(ip.read_text())==json.loads(json.dumps(identity))
    else:review.dump(ip,identity)
    player=StudentPlayback(path,reset_mode='default').player
    rows=[]
    for layout,st in starts:
        if layout not in (22,23):continue
        file=directory/f"{st['seed']}.json"
        if not file.exists():
            out=_kicking_episode(player,fixed_cases()[layout],st,duration_s=60.)
            review.dump(file,dict(layout=layout,**out))
        rows.append(json.loads(file.read_text()))
    print(tag,review.counts(rows),flush=True)
