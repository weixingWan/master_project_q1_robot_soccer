"""Replay the instructor's frozen results, passively measuring first-strike and fall outcomes."""
import argparse
import json
from pathlib import Path
import torch
from q1_soccer.play import StudentPlayback
from evaluate import D,START,ORIG,H,episode,counts,read,dump,digest

def main():
    ap=argparse.ArgumentParser();ap.add_argument('tag',choices=('starting','challenger','original'));a=ap.parse_args()
    choices={'starting':(START,D.parent/'kicking-recovery-from25/official/kicking.json'),'challenger':(D/'candidate/actor.pt',D/'official/kicking.json'),'original':(ORIG,D.parent/'kicking-full-goal-20261206/course-submission/kicking.json')}
    target,source=choices[a.tag]
    if not source.exists() and a.tag in ('starting','original'):
        published={'starting':'recovery-from-25/official/kicking.json','original':'whole-episode-study/course-submission/kicking.json'}
        source=D.parent/published[a.tag]
    freeze=read(D/'candidate/selection.json')
    report=read(source);assert report['checkpoint']['checkpoint_sha256']==digest(target)
    if a.tag=='challenger':assert digest(target)==freeze['sha256']
    root=D/'official-diagnostics'/a.tag;root.mkdir(parents=True,exist_ok=True);rows=[];p=None
    torch.set_num_threads(1)
    for row in report['episodes']:
        file=root/(str(row['seed'])+'.json')
        if not file.exists():
            if p is None:p=StudentPlayback(target,reset_mode='default').player
            initial=row['initial_conditions'];st=dict(seed=row['seed'],case_id=row['case_id'],position_offset_xy_m=initial['position_offset_xy_m'],yaw_offset_deg=initial['yaw_offset_deg'])
            r=episode(p,row['episode']%24,st)
            comparable=json.loads(json.dumps(r))
            differences=[k for k,v in row.items() if k in comparable and comparable[k]!=v]
            assert not differences,(row['seed'],a.tag,differences)
            dump(file,r)
        rows.append(read(file))
    assert len(rows)==40
    dump(root/'summary.json',dict(sha256=digest(target),counts=counts(rows)))
if __name__=='__main__':main()
