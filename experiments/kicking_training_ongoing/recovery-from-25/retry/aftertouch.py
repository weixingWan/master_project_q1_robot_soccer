"""Apply only the learned correction after actual first contact to separate approach and recovery."""
from pathlib import Path
import json
import numpy as np
import torch
from panel import HERE,INCUMBENT,collect,starts,dump
from q1_soccer.play import StudentPlayback
class Switch:
    def __init__(self,parent,trained):self.parent=parent;self.trained=trained
    def __call__(self,o,h):
        return self.trained(o,h) if self.i()*.02>=self.change else self.parent(o,h)
if __name__=="__main__":
    torch.set_num_threads(1)
    target=HERE/'retry-phase-soft.pt'
    pl=StudentPlayback(INCUMBENT,reset_mode="default").player
    other=StudentPlayback(target,reset_mode="default").player.policy
    ctl=Switch(pl.policy,other);ctl.i=lambda:pl.control_steps;pl.policy=ctl
    rows=[]
    for layout,st in starts("retry-fit"):
        nm=str(st['seed']);base=json.loads((HERE/'retry-fit/parent'/(nm+'.json')).read_text())
        alternative=json.loads((HERE/'retry-fit/retry-phase-soft'/(nm+'.json')).read_text())
        out=HERE/'causal'/nm;out.mkdir(parents=True,exist_ok=True);path=out/'replay.json'
        if not path.exists():
            if not base['bouts'] or base['success']==alternative['success'] and not base['success']:continue
            ctl.change=base['first_touch_s']
            r,data=collect(pl,layout,st,True)
            with np.load(HERE/'retry-fit/parent'/(nm+'.npz')) as z:
                k=min(len(data['observations']),int(np.ceil(ctl.change/.02))+1)
                assert np.array_equal(z['observations'][:k],data['observations'][:k]) and r['first_touch_s']==base['first_touch_s']
            if r['success'] and not base['success']:np.savez_compressed(out/'rescued.npz',**data)
            dump(path,dict(**r,parent_goal=base['success'],full_phase_goal=alternative['success'],identical_prefix=k,first_switch_s=ctl.change))
        rows.append(json.loads(path.read_text()))
    report=dict(n=len(rows),parent_goal=sum(r['parent_goal'] for r in rows),full_soft=sum(r['full_phase_goal'] for r in rows),switched_after_hit=sum(r['success'] for r in rows),rescues=sum(r['success'] and not r['parent_goal'] for r in rows),lost=sum(r['parent_goal'] and not r['success'] for r in rows))
    dump(HERE/'causal/summary.json',report);print(report)
