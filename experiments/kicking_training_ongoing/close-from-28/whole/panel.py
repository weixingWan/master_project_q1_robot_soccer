"""Paired training starts, including whole-body demonstration traces."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
import study as s
from expert.dataset import observation_history
s.prev.prior.PANELS.update({
    'demonstrate':(23_100_000,[4,5,10,11,4,5,22,23,4,5,0,1,4,5,6,7,4,5,16,17,4,5,18,19],'train'),
    'screen-whole':(23_220_000,[4,5,4,5,10,11,4,5,0,2,6,8,10,11,14,23],'train'),
    'independent-whole':(23_320_000,list(range(24))+[4,5]*4,'train')})
def run(panel,tag):
    path={'parent':s.BASE,'original':s.ORIGINAL}.get(tag,D/(tag+'.pt'))
    root=D/'runs'/panel/tag;root.mkdir(parents=True,exist_ok=True)
    rows=[];player=ctrl=None
    for layout,st in s.starts(panel):
        key=st['seed'];f=root/(str(key)+'.json')
        if not f.exists():
            if player is None:player,ctrl=s.model(path)
            o=[];init=[];action=[]
            def record(obs,h,a):
                if panel=='demonstrate':
                    if not init:init.append(h.copy())
                    o.append(obs);action.append(a)
            r=s.run_episode(player,ctrl,layout,st,record)
            if o:np.savez_compressed(f.with_suffix('.npz'),observations=o,initial_history=init[0],raw_actions=action)
            s.dump(f,r)
        rows.append(s.read(f))
    report={name:s.stats([r for r in rows if pred(r)]) for name,pred in [('all',lambda r:True),('target',lambda r:r['layout'] in (4,5)),('next',lambda r:r['layout'] in (10,11)),('other',lambda r:r['layout'] not in (4,5))]}
    s.dump(root/'summary.json',report);print(panel,tag,[(k,r['goals'],r['upright_first']) for k,r in report.items()],flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for tag in sys.argv[2:]:run(sys.argv[1],tag)
