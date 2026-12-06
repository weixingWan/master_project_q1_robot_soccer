"""Paired training-only instructor episodes with release, contact and pre-impact traces."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import evaluate as e
from q1_soccer.play import StudentPlayback
e.prior.PANELS.update({
'handback':(18242000,[4,5,10,11,22,23]*2+[0,1,2,3,12,13,14,15,16,17,6,8],'train'),
'fit':(18200000,list(range(24))+[0,1,2,3,4,5,12,13,14,15,16,17],'train'),
'fit-more':(18205000,[0,2,4,12,14,16,1,3,5,13,15,17,10,11]*2,'train'),
'search':(18210000,[0,1,2,3,4,5,12,13,14,15,16,17,10,11,8,20],'train'),
'fresh':(18222000,list(range(24))+[0,2,4,10,11,12,14,16],'train')})
def run(panel,tag):
    ck=e.START if tag=='incumbent' else P/(tag+'.pt')
    sha=e.digest(ck);assert tag!='incumbent' or sha==e.H
    starts=e.starts(panel);out=P/'runs'/panel/tag;out.mkdir(exist_ok=True,parents=True)
    ident=dict(actor=tag,sha256=sha,starts=starts)
    if (out/'identity.json').exists():assert e.read(out/'identity.json')==json.loads(json.dumps(ident))
    else:e.dump(out/'identity.json',ident)
    player=StudentPlayback(ck,reset_mode='default').player
    feet=[player.model.body(n).id for n in player.cfg['asset']['foot_names']]
    rows=[]
    for layout,st in starts:
        file=out/f"{st['seed']}.json"
        if not file.exists():
            obs=[];raw=[];feet_xy=[];ball=[];begin=[]
            def trace(o,h,a):
                if not begin:begin.append(h)
                obs.append(o);raw.append(a);feet_xy.append(player.data.xpos[feet,:2].copy())
                ball.append(player.data.qpos[player.ball_addr:player.ball_addr+2].copy())
            store=panel in ['fit','fit-more']
            result=e.episode(player,layout,st,trace if store else None)
            if store:
                np.savez_compressed(file.with_suffix('.npz'),observations=obs,raw_actions=raw,feet=feet_xy,ball=ball,initial_history=begin[0])
            e.dump(file,result)
        rows.append(e.read(file))
    summary=e.counts(rows)
    summary['by_distance']={str(dist):e.counts([r for r in rows if r['initial_conditions']['base_case']['distance']==dist]) for dist in sorted({r['initial_conditions']['base_case']['distance'] for r in rows})}
    e.dump(out/'summary.json',summary);print(panel,tag,{k:v for k,v in summary.items() if k!='by_distance'},flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for tag in sys.argv[2:]:run(sys.argv[1],tag)
