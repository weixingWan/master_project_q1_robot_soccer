"""Optimize a short lower-body motor pulse using two existing Actor clock coordinates."""
from pathlib import Path
import json
import math
import sys
import numpy as np
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from screen import review
from course_evaluation.runner import _kicking_episode
from q1_soccer.play import StudentPlayback
from evaluate_q1 import fixed_cases
torch.set_num_threads(1)
review.PANELS['new']=(16_070_000,list(range(24)),'train')
PEAK=-((math.exp(-4*(-math.log((1-math.exp(-4))/4)/4))-1)-(math.exp(-4)-1)*(-math.log((1-math.exp(-4))/4)/4))
END=math.expm1(-4.)
def train():
    ck=torch.load(review.INCUMBENT,weights_only=True,map_location='cpu')
    # Signed peak raw-action increments. A symmetric bend preserves the summed sagittal foot angle.
    basis={}
    for tag,bend,offset_yaw in [('brace',.14,0.),('soft-brace',.065,0.),('brace-yaw',.095,-.09)]:
        action=torch.zeros(22)
        for j in (0,6):
            action[j]=-.45*bend;action[j+3]=bend;action[j+4]=-.55*bend;action[j+2]=offset_yaw
            if offset_yaw:action[j+1]=.25*offset_yaw;action[j+5]=-.32*offset_yaw
        if offset_yaw:action[13]=-.5*offset_yaw
        state={k:v.clone() for k,v in ck['actor'].items()}
        coef=action/(-PEAK)
        state['decoder.6.weight'][:,104]-=END*coef
        state['decoder.6.weight'][:,32]+=coef
        torch.save({**ck,'actor':state},D/(tag+'.pt'))
        basis[tag]=action.tolist()
    review.dump(D/'design.json',dict(parent=review.HASH,basis=basis,g_lanes=[104,32],elu_endpoint=END,negative_pulse_peak=PEAK,
        selection='Rank by goals, then fewer falls, then progress score on twelve matched hash-training starts. Only one arm advances to the preselected fresh 24 starts.'))
def runs(panel,tag):
    ctl=review.starts('screen')
    selected=[ctl[i] for i in [0,1,2,3,4,5,6,7,9,12,13,14]] if panel=='select' else review.starts('new')
    path=review.INCUMBENT if tag=='frozen' else D/(tag+'.pt')
    out=D/panel/tag;out.mkdir(parents=True,exist_ok=True); player=None
    for l,s in selected:
        f=out/f"{s['seed']}.json"
        if f.exists():continue
        if panel=='select' and tag=='frozen':
            data=json.loads((D.parent/'review/screen/frozen'/f.name).read_text())
        else:
            if player is None: player=StudentPlayback(path,reset_mode='default').player
            data=dict(layout=l,**_kicking_episode(player,fixed_cases()[l],s,duration_s=60.))
        review.dump(f,data)
    rs=[json.loads((out/f"{s['seed']}.json").read_text()) for _,s in selected]
    summary=review.counts(rs);summary['near_goals']=sum(r['goal'] for r in rs if r['layout'] in range(6,12));review.dump(out/'summary.json',summary)
    print(panel,tag,summary,flush=True);return summary
if __name__=='__main__':
    train();ref=runs('select','frozen')
    scores={k:runs('select',k) for k in ('soft-brace','brace','brace-yaw')}
    best=max(scores,key=lambda k:(scores[k]['goals'],-scores[k]['falls'],scores[k]['score']))
    review.dump(D/'selection.json',dict(best=best,training=scores,reference=ref))
    runs('new',best);runs('new','frozen')
