"""Measure the archived, paired original and protected actor openings at 0.4 m, +60 degrees."""
import json
from pathlib import Path
from statistics import median
import numpy as np

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'approach/runs/fit'

def read(p):
    return json.loads(p.read_text())

def main():
    actors=('original','starting','split')
    rows=[]
    for p in sorted((SOURCE/'original').glob('[0-9]*.json')):
        initial=read(p)
        if initial['layout'] not in (4,5):
            continue
        seed=initial['seed']
        case={'seed':seed,'layout':initial['layout']}
        coord=initial['initial_conditions']
        toward=np.asarray(coord['ball_xy'])-coord['robot_xy']
        toward/=np.linalg.norm(toward)
        traj={}
        for actor in actors:
            file=SOURCE/actor/p.name
            r=read(file)
            assert r['seed']==seed and r['initial_conditions']==coord
            with np.load(file.with_suffix('.npz')) as d:
                o=d['observations'];feet=d['feet'];raw=d['raw']
            i=50
            at_touch=round(initial['first_touch_s']/.02)
            with np.load(file.with_suffix('.npz')) as d:
                gap=float(100*np.linalg.norm(feet[at_touch,1]-d['ball'][at_touch]))
            sight=np.flatnonzero(o[:56,8]>.5)
            case[actor]={'first_kick':r['first_strike'],'goal':r['verified_success'],'fall':r['fall'],
                         'touch_s':r['first_touch_s'],'right_ankle_to_ball_cm_at_original_touch':gap,'saw_by_1.1s':bool(len(sight)),
                         'right_ankle_forward_cm_at_1s':float((feet[i,1,:2]-feet[0,1,:2])@toward*100),
                         'left_ankle_forward_cm_at_1s':float((feet[i,0,:2]-feet[0,0,:2])@toward*100),
                         'waist_yaw_target_at_0.68s':float(raw[34,13])}
            case[actor]['waist_yaw_deg']={str(t):float(np.rad2deg(o[round(t/.02),26])) for t in (.4,.58,.72,.82,1.)}
            traj[actor]=feet
        case['right_ankle_separation_cm']={str(t):float(100*np.linalg.norm(
            traj['starting'][round(t/.02),1]-traj['original'][round(t/.02),1])) for t in (.4,.58,.72,.82,1.0)}
        rows.append(case)
    result={}
    for k in actors:
        ss=[r[k] for r in rows]
        result[k]={'starts':len(ss),'first_kick':sum(r['first_kick'] for r in ss),'goals':sum(r['goal'] for r in ss),
                   'contact':sum(r['touch_s'] is not None for r in ss),'falls':sum(r['fall'] for r in ss),
                   'saw_by_1.1s':sum(r['saw_by_1.1s'] for r in ss),'median_right_ankle_forward_cm_at_1s':median(r['right_ankle_forward_cm_at_1s'] for r in ss),
                   'median_right_ankle_to_ball_cm_at_original_touch':median(r['right_ankle_to_ball_cm_at_original_touch'] for r in ss),
                   'median_left_ankle_forward_cm_at_1s':median(r['left_ankle_forward_cm_at_1s'] for r in ss)}
    separation={k:median(r['right_ankle_separation_cm'][k] for r in rows) for k in rows[0]['right_ankle_separation_cm']}
    yaw={k:median(r['starting']['waist_yaw_deg'][k]-r['original']['waist_yaw_deg'][k] for r in rows) for k in separation}
    data=dict(summary=result,median_right_ankle_separation_cm=separation,median_protected_minus_original_waist_yaw_deg=yaw,episodes=rows)
    (OUT/'opening-evidence.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(result));print(separation)
if __name__=='__main__':
    main()
