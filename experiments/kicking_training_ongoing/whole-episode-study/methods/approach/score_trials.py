"""Compact paired evidence for the approach experiments using the native success definition."""
from collections import Counter
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent

def load(path):
    return {r['seed']:r for f in path.glob('*.json') for r in [json.loads(f.read_text())]}

def upright(r):
    return all(r.get(k) is True for k in ['task_success','verified_success','policy_imitation_eligible',
                                          'stable_kick','contact','recovered_after_touch']) and r['termination']=='goal'

def counts(rows):
    return dict(n=len(rows),upright_goals=sum(map(upright,rows)),contacts=sum(r['contact'] for r in rows),
                falls=sum(r['termination']=='fall' for r in rows),
                terminal_counts=dict(Counter(r['termination'] for r in rows)))

def pairing(before,after):
    common=sorted(before.keys()&after.keys())
    assert all(before[s]['initial_ball_xy_m']==after[s]['initial_ball_xy_m'] and
               before[s]['yaw_offset_deg']==after[s]['yaw_offset_deg'] and
               before[s]['ball_delay_steps']==after[s]['ball_delay_steps'] for s in common)
    added=sum(upright(after[s]) and not upright(before[s]) for s in common)
    lost=sum(upright(before[s]) and not upright(after[s]) for s in common)
    d=added+lost
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(added,lost)+1))/2**d) if d else 1.
    return dict(matched=len(common),control=counts([before[s] for s in common]),
                candidate=counts([after[s] for s in common]),rescued=added,lost=lost,
                paired_exact_two_sided_p=p)

def summarize():
    results={}
    ctl=load(HERE.parent/"native/screen/settle")
    for folder in sorted((HERE/"screen").iterdir()):
        rows=load(folder)
        if not rows:
            continue
        by={}
        for key in ['distance','heading_degrees']:
            by[key]={str(v):counts([r for r in rows.values() if r['initial_conditions'][key]==v])
                     for v in sorted({r['initial_conditions'][key] for r in rows.values()})}
        results[folder.name]=dict(**counts(list(rows.values())),groups=by,matched_settle=pairing(ctl,rows))
    a,b=load(HERE/'transfer/settle'),load(HERE/'transfer/early-runup')
    transfer=pairing(a,b)
    seed_list=json.loads((HERE/'protocol-transfer.json').read_text())['seeds']
    transfer['cohorts']=[]
    for i in range(3):
        subset=set(seed_list[i*40:(i+1)*40])
        transfer['cohorts'].append(pairing({k:v for k,v in a.items() if k in subset},
                                          {k:v for k,v in b.items() if k in subset}))
    transfer['by_start_distance_m']={
        str(d):pairing({s:v for s,v in a.items() if v['initial_conditions']['distance']==d},
                       {s:v for s,v in b.items() if v['initial_conditions']['distance']==d})
        for d in (.4,.8,1.5,3.)}
    return dict(train_screen=results,paired_transfer=transfer,
                transfer_planned=120,teacher_course_seeds_used=False)

if __name__=="__main__":
    report=summarize()
    path=HERE/"results.json"
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(report,indent=2)+'\n')
    temp.replace(path)
    print({key:(r['upright_goals'],r['n'],r['contacts'],r['falls']) for key,r in report['train_screen'].items()})
    print({k:v for k,v in report['paired_transfer'].items() if k not in ('cohorts','by_start_distance_m')})
