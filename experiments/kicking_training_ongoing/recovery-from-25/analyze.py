"""Pair complete teacher-verified episodes by seed and keep all failed outcomes."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
from review import ROOT,counts,read,dump

def summarize(panel,tag):
    d=ROOT/'review'/panel; A={r['seed']:r for r in map(read,(d/'frozen').glob('[0-9]*.json'))}
    B={r['seed']:r for r in map(read,(d/tag).glob('[0-9]*.json'))}
    assert set(A)==set(B) and len(A)==read(d/tag/'summary.json')['all']['n']
    assert all(A[s]['initial_conditions']==B[s]['initial_conditions'] for s in A)
    def group(keys):
        a=[A[k] for k in keys];b=[B[k] for k in keys]
        win=[x['seed'] for x,y in zip(b,a) if x['verified_success'] and not y['verified_success']]
        loss=[x['seed'] for x,y in zip(a,b) if x['verified_success'] and not y['verified_success']]
        def detail(rows):
            to_contact=[x for x in rows if x['first_touch_s'] is not None]
            leans=[x['max_precontact_tilt_deg'] for x in to_contact if x['max_precontact_tilt_deg'] is not None]
            return dict(**counts(rows),weak_first_retries=sum(x['weak_first'] and x['retry_before_crossing'] for x in rows),precontact_falls=sum(x['fall'] and x['first_touch_s'] is None for x in rows),median_preimpact_tilt_deg=median(leans) if leans else None,
                        terminal_counts=dict(Counter(x['terminal_cause'] for x in rows)),touched_median_s=median([x['first_touch_s'] for x in to_contact]) if to_contact else None)
        paired_tilt=[(x['max_precontact_tilt_deg'],y['max_precontact_tilt_deg']) for x,y in zip(a,b) if x['max_precontact_tilt_deg'] is not None and y['max_precontact_tilt_deg'] is not None]
        tilt=dict(n=len(paired_tilt),parent_median_deg=median(x for x,_ in paired_tilt),candidate_median_deg=median(y for _,y in paired_tilt),median_paired_change_deg=median(y-x for x,y in paired_tilt)) if paired_tilt else dict(n=0)
        return dict(parent=detail(a),candidate=detail(b),gained=win,lost=loss,paired_precontact_tilt=tilt)
    return {name:group(keys) for name,get in [('all',lambda i:True),('close',lambda i:6<=i<12),('close_right',lambda i:i in [10,11]),('far_right',lambda i:i in [22,23])] if (keys:=[s for s,r in A.items() if get(r['layout'])])}
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('panel');p.add_argument('tag');p.add_argument('out',type=Path)
    a=p.parse_args();dump(a.out,summarize(a.panel,a.tag))
