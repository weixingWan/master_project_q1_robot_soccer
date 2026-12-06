"""Build auditable pairwise results from native episodes and the instructor's official report."""
from collections import Counter
from pathlib import Path
import gzip,json
OUT=Path(__file__).resolve().parent;D=OUT.parent;P=D.parent/'kicking-flight-study'
def read(p):return json.loads(p.read_text())
def pairs(aa,bb,only=None):
    A={int(p.stem):read(p) for p in aa.glob('[0-9]*.json')}
    B={int(p.stem):read(p) for p in bb.glob('[0-9]*.json')}
    assert A.keys()==B.keys()
    out=[]
    for seed in sorted(A):
        a,b=A[seed],B[seed]
        assert a['seed']==b['seed']==seed and a['layout']==b['layout'] and a['initial_conditions']==b['initial_conditions']
        if only is None or only(a):out.append((a,b))
    return out
def summary(rows):
    return dict(n=len(rows),goals=sum(r['verified_success'] for r in rows),first=sum(r['first_strike'] for r in rows),
                upright_goals=sum(r['upright_extra_2s'] is True for r in rows),
                upright_first=sum(r['first_strike'] and r['upright_extra_2s'] is True for r in rows),
                falls=sum(r['fall'] for r in rows),touches=sum(r['first_touch_s'] is not None for r in rows),
                mean_progress=sum(r['progress'] for r in rows)/len(rows),
                score=sum(10*r['verified_success']+5*r['progress'] for r in rows)/len(rows))
def stats(rr):
    a,b=zip(*rr);ret=dict(parent=summary(a),challenger=summary(b))
    ret['paired']={}
    for metric,func in [('goals',lambda r:r['verified_success']),('upright_first',lambda r:r['first_strike'] and r['upright_extra_2s'] is True),('falls',lambda r:r['fall'])]:
        ret['paired'][metric]=dict(gained=sum(not func(x) and func(y) for x,y in rr),lost=sum(func(x) and not func(y) for x,y in rr))
    return ret
def main():
    fr=read(D/'candidate/selection.json')
    tar=lambda r:r['layout'] in (6,7,14,15)
    aa=pairs(D/'fresh/parent',D/'fresh/mid',tar);guard=pairs(D/'fresh/parent',D/'fresh/mid',lambda r:not tar(r));assert len(aa)==48 and len(guard)==16
    mixed={}
    for n in ('mid-mixed-a','mid-mixed-b'):
        mixed[n]=pairs(D/'mixed'/n/'parent',D/'mixed'/n/'challenger');assert len(mixed[n])==40
    allmix=mixed['mid-mixed-a']+mixed['mid-mixed-b']
    assert len({a['seed'] for a,b in aa+guard+allmix})==144
    groups={'Targeted training-partition confirmation':aa,'Guard starts':guard,'Fresh mixed A':mixed['mid-mixed-a'],'Fresh mixed B':mixed['mid-mixed-b'],'Pooled fresh mixed':allmix}
    formal=(D/'grading/challenger/diagnostics.json').exists()
    rawpoint={}
    if formal:
        old=P/'grading/challenger';new=D/'grading/challenger'
        official=pairs(old/'replay',new/'replay');assert len(official)==40
        for folder,key,sha in [(old,'parent',fr['parent']),(new,'challenger',fr['sha256'])]:
            raw=read(folder/'kicking.json');diag=read(folder/'diagnostics.json')
            assert raw['checkpoint']['checkpoint_sha256']==sha and diag['matched_all_official_fields']
            rawpoint[key]=raw['task_score_out_of_15']
        groups['Teacher 40']=official
    result={n:stats(v) for n,v in groups.items()}
    if formal:
        assert all(abs(result['Teacher 40'][k]['score']-v)<1e-10 for k,v in rawpoint.items())
    activity=sum(b['specialist_active'] for a,b in allmix)
    data=dict(candidate=fr,panels=result,interventions_in_fresh_mixed=activity)
    (OUT/'paired-results.json').write_text(json.dumps(data,indent=2)+'\n')
    with gzip.open(OUT/'paired-episodes.jsonl.gz','wt') as stream:
        for name,rr in groups.items():
            if name=='Pooled fresh mixed':continue
            for a,b in rr:stream.write(json.dumps(dict(panel=name,protected36=a,challenger=b),separators=(',',':'))+'\n')
    lines=['# Mid-range kicking assessment','']
    if formal:
        a,b=(result['Teacher 40'][t] for t in ('parent','challenger'))
        lines.extend([f"The frozen specialist scored **{b['goals']}/40 goals and {b['score']:.5f}/15** on the teacher’s assessment. The protected actor scored {a['goals']}/40 and {a['score']:.5f}/15. Of the specialist’s goals, {b['first']} came on the first kick and {b['upright_first']} were upright two seconds later.",''])
    lines.extend(['The specialist covers 0.8 m starts at −60° and 1.5 m starts facing straight. Both actors received identical initial conditions on each paired start. Each table entry shows the protected actor followed by the specialist.', '',
      '| Cohort | Starts | Verified goals | Upright first-kick goals | Falls | Score out of 15 |','|---|---:|---:|---:|---:|---:|'])
    order=(['Teacher 40'] if formal else [])+['Fresh mixed A','Fresh mixed B','Pooled fresh mixed','Targeted training-partition confirmation','Guard starts']
    for n in order:
        a,b=result[n]['parent'],result[n]['challenger']
        lines.append(f"| {n} | {a['n']} | {a['goals']} → {b['goals']} | {a['upright_first']} → {b['upright_first']} | {a['falls']} → {b['falls']} | {a['score']:.3f} → {b['score']:.3f} |")
    delta=result['Pooled fresh mixed']['paired']['goals']
    lines.extend(['',f"On the 80 fresh mixed starts, the specialist gained {delta['gained']} paired goals and lost {delta['lost']}. It used its specialist route in {activity} of the 80 runs. Both fresh panels followed the teacher’s 24-layout frequencies, using disjoint test-partition seeds selected before the runs. [Frozen identity](../candidate/selection.json) · [Paired summaries](paired-results.json) · [Paired episode records](paired-episodes.jsonl.gz)",''])
    if formal:
        b=result['Teacher 40']['challenger'];lines.extend([f"The teacher awarded {b['goals']/4:.3f} points for goals and {b['score']-b['goals']/4:.3f} for mean progress. The full native replay reproduced every official episode field. A first kick uses one foot-contact bout before the goal-mouth crossing. A 0.10 s gap starts a new bout. Balance uses the original fall rule for two seconds after the score. [Teacher JSON](../grading/challenger/kicking.json) · [Teacher CSV](../grading/challenger/kicking.csv) · [Replay diagnostics](../grading/challenger/diagnostics.json)",''])
    if (OUT/'paired-mid-strike.mp4').is_file():lines.append('The paired video shows a frozen specialist first-kick rescue with both runs synchronized to the same physical time. [Playable MP4](paired-mid-strike.mp4) · [Video provenance](paired-mid-strike.json)')
    (OUT/'RESULTS.md').write_text('\n'.join(lines).rstrip()+'\n')
if __name__=='__main__':main()
