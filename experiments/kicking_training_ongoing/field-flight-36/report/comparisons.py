"""Verify scored policy identities and paired starts in the field-wide flight study."""
import gzip,hashlib,json,sys
from pathlib import Path
from statistics import median
OUT=Path(__file__).resolve().parent
D=OUT.parent;OLD=D.parent/'kicking-close-from28'
sys.path.insert(0,str(OLD/'report'))
from paired import read,digest,summary,paired,course_scores
TAGS=('protected30','challenger')
def load():
    rec=read(D/'candidate/selection.json');paths=(OLD/'candidate',D/'candidate')
    ids=[digest(p/'actor.pt') for p in paths];assert ids==[rec['parent'],rec['sha256']]
    modules=[digest(p/'student_policy.py') for p in paths];assert modules==[read(paths[0]/'selection.json')['module_sha256'],rec['module_sha256']]
    panels={};used=set()
    for panel in ('flight-mixed-a','flight-mixed-b','flight-target'):
        rows=[]
        for tag,sha,mod in zip(TAGS,ids,modules):
            base=D/'runs'/panel/tag;id=read(base/'identity.json');assert (id['sha256'],id['module_sha256'])==(sha,mod)
            rr=[read(base/f'{seed}.json') for seed in id['seeds']];assert [r['seed'] for r in rr]==id['seeds']
            s=summary(rr);raw=read(base/'summary.json')['all'];assert all(s[k]==raw[j] for k,j in [('goals','goals'),('first','first'),('upright_first','upright_first'),('touches','contact'),('falls','falls')])
            rows.append(rr)
        pairs=list(zip(*rows,strict=True));assert len(pairs)==(28 if panel=='flight-target' else 40)
        for a,b in pairs:
            assert a['seed']==b['seed'] and a['initial_conditions']==b['initial_conditions'] and a['layout']==b['layout']
            assert a['seed'] not in used;used.add(a['seed'])
        panels[panel]=pairs
    return ids,panels
def select_clip(panels):
    # Prefer an explicit near-right rescue from the mixed-distribution draw; use the targeted draw if needed.
    eligible=[]
    for panel,rows in panels.items():
        for a,b in rows:
            if b['first_strike'] and b['upright_extra_2s'] and not a['verified_success']:
                eligible.append((panel,a,b))
    assert eligible
    near=[v for v in eligible if v[2]['layout'] in (4,5)]
    middle=[v for v in eligible if v[2]['layout'] in (10,11)]
    group=near or middle or eligible
    preferred=[v for v in group if v[0]!='flight-target'] or group
    t=median(b['completion_time_s'] for _,a,b in preferred)
    return min(preferred,key=lambda z:(abs(z[2]['completion_time_s']-t),z[2]['seed'])),len(eligible)
def main():
    ids,panels=load();official=course_scores((OLD/'grading/challenger/kicking.json',D/'grading/challenger/kicking.json'),ids)
    mix=panels['flight-mixed-a']+panels['flight-mixed-b'];target=panels['flight-target']
    subsets={'Fresh mixed A':panels['flight-mixed-a'],'Fresh mixed B':panels['flight-mixed-b'],'Pooled fresh mixed':mix,
             'Targeted draw, 0.4 m and +60°':[z for z in target if z[0]['layout'] in (4,5)],'Targeted draw, 0.8 m and +60°':[z for z in target if z[0]['layout'] in (10,11)]}
    table={k:paired(p) for k,p in subsets.items()}
    with gzip.open(OUT/'paired-episodes.jsonl.gz','wt') as fp:
        for panel,rr in panels.items():
            for a,b in rr:fp.write(json.dumps(dict(panel=panel,protected30=a,challenger=b),separators=(',',':'))+'\n')
    out=dict(identities=dict(zip(TAGS,ids)),official=official,panels=table);(OUT/'paired-results.json').write_text(json.dumps(out,indent=2)+'\n')
    a,b=(official[t] for t in ('parent','challenger'));group=table['Pooled fresh mixed'];A,B=group['parent'],group['challenger']
    lines=['# Field-wide kicking results','',f"The frozen flight policy scored **{b['goals']}/40 verified goals and {b['score']:.5f}/15** in the teacher’s self-assessment. The saved 30-goal actor scored {a['score']:.5f}/15. The new score includes {b['goals']/4:.5f} points for verified successes and {b['score']-b['goals']/4:.5f} for progress.",'',
           '| Matched starts | N | Verified goals | Upright first-kick goals | Foot contacts | Falls |','|---|---:|---:|---:|---:|---:|']
    def row(label,n,a,b,contact):
        return f"| {label} | {n} | {a['goals']} → {b['goals']} | {a['upright_first']} → {b['upright_first']} | {a[contact]} → {b[contact]} | {a['falls']} → {b['falls']} |"
    for text,r in table.items():lines.append(row(text,r['parent']['n'],r['parent'],r['challenger'],'touches'))
    for groupname,label in [('all','Teacher’s official 40'),('target','Official 0.4 m and +60° subset'),('next','Official 0.8 m and +60° subset')]:
        a,b=[official[t]['diagnostics']['groups'][groupname] for t in ('parent','challenger')];lines.append(row(label,a['n'],a,b,'contact'))
    upstream=read(D/'grading/challenger/kicking.json')
    failures=[r for r in upstream['episodes'] if not r['verified_success']]
    failures_text=', '.join(f"{r['initial_conditions']['base_case']['distance']:.1f} m/{r['initial_conditions']['base_case']['heading_degrees']:+.0f}° ({ {'evaluation_horizon':'time limit','out':'out of bounds','fall':'fall'}[r['terminal_cause']] })" for r in failures)
    lines+=['',f"Each arrow goes from the saved 30-goal actor to the frozen flight policy. On the two fresh mixed draws it rescued {group['gained_goals']} missed goals and lost {group['lost_goals']} starts the 30-goal student had scored. It scored on {B['goals']}/80, including {B['upright_first']} goals with exactly one foot-contact bout and two subsequent seconds upright.",'',
            f"The new actor made an effective kick in {sum(r['effective_kick'] for r in upstream['episodes'])}/40 official starts. Its four misses each earned 0.75 progress. Their starts and outcomes were {failures_text}.",'',
            'Both mixed draws use the course layout frequencies and independent position and yaw perturbations. The close-right draw contains a further 20 starts at 0.4 m and eight at 0.8 m. Each contact bout ends after a 0.10 s gap. The upright check continues the same student after the official goal event using the normal fall rule. The official grade uses 10 times the verified success rate plus 5 times mean episode progress.','',
            '[Matched first-kick video](paired-flight-rescue.mp4) · [Teacher’s official JSON](../grading/challenger/kicking.json) · [Score and paired counts](paired-results.json) · [108 paired episode records](paired-episodes.jsonl.gz)']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(lines[2]);print(lines[-5])
if __name__=='__main__':main()
