"""Audit paired frozen episodes and write the close-right first-kick study results."""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

OUT=Path(__file__).resolve().parent
D=OUT.parent
TAGS=('parent','challenger')
PANELS=('mixed-a','mixed-b','near-test')
BASE_SHA='81ea414008e075fc1f38de693defa4a3b351a7ff21e39bfae313288bc77d6c4f'

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def summary(rows):
    assert rows
    first=sum(r['first_strike'] for r in rows)
    upright=sum(bool(r['first_strike'] and r['upright_extra_2s']) for r in rows)
    score=sum(10*r['verified_success']+5*r['progress'] for r in rows)/len(rows)
    return dict(n=len(rows),goals=sum(r['verified_success'] for r in rows),first=first,
                upright_first=upright,upright_goals=sum(r['upright_extra_2s'] is True for r in rows),
                touches=sum(r['first_touch_s'] is not None for r in rows),falls=sum(r['fall'] for r in rows),
                post_contact_falls=sum(r['post_contact_fall'] for r in rows),score=score)

def paired(pairs):
    a,b=zip(*pairs)
    return dict(parent=summary(a),challenger=summary(b),
                gained_goals=sum(not old['verified_success'] and new['verified_success'] for old,new in pairs),
                lost_goals=sum(old['verified_success'] and not new['verified_success'] for old,new in pairs))

def load_pairs():
    receipt=read(D/'candidate/selection.json')
    expected=[BASE_SHA,receipt['sha256']]
    assert digest(D/'candidate/actor.pt')==expected[1]
    if receipt.get('module_sha256'):
        assert digest(D/'candidate/student_policy.py')==receipt['module_sha256']
    assert digest(D/'protected/actor.pt')==expected[0]
    result={};all_seeds=set()
    for panel in PANELS:
        both=[];seeds=None
        for tag,sha in zip(TAGS,expected):
            path=D/'runs'/panel/tag
            receipt=read(path/'identity.json')
            assert receipt['sha256']==sha
            if seeds is None:seeds=receipt['seeds']
            assert seeds==receipt['seeds']
            rr=[read(path/f'{s}.json') for s in seeds]
            assert [r['seed'] for r in rr]==seeds
            total=summary(rr);record=read(path/'summary.json')['all']
            assert all(total[k]==record[j] for k,j in [('goals','goals'),('first','first'),('upright_first','upright_first'),('falls','falls'),('touches','contact')])
            both.append(rr)
        assert len(seeds)==(28 if panel=='near-test' else 40)
        assert len(set(seeds))==len(seeds) and not all_seeds.intersection(seeds)
        all_seeds.update(seeds)
        pairs=list(zip(*both))
        for a,b in pairs:
            assert (a['initial_conditions'],a['seed'],a['layout'])==(b['initial_conditions'],b['seed'],b['layout'])
        result[panel]=pairs
    return result,expected

def choose_clip(groups):
    near=groups['near-test']
    cases=[(a,b) for a,b in near if a['layout'] in (4,5)]
    assert len(cases)==20
    eligible=[(a,b) for a,b in cases if b['first_strike'] and b['upright_extra_2s'] and not a['verified_success']]
    best=[(a,b) for a,b in eligible if a['first_touch_s'] is None] or eligible
    if best:
        times=median(b['completion_time_s'] for a,b in best)
        return min(best,key=lambda row:(abs(row[1]['completion_time_s']-times),row[1]['seed'])),'first-kick rescue',len(eligible)
    upright=[(a,b) for a,b in cases if b['first_strike'] and b['upright_extra_2s']]
    if upright:
        return min(upright,key=lambda row:row[1]['seed']),'matched upright first-kick goal',0
    return min(cases,key=lambda row:(-row[1]['progress'],row[1]['seed'])),'matched close-right attempt',0

def course_scores(paths,ids):
    scores={}
    for tag,path,sha in zip(TAGS,paths,ids):
        document=read(path);episodes=document['episodes']
        assert len(episodes)==40 and len({e['seed'] for e in episodes})==40
        goals=sum(e['verified_success'] for e in episodes)
        tiers=dict(sorted(Counter(str(e['progress']) for e in episodes).items()))
        total=10*goals/40+5*sum(e['progress'] for e in episodes)/40
        assert abs(total-document['task_score_out_of_15'])<1e-7 and goals==document['overall']['successes']
        # The upstream grader stores custom policy weights under the top-level policy identity.
        identity=document.get('checkpoint') or document.get('policy')
        assert sha in json.dumps(identity),('official checkpoint identity',path,identity)
        scores[tag]=dict(goals=goals,score=total,tiers=tiers,fall=sum(e['fall'] for e in episodes))
        diagnostics=path.parent/'diagnostics.json'
        diag=read(diagnostics)
        assert diag['replayed_episodes']==40 and diag['matched_all_official_fields']
        assert sha in json.dumps(diag['checkpoint'])
        assert diag['groups']['all']['goals']==goals
        scores[tag]['diagnostics']=diag
    return scores

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--parent-official',type=Path,default=D/'grading/parent/kicking.json')
    parser.add_argument('--challenger-official',type=Path,default=D/'grading/challenger/kicking.json')
    args=parser.parse_args()
    groups,ids=load_pairs()
    scores=course_scores((args.parent_official,args.challenger_official),ids)
    mixed=groups['mixed-a']+groups['mixed-b']
    ranges={'Fresh mixed A':groups['mixed-a'],'Fresh mixed B':groups['mixed-b'],'Pooled fresh mixed':mixed,
            '0.4 m, +60° on the targeted draw':[p for p in groups['near-test'] if p[0]['layout'] in (4,5)],
            '0.8 m, +60° on the targeted draw':[p for p in groups['near-test'] if p[0]['layout'] in (10,11)],
            '0.4 m, +60° on the mixed draws':[p for p in mixed if p[0]['layout'] in (4,5)]}
    table={label:paired(rows) for label,rows in ranges.items()}
    with gzip.open(OUT/'paired-episodes.jsonl.gz','wt') as f:
        for panel,rows in groups.items():
            for a,b in rows:f.write(json.dumps(dict(panel=panel,parent=a,challenger=b),separators=(',',':'))+'\n')
    result=dict(checkpoints=dict(zip(TAGS,ids)),official=scores,draws=table)
    (OUT/'paired-results.json').write_text(json.dumps(result,indent=2)+'\n')
    a,b=(scores[k] for k in TAGS)
    lines=['# Frozen close-right kicking evaluation','',
           f"The teacher awarded **{b['score']:.5f}/15 for {b['goals']}/40 goals** to the frozen challenger. This includes {b['goals']/4:.5f} points for verified goals and {b['score']-b['goals']/4:.5f} for progress. The protected actor earned {a['score']:.5f}/15 for {a['goals']}/40.",
           '','| Fresh starts | Starts | Goals | First-kick goals upright for two extra seconds | Foot contacts | Falls before episode end |',
           '|---|---:|---:|---:|---:|---:|']
    for label,row in table.items():
        a,b=(row[t] for t in TAGS)
        lines.append(f"| {label} | {a['n']} | {a['goals']} → {b['goals']} | {a['upright_first']} → {b['upright_first']} | {a['touches']} → {b['touches']} | {a['falls']} → {b['falls']} |")
    official=[scores[tag]['diagnostics']['groups']['all'] for tag in TAGS]
    a,b=official
    lines.append(f"| Teacher’s official 40 | 40 | {a['goals']} → {b['goals']} | {a['upright_first']} → {b['upright_first']} | {a['contact']} → {b['contact']} | {a['falls']} → {b['falls']} |")
    at_target=[scores[tag]['diagnostics']['groups']['target'] for tag in TAGS]
    a,b=at_target
    lines.append(f"| Teacher’s 0.4 m, +60° subset | {a['n']} | {a['goals']} → {b['goals']} | {a['upright_first']} → {b['upright_first']} | {a['contact']} → {b['contact']} | {a['falls']} → {b['falls']} |")
    common=table['Pooled fresh mixed']
    new=common['challenger']
    lines+=['',f"Each arrow goes from the protected 28-goal actor to the frozen challenger on the same starts. Across the 80 independent mixed starts, the challenger rescued {common['gained_goals']} goals and lost {common['lost_goals']} starts the parent scored. Of its {new['first']} first-kick goals, {new['upright_first']} remained upright for another two simulated seconds.",
            '', 'The targeted draw contains 20 new starts at 0.4 m and eight at 0.8 m, all at +60°. Its episodes are independent of both mixed panels. The teacher’s official scoring is ten times the verified success rate plus five times mean progress.',
            '', 'The first-kick diagnostic counts goals with one foot-contact bout before the ball first crosses the goal mouth. A gap of at least 0.10 s starts a new bout. The upright diagnostic continues the same actor after a verified goal using the course fall test for another two seconds.',
            '', '[Same-start first-kick video](paired-close-right.mp4) · [Opening measurements](OPENING.md) · [Paired episode records](paired-episodes.jsonl.gz) · [Score and paired counts](paired-results.json) · [Teacher’s scoring note](../SCORING.md)']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'official':[(k,scores[k]['goals'],scores[k]['score']) for k in TAGS],
                      'draws':[(k,v['parent']['goals'],v['challenger']['goals'],v['challenger']['upright_first']) for k,v in table.items()]}))
if __name__=='__main__':
    main()
