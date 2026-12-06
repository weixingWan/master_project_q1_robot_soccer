"""Summarize matched course episodes and two independently drawn panels."""
import collections
import gzip
import json
from pathlib import Path

from evaluate import D, START, ORIG, counts, digest, dump, read, starts

def compare(a,b):
    assert [(r['seed'],r['initial_conditions']) for r in a]==[(r['seed'],r['initial_conditions']) for r in b]
    return dict(gained=sum(y['verified_success'] and not x['verified_success'] for x,y in zip(a,b)),
                lost=sum(x['verified_success'] and not y['verified_success'] for x,y in zip(a,b)))

def summarize(rows):
    metrics=counts(rows)
    misses=[r for r in rows if not r['verified_success']]
    metrics['miss_outcomes']=dict(collections.Counter(r['terminal_cause'] for r in misses))
    metrics['miss_no_touch']=sum(r['first_touch_s'] is None for r in misses)
    return metrics

def main():
    selection=read(D/'candidate/selection.json')
    tags=['original','starting','challenger']
    paths=[D.parent/'kicking-full-goal-20261206/course-submission/kicking.json',D.parent/'kicking-recovery-from25/official/kicking.json',D/'official/kicking.json']
    if not paths[0].exists():paths[:2]=[D.parent/'whole-episode-study/course-submission/kicking.json',D.parent/'recovery-from-25/official/kicking.json']
    shas=dict(zip(tags,[digest(ORIG),digest(START),selection['sha256']]))
    scores={};official={}
    for tag,path in zip(tags,paths):
        rep=read(path);assert rep['checkpoint']['checkpoint_sha256']==shas[tag]
        rows=rep['episodes'];assert len(rows)==40
        official[tag]=rows;scores[tag]=dict(goals=sum(r['verified_success'] for r in rows),falls=sum(r['fall'] for r in rows),score=rep['task_score_out_of_15'])
    for tag in tags:
        diag=D/'official-diagnostics'/tag/'summary.json'
        if diag.exists():
            extra=read(diag);assert extra['sha256']==shas[tag] and extra['counts']['goals']==scores[tag]['goals']
            scores[tag].update(first=extra['counts']['first'],first030=extra['counts']['first030'],post_falls=extra['counts']['post_falls'])
    scores['paired_vs_starting']=compare(official['starting'],official['challenger'])
    panels={};pool={tag:[] for tag in tags};records=[]
    for p in ('mixed-a','mixed-b'):
        by_tag={}
        for tag in tags:
            root=D/'runs'/p/tag;ident=read(root/'identity.json')
            assert ident['sha256']==shas[tag]
            ss=starts(p);assert ident['seeds']==[st['seed'] for _,st in ss]
            rows=[read(root/(str(st['seed'])+'.json')) for _,st in ss]
            assert [r['seed'] for r in rows]==ident['seeds']
            assert all(r['layout']==l for (l,_),r in zip(ss,rows))
            assert counts(rows)==read(root/'summary.json')['all']
            by_tag[tag]=rows;pool[tag]+=rows
            records.extend(dict(panel=p,actor=tag,actor_sha256=shas[tag],**r) for r in rows)
        panels[p]={tag:summarize(rr) for tag,rr in by_tag.items()}
        panels[p]['paired_vs_starting']=compare(by_tag['starting'],by_tag['challenger'])
    selections={'all':lambda r:True,'point-eight-plus-sixty':lambda r:r['layout'] in (10,11),
                'all-point-eight':lambda r:6<=r['layout']<12}
    for d in (.4,.8,1.5,3.):
        selections[f'{d:g}m']=lambda r,d=d:r['initial_conditions']['base_case']['distance']==d
    pooled={}
    for group,pred in selections.items():
        sub={tag:[r for r in rr if pred(r)] for tag,rr in pool.items()}
        pooled[group]={tag:summarize(rr) for tag,rr in sub.items()}
        pooled[group]['paired_vs_starting']=compare(sub['starting'],sub['challenger'])
    assert all(len(rr)==len({r['seed'] for r in rr})==80 for rr in pool.values())
    with gzip.open(D/'per-episode.jsonl.gz','wt') as out:
        for r in records:out.write(json.dumps(r,separators=(',',':'))+'\n')
    a,b=pooled['all']['starting'],pooled['all']['challenger']
    promote=scores['challenger']['goals']>25 and b['goals']>a['goals'] and b['first']>a['first']
    result=dict(frozen=selection['sha256'],official=scores,panels=panels,pooled=pooled,recommend_for_submission=promote)
    extra_paths=[D/'follow-through'/f'{tag}.json' for tag in tags[1:]]
    if all(f.is_file() for f in extra_paths):
        follow={tag:read(f) for tag,f in zip(tags[1:],extra_paths)}
        for tag,r in follow.items():assert r['goals']==pooled['all'][tag]['goals'] and r['sha256']==shas[tag]
        shared=set.intersection(*[{x['seed'] for x in r['episodes']} for r in follow.values()])
        result['two_seconds_after_goal']={tag:{**{k:r[k] for k in ('goals','upright','first_kick_goals','upright_first')},'common_scoring_starts':len(shared),'common_upright':sum(x['upright'] and x['seed'] in shared for x in r['episodes'])} for tag,r in follow.items()}
    dump(D/'outcomes.json',result)
    lines=['# First-kick goals and upright follow-through','',
           f"The frozen **{selection['winner']}** actor scored **{scores['challenger']['goals']}/40** on the instructor’s assessment, worth **{scores['challenger']['score']:.3f}/15**. "
           +('It cleared the recorded submission criteria.' if promote else 'The new actor is saved separately. The original submission stays in place because the new actor fell short of the predeclared fresh-start improvement over the +60° starting actor.'),
           '', '| Evaluation | Original submission | +60° starting actor | Trained actor |','|---|---:|---:|---:|']
    def table(name,group,field,den=''):
        return '| '+' | '.join([name]+[str(group[t][field])+den for t in tags])+' |'
    lines += [table('Instructor goals',scores,'goals','/40'),table('Fresh mixed A',panels['mixed-a'],'goals','/40'),table('Fresh mixed B',panels['mixed-b'],'goals','/40'),
              table('Pooled fresh first-kick goals',pooled['all'],'first','/80'),table('Pooled fresh goals, any kick',pooled['all'],'goals','/80'),
              table('Pooled fresh falls after contact',pooled['all'],'post_falls','/80'),table('Pooled fresh falls at any time',pooled['all'],'falls','/80'),
              table('Pooled first-kick goals at the 0.30 s gap',pooled['all'],'first030','/80'),'','## Aim and balance by starting distance','',
              '| Fresh mixed starts | Paired starts | Starting goals | Trained goals | Starting first-kick goals | Trained first-kick goals | Starting / trained post-contact falls |','|---|---:|---:|---:|---:|---:|---:|']
    for group in ['0.4m','0.8m','1.5m','3m','point-eight-plus-sixty']:
        a,b=[pooled[group][t] for t in tags[1:]]
        label='0.8 m at +60°' if group=='point-eight-plus-sixty' else group
        lines.append(f"| {label} | {a['n']} | {a['goals']} | {b['goals']} | {a['first']} | {b['first']} | {a['post_falls']} / {b['post_falls']} |")
    a,b=[pooled['all'][t] for t in tags[1:]]
    ab=pooled['all']['paired_vs_starting']
    lines += ['',f"On the 80 fresh matched starts the trained actor gained {ab['gained']} goals and lost {ab['lost']} previous goals. Its median first-release heading error was {b['angle_median']:.1f}° compared with {a['angle_median']:.1f}° for the starting actor. Heading error uses first releases with measured speed of at least 0.2 m/s. A straight-line projection from release pointed inside the goal mouth on {b['on_target']}/80 starts for the trained actor and {a['on_target']}/80 for the starting actor. Actual verified goals determine the results.",'',
              'A first-kick goal is an instructor-verified goal with one foot–ball contact bout before the initial goal-mouth crossing. A second bout requires at least 0.10 s off the ball. The 0.30 s row tests sensitivity to rapid recontacts. The balance count covers falls between first foot contact and the instructor’s episode termination. An upright finish covers the simulated episode only.','',
              '## Validation before the freeze','','| Finalist | Verified goals on 36 | Verified goals on 40 | First-kick goals on 76 | Falls after contact on 76 |','|---|---:|---:|---:|---:|']
    for tag,row in selection['validation'].items():
        lines.append(f"| {tag} | {row['qualify']['goals']} | {row['confirm']['goals']} | {row['combined']['first']} | {row['combined']['post_falls']} |")
    lines += ['','The 24 layouts use the instructor’s four distances, three headings and two ball positions. Each fresh panel uses the same layout frequencies and jitter bounds as the course. Perturbation seeds are independent across panels, disjoint from training and validation, and paired across actors. The official 40 uses the instructor’s fixed seeds.','','[Freeze record](candidate/selection.json) · [Official 40](official/kicking.json) · [All fresh episodes](per-episode.jsonl.gz) · [Paired outcomes](outcomes.json)']
    if all('first' in scores[t] for t in tags):
        lines.extend(['','## First kicks on the instructor assessment','', '| Instructor assessment | Original submission | +60° starting actor | Trained actor |','|---|---:|---:|---:|',table('Verified first-kick goals, 0.10 s gap',scores,'first','/40'),table('Verified first-kick goals, 0.30 s gap',scores,'first030','/40'),table('Falls after contact',scores,'post_falls','/40'),'','Every instrumented episode reproduced all fields shared with the official report.'])
    if 'two_seconds_after_goal' in result:
        a,b=[result['two_seconds_after_goal'][t] for t in tags[1:]]
        lines.extend(['','## Balance two seconds beyond the scored goal','',f"The starting actor stayed upright through two extra seconds on {a['upright']}/{a['goals']} fresh goals, and the trained actor on {b['upright']}/{b['goals']}. Among their respective first-kick goals, the counts were {a['upright_first']}/{a['first_kick_goals']} and {b['upright_first']}/{b['first_kick_goals']}. On the same {a['common_scoring_starts']} starts where both scored, {a['common_upright']} starting-actor and {b['common_upright']} trained-actor finishes stayed upright. This additional diagnostic begins at the grader’s goal termination."])
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
