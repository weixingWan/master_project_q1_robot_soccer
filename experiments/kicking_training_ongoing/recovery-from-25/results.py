"""Build the result directly from ordered instructor rows and matched held-out records."""
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median
from analyze import summarize
from review import ROOT,BASE,SHA,digest,read,dump

def official(row):
    episodes=row['episodes'];n=len(episodes)
    assert n==40 and row['overall']['successes']==sum(r['verified_success'] for r in episodes)
    def summarize_group(xs):
        return dict(n=len(xs),goals=sum(r['verified_success'] for r in xs),contacts=sum(r['first_touch_s'] is not None for r in xs),falls=sum(r['fall'] for r in xs),postcontact_falls=sum(r['fall'] and r['first_touch_s'] is not None for r in xs),score=sum(10*r['verified_success']+5*r['progress'] for r in xs)/len(xs))
    result={'all':summarize_group(episodes)}
    for i in (.4,.8,1.5,3.):
        result[str(i)]=summarize_group([r for r in episodes if r['initial_conditions']['base_case']['distance']==i])
    result['close_right']=summarize_group([r for r in episodes if r['initial_conditions']['base_case']['distance']==.8 and r['initial_conditions']['base_case']['heading_degrees']==60])
    assert abs(result['all']['score']-row['task_score_out_of_15'])<1e-8
    return result
def main():
    frozen=read(ROOT/'candidate/selection.json');sha=frozen['winner_sha256']
    parent_file=ROOT.parent/'kicking-full-goal-20261206/course-submission/actor.pt'
    if not parent_file.exists():parent_file=ROOT.parent/'whole-episode-study/course-submission/actor.pt'
    assert digest(BASE)==digest(parent_file)==SHA and digest(ROOT/'candidate/actor.pt')==sha
    a,b=[read(p) for p in (parent_file.with_name('kicking.json'),ROOT/'official/kicking.json')]
    assert a['checkpoint']['checkpoint_sha256']==SHA and b['checkpoint']['checkpoint_sha256']==sha
    assert all((x['seed'],x['initial_conditions'])==(y['seed'],y['initial_conditions']) for x,y in zip(a['episodes'],b['episodes'],strict=True))
    oa,ob=official(a),official(b)
    course=dict(parent=oa,candidate=ob,gained=[x['seed'] for x,y in zip(b['episodes'],a['episodes']) if x['verified_success'] and not y['verified_success']],lost=[x['seed'] for x,y in zip(a['episodes'],b['episodes']) if x['verified_success'] and not y['verified_success']])
    held={tag:summarize(tag,'challenger') for tag in ['mixed','close']}
    telemetry={tag:read(ROOT/'telemetry'/tag/'summary.json') for tag in ('frozen','challenger')}
    checks={p.name:{d.name:read(d/'summary.json') for d in p.iterdir() if (d/'summary.json').is_file()} for p in (ROOT/'review').iterdir()}
    whole=read(ROOT/'continuation/whole-goals/manifest.json');c=Counter(t['uncorrected_terminal'] for t in whole['episodes'])
    promoted=ob['all']['goals']>oa['all']['goals'] and held['mixed']['all']['candidate']['goals']>=held['mixed']['all']['parent']['goals']
    dump(ROOT/'outcomes.json',dict(frozen=frozen,official=course,holdouts=held,secondary_telemetry=telemetry,validation=checks,training_whole_goals=whole['total'],original_sha256=SHA,promoted=promoted))
    with gzip.open(ROOT/'per-episode.jsonl.gz','wt',encoding='utf-8') as stream:
        for p in sorted((ROOT/'review').glob('*/*/[0-9]*.json')):
            identity=read(p.parent/'identity.json')
            stream.write(json.dumps(dict(panel=p.parent.parent.name,actor=p.parent.name,sha256=identity['sha256'],episode=read(p)),separators=(',',':'))+'\n')
    target=ROOT/'RESULTS.md'
    lines=['# Continuing the 25-goal kicking Actor',
           '',f"The frozen challenger **{frozen['winner']}** scored **{ob['all']['goals']}/40** on the instructor’s assessment, worth **{ob['all']['score']:.3f}/15**. "+('It qualifies as the new submission candidate under the recorded promotion rule.' if promoted else 'The original 25/40 Actor remains the submission choice under the recorded promotion rule.'),'',
           '| Paired starts | Original goals | Trained goals | Original falls | Trained falls | Gained / lost goals |','|---|---:|---:|---:|---:|---:|']
    def line(label,p,q,g,l):
        return f"| {label} | {p['goals']}/{p['n']} | {q['goals']}/{q['n']} | {p['falls']} | {q['falls']} | {g} / {l} |"
    lines.append(line('Instructor assessment',oa['all'],ob['all'],len(course['gained']),len(course['lost'])))
    for panel,title in [('mixed','Fresh course-frequency starts'),('close','Fresh 0.8 m starts')]:
        r=held[panel]['all'];lines.append(line(title,r['parent'],r['candidate'],len(r['gained']),len(r['lost'])))
    lines+=['','## Finding the ball and staying upright','','| Starts at 0.8 m and +60° | Sustained sight by 2 s | Foot contact | Verified goals | Falls |','|---|---:|---:|---:|---:|']
    for tag,name in [('frozen','Original'),('challenger','Trained')]:
        side='parent' if tag=='frozen' else 'candidate'
        rs=[held[p]['close_right'][side] for p in ('mixed','close')];n=sum(r['n'] for r in rs)
        ns=sum(telemetry[tag][p]['right_sustained_by_2s'] for p in ('mixed','close'))
        lines.append(f"| {name}, two disjoint fresh draws | {ns}/{n} | {sum(r['contacts'] for r in rs)}/{n} | {sum(r['goals'] for r in rs)}/{n} | {sum(r['falls'] for r in rs)} |")
    lines+=['','Sustained sighting requires three independent camera deliveries within a five-delivery window. Both actors received the same perturbations on each paired start. The 24-start focused draw gives equal weight to the three headings at 0.8 m. The 40-start mixed draw follows the instructor’s layout frequencies. Both use up to 5 cm position jitter and 5° yaw jitter.','',
           '## Recovery after contact','','| Fresh panel | Post-contact falls, original → trained | Weak opening strikes, original → trained | Goals following any eligible later contact, original → trained | Goals following a distinct second strike, original → trained |','|---|---:|---:|---:|---:|']
    for panel,name in [('mixed','40 course-frequency'),('close','24 close')]:
        r=held[panel]['all'];x,y=r['parent'],r['candidate']
        lines.append(f"| {name} | {x['postcontact_falls']} → {y['postcontact_falls']} | {x['weak']} → {y['weak']} | {x['goals_after_retry']} → {y['goals_after_retry']} | {telemetry['frozen'][panel]['verified_retry_goals']} → {telemetry['challenger'][panel]['verified_retry_goals']} |")
    lines+=['','| Starts where both actors touched the ball | Paired episodes | Median peak tilt before impact, original → trained | Median within-start tilt change |','|---|---:|---:|---:|']
    for panel,name in [('mixed','40 course-frequency'),('close','24 close')]:
        t=held[panel]['all']['paired_precontact_tilt']
        if t['n']:lines.append(f"| {name} | {t['n']} | {t['parent_median_deg']:.1f}° → {t['candidate_median_deg']:.1f}° | {t['median_paired_change_deg']:+.1f}° |")
    lines+=['','Tilt uses the maximum body inclination during the last 0.30 s before first foot contact, computed from the student’s gravity measurement. Comparing only paired touches controls for the new contacts created by improved search.','']
    lines+=['','An eligible later contact comes after a gap of 0.30 s and happens before the ball enters the goal. A distinct second strike additionally requires 0.50 s without contact, 0.10 m of separation and a 0.20 m/s change in ball velocity on recontact. A weak opening strike has horizontal release speed below 1 m/s.','',
            '## What was trained','',f"- Replayed all 68 original pre-impact states exactly, including first-touch time, final outcome, step count and goalward ball travel. Short alternative motor commands turned {c['fall']} falls and {c['out']} outs into verified goals. All {whole['total']} corrected runs were recollected from the original perturbed reset through the final goal and checked with the instructor’s trajectory validator. The student uses ordinary delayed observations and proprioception.",
            '- Trained the search controller from causal camera and body histories. The launch-and-search candidate transfers this controller into the earlier range-sensitive launch policy descended from the protected Actor. The first-layer camera features and learned search actions use the course sensors. The 18/36 versus 13/36 common validation result includes 5/8 versus 0/8 close-right goals.',
            '- Trained balance and second-strike corrections from matched native interventions, complete scoring trajectories and physically distinct reapproaches. Some trained components improved a narrow panel and regressed on another. The qualification table includes those results.',
            '', 'The [first-strike analysis](FIRST_STRIKE.md) quantifies first-release direction and the number of misses that still offered a playable ball.','','## Selection and reproducibility','',
            '| Actor | Common validation, goals / 36 | Confirmation, goals / 40 | Close-right goals on common | Post-contact falls on common |','|---|---:|---:|---:|---:|']
    for tag,v in sorted(checks['common'].items(),key=lambda it:(-it[1]['all']['goals'],it[0])):
        confirm=checks['confirm'].get(tag,{}).get('all',{}).get('goals','—')
        lines.append(f"| {tag} | {v['all']['goals']} | {confirm} | {v['close_right']['goals']}/{v['close_right']['n']} | {v['all']['postcontact_falls']} |")
    lines+=['',f"Parent SHA-256 is `{SHA}`. Frozen challenger SHA-256 is `{sha}`. The two held-out candidate panels and the instructor assessment started after the selection record was written. The course uses revision `a16664cc2ff785dac42943b9ce3b55958f51cd3d`. The robot, ball dynamics, cameras, fall rules and instructor verification are the same throughout.",'',
            'The single-file [trained Actor](candidate/actor.pt) loads in the standard student playback. [Freeze record](candidate/selection.json) · [Official grader report](official/kicking.json) · [Matched results](outcomes.json) · [Per-episode records](per-episode.jsonl.gz) · [Evaluation protocol](protocol.md) · [Complete training goal index](continuation/whole-goals/manifest.json).','']
    target.write_text('\n'.join(lines))
if __name__=='__main__':main()
