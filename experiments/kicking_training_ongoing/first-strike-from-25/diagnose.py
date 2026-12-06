"""Describe the two completed, post-freeze kicking assessments using their existing receipts."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PANELS = ('mixed-a', 'mixed-b')
ACTORS = ('starting', 'challenger')
BASE = 'b9736b637fc232cb95c7b428d1f5022c1dd11c36f7f1bcb22fbff6a09b6acd79'
CATEGORIES = ('first-strike goal', 'no foot contact', 'contact then fall', 'weak release', 'wide release', 'other')
WEAK_SPEED = 1.0
HALF_GOAL = 1.30


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def measured(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def classify(row):
    if row['first_strike']:
        check(row['verified_success'] and row['first_touch_s'] is not None, 'Invalid first-strike goal')
        return CATEGORIES[0]
    if row['first_touch_s'] is None:
        return CATEGORIES[1]
    if row['fall']:
        return CATEGORIES[2]
    release = row.get('release') or {}
    speed, lateral = release.get('speed'), release.get('projected_y')
    if measured(speed) and speed < WEAK_SPEED:
        return CATEGORIES[3]
    if measured(speed) and speed >= WEAK_SPEED and measured(lateral) and abs(lateral) >= HALF_GOAL:
        return CATEGORIES[4]
    return CATEGORIES[5]


def evidence(row):
    release = row.get('release') or {}
    return dict(category=classify(row), verified_goal=row['verified_success'], first=row['first_strike'],
                first030=row['first_strike_030'], terminal=row['terminal_cause'], contact=row['first_touch_s'] is not None,
                post_fall=row['post_contact_fall'], speed=release.get('speed'), error_deg=release.get('error_deg'),
                projected_y=release.get('projected_y'), pre_tilt=row.get('pre_tilt'), post_tilt=row.get('post_tilt'))


def totals(rows, actor):
    r = [x[actor] for x in rows]
    counts = Counter(v['category'] for v in r)
    categories = {key: counts[key] for key in CATEGORIES}
    first = sum(v['first'] for v in r)
    check(sum(categories.values()) == len(rows) and sum(categories[k] for k in CATEGORIES[1:]) == len(rows)-first,
          'Opening failure counts do not partition the rows')
    return dict(starts=len(r), goals=sum(v['verified_goal'] for v in r), first=first,
                first030=sum(v['first030'] for v in r), contacts=sum(v['contact'] for v in r),
                post_falls=sum(v['post_fall'] for v in r), recovered_after_failed_opening=sum(v['verified_goal'] and not v['first'] for v in r),
                categories=categories)


def paired_metrics(rows):
    both = [x for x in rows if x['starting']['contact'] and x['challenger']['contact']]
    changes = {}
    for key in ('speed', 'error_deg', 'pre_tilt', 'post_tilt', 'projected_y'):
        vals = []
        for x in both:
            a, b = x['starting'][key], x['challenger'][key]
            if measured(a) and measured(b):
                vals.append(abs(b)-abs(a) if key == 'projected_y' else b-a)
        changes[key] = dict(n=len(vals), median=median(vals) if vals else None)
    def transitions(subset):
        return dict(n=len(subset), first_gains=sum(not x['starting']['first'] and x['challenger']['first'] for x in subset),
                    first_losses=sum(x['starting']['first'] and not x['challenger']['first'] for x in subset))
    aimed = [x for x in both if all(measured(x[a]['projected_y']) for a in ACTORS) and
             abs(x['starting']['projected_y']) >= HALF_GOAL and abs(x['challenger']['projected_y']) < HALF_GOAL]
    upright = [x for x in both if x['starting']['post_fall'] and not x['challenger']['post_fall']]
    return dict(matched_contacts=len(both), paired_changes=changes,
                wide_to_inside=transitions(aimed), fall_to_upright=transitions(upright))


def summarize(rows):
    a, b = (totals(rows, actor) for actor in ACTORS)
    gained = [x for x in rows if not x['starting']['first'] and x['challenger']['first']]
    lost = [x for x in rows if x['starting']['first'] and not x['challenger']['first']]
    check(b['first']-a['first'] == len(gained)-len(lost), 'Paired first-strike accounting failed')
    table = {origin:dict(Counter(x['challenger']['category'] for x in rows if x['starting']['category']==origin)) for origin in CATEGORIES}
    check(all(sum(v.values())==a['categories'][k] for k,v in table.items()), 'Paired transition rows do not match')
    check(all(sum(v.get(k,0) for v in table.values())==b['categories'][k] for k in CATEGORIES), 'Paired transition columns do not match')
    return dict(starting=a, challenger=b, first_gained=len(gained), first_lost=len(lost), transitions=table,
                all=paired_metrics(rows), gained=paired_metrics(gained), lost=paired_metrics(lost))


def collect(root):
    selection_path = root/'candidate/selection.json'
    folders = {(p,a):root/'runs'/p/a for p in PANELS for a in ACTORS}
    # Check both panels for completion before reading any outcome. Summaries are the evaluator's final atomic writes.
    if not selection_path.is_file() or not all((folder/'summary.json').is_file() for folder in folders.values()):
        raise SystemExit('Waiting for a frozen candidate and both completed 40-start panels for both Actors.')
    sel = read(selection_path)
    hashes = {'starting':fingerprint(root/'protected/starting-actor.pt'), 'challenger':fingerprint(root/'candidate/actor.pt')}
    check(hashes['starting'] == BASE == sel['parent'] and hashes['challenger'] == sel['sha256'], 'Checkpoint identity mismatch')
    rows = []
    for panel in PANELS:
        ids = {a:read(folders[panel,a]/'identity.json') for a in ACTORS}
        seeds = ids['starting']['seeds']
        check(len(seeds)==40 and len(set(seeds))==40 and ids['challenger']['seeds']==seeds, 'Panel seeds do not match')
        for a in ACTORS:
            check(ids[a]['panel']==panel and ids[a]['tag']==a and ids[a]['sha256']==hashes[a], 'Panel receipt mismatch')
        group = []
        for seed in seeds:
            a,b = (read(folders[panel,name]/f'{seed}.json') for name in ACTORS)
            check(a['seed']==b['seed']==seed and a['initial_conditions']==b['initial_conditions'] and a['layout']==b['layout'],
                  f'Initial conditions differ for seed {seed}')
            case = a['initial_conditions']['base_case']
            group.append(dict(panel=panel,seed=seed,layout=a['layout'],distance=case['distance'],heading=case['heading_degrees'],
                              ball_xy=case['ball_xy'],starting=evidence(a),challenger=evidence(b)))
        for actor in ACTORS:
            s = totals(group,actor);receipt = read(folders[panel,actor]/'summary.json')['all']
            for key,official in [('starts','n'),('goals','goals'),('first','first'),('first030','first030'),('contacts','contact'),('post_falls','post_falls')]:
                check(s[key]==receipt[official], f'{panel} {actor} summary mismatch on {key}')
        rows.extend(group)
    check(len({x['seed'] for x in rows})==80, 'Fresh panels overlap')
    return hashes, rows


def display(data):
    if not data['n']:
        return '— (0)'
    return f'{data["median"]:+.2f} ({data["n"]})'


def write(root, hashes, rows):
    pooled = summarize(rows)
    panels = {p:summarize([x for x in rows if x['panel']==p]) for p in PANELS}
    by_layout = []
    for distance,heading in sorted({(x['distance'],x['heading']) for x in rows}):
        part = [x for x in rows if (x['distance'],x['heading'])==(distance,heading)]
        by_layout.append(dict(distance=distance,heading=heading,**summarize(part)))
    for actor in ACTORS:
        for key in CATEGORIES:
            check(pooled[actor]['categories'][key] == sum(g[actor]['categories'][key] for g in by_layout)
                  == sum(g[actor]['categories'][key] for g in panels.values()), 'Subgroup sums do not match')
    a,b = pooled['starting'],pooled['challenger']
    rules = ('A first-strike goal is verified with one pre-crossing foot-contact bout, separated from another by 0.10 s. '
             'Each remaining opening takes the first applicable category in this order. No contact means no recorded foot touch. '
             'Contact then fall requires a touch and a terminal fall at any later time. Weak means measured first-release speed below 1.00 m/s. '
             'Wide requires speed at least 1.00 m/s and a measured straight-line projection at x=7 m outside or on the ±1.30 m posts. '
             'Other includes unavailable projections, later-bout goals and subsequent failures when no earlier rule applies. '
             'Release velocity averages up to 40 ms after the opening bout. Aim angle requires speed of at least 0.20 m/s and projection requires forward velocity above 0.20 m/s. The categories describe recorded events.')
    payload=dict(hashes=hashes,criteria=rules,weak_speed_m_s=WEAK_SPEED,goal_half_width_m=HALF_GOAL,precedence=list(CATEGORIES),
                 panels=panels,pooled=pooled,by_distance_heading=by_layout,paired_episodes=rows)
    md=['# First-strike diagnosis on the two fresh draws','',
        f'The frozen challenger scored {b["first"]}/80 first-strike goals versus {a["first"]}/80 for b973. '
        f'It gained {pooled["first_gained"]} previous misses and lost {pooled["first_lost"]} previous first strikes. '
        f'Full goals were {b["goals"]}/80 and {a["goals"]}/80, respectively.','',rules,'',
        '| Draw | Starts | First strike | No contact | Contact then fall | Weak | Wide | Other |','|---|---:|---:|---:|---:|---:|---:|---:|']
    def tally(label, group):
        cols=[f'{group["starting"]["categories"][k]} / {group["challenger"]["categories"][k]}' for k in CATEGORIES]
        return '| '+ ' | '.join([label,str(group['starting']['starts']),*cols])+' |'
    md.extend([*(tally(p,panels[p]) for p in PANELS),tally('Pooled',pooled),'',
               'Each count pair lists b973 first and the challenger second. The start count is shared.','',
               '| Distance and heading | Starts | First strike | No contact | Contact then fall | Weak | Wide | Other |',
               '|---|---:|---:|---:|---:|---:|---:|---:|'])
    md.extend(tally(f'{g["distance"]:g} m, {g["heading"]:+g}°',g) for g in by_layout)
    md.extend(['','## Changes on paired foot contacts','',
               'Values are medians of challenger minus b973 on identical starts with contact and measurements from both Actors. '
               'Parentheses give the number of measured pairs. Negative angle, tilt and absolute projected miss changes indicate improvement. '
               'Tilt is the peak over the last 0.30 s before first touch or the next 1.00 s after it, where available.','',
               '| First-strike outcome | Paired contacts | Release speed (m/s) | Aim error (°) | Absolute projected offset (m) | Pre-touch tilt (°) | Post-touch tilt (°) |',
               '|---|---:|---:|---:|---:|---:|---:|'])
    for name,label in [('all','All'),('gained','Gained'),('lost','Lost')]:
        m=pooled[name];v=m['paired_changes'];md.append('| '+' | '.join([label,str(m['matched_contacts']),*[display(v[k]) for k in ('speed','error_deg','projected_y','pre_tilt','post_tilt')]])+' |')
    for name,label in [('wide_to_inside','First-release projection moved inside the posts'),('fall_to_upright','A terminal fall after contact became an upright finish')]:
        t=pooled['all'][name];md.extend(['',f'{label} on {t["n"]} paired contacts. This coincided with {t["first_gains"]} first-strike gains and {t["first_losses"]} first-strike losses.'])
    md.extend(['',f'After an unsuccessful opening, {a["recovered_after_failed_opening"]} b973 and {b["recovered_after_failed_opening"]} challenger episodes still scored. '
               'The JSON contains each paired seed, measured release and tilt evidence, and both checkpoint hashes.'])
    for path,text in [(root/'first-strike-diagnosis.json',json.dumps(payload,indent=2,allow_nan=False)+'\n'),
                      (root/'first-strike-diagnosis.md','\n'.join(md)+'\n')]:
        tmp=path.with_suffix('.tmp');tmp.write_text(text);tmp.replace(path)


if __name__=='__main__':
    write(ROOT,*collect(ROOT))
