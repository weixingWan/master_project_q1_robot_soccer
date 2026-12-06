"""Select and freeze the close-right candidate with the two preregistered validation panels."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

D = Path(__file__).resolve().parent
actors = {
    'whole-demo': 'whole/whole-demo.pt',
    'whole-center': 'whole/whole-center.pt',
    'position': 'router/selected-position.pt',
    'broad': 'router/selected-broad.pt',
    'bearing': 'router/selected-bearing.pt',
}

def read(path):
    return json.loads(path.read_text())

def record(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def rating(tag, panels):
    out = []
    seen = set()
    for panel in panels:
        base = D/'runs'/panel/tag
        identity = read(base/'identity.json')
        assert identity['sha256'] == sha(D/actors[tag])
        seeds = identity['seeds']
        assert not seen.intersection(seeds)
        seen.update(seeds)
        out.append(read(base/'summary.json'))
    def count(group, key):
        return sum(x[group][key] for x in out)
    first, n = count('target', 'upright_first'), count('target', 'n')
    goals, rest = count('other', 'goals'), count('other', 'n')
    score = sum(x['all']['score']*x['all']['n'] for x in out)/count('all','n')
    falls = count('all','falls')
    return dict(tag=tag, source=actors[tag], sha256=sha(D/actors[tag]), upright_first=first,
                target_starts=n, other_goals=goals, other_starts=rest, total_goals=count('all','goals'),
                score=score, falls=falls, rank=[first/n+goals/rest,score,-falls])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['shortlist','freeze'])
    opt = parser.parse_args()
    shortlisted = D/'runs/finalists.json'
    if opt.phase == 'shortlist':
        rows = sorted((rating(t,['qualify']) for t in actors),key=lambda x:x['rank'],reverse=True)
        result = dict(panels=['qualify'], ordered=rows, finalists=[x['tag'] for x in rows[:3]])
        if shortlisted.exists():
            assert read(shortlisted)==result
        else:
            record(shortlisted,result)
        print(result['finalists'])
        return
    pool = read(shortlisted)['finalists']
    rows = sorted((rating(t,['qualify','confirm']) for t in pool),key=lambda x:x['rank'], reverse=True)
    winner = rows[0]
    dest = D/'candidate'
    dest.mkdir(exist_ok=True)
    if (dest/'selection.json').exists():
        assert read(dest/'selection.json')['sha256']==winner['sha256']==sha(dest/'actor.pt')
        return
    for source, name in [(D/winner['source'],'actor.pt'),(D/'student_policy.py','student_policy.py')]:
        shutil.copyfile(source,dest/name)
        (dest/name).chmod(0o444)
    assert sha(dest/'actor.pt')==winner['sha256']
    record(dest/'selection.json',dict(winner=winner['tag'], sha256=winner['sha256'],
           module_sha256=sha(dest/'student_policy.py'), parent=sha(D/'protected/actor.pt'),
           frozen_utc=datetime.now(timezone.utc).isoformat(), panels=['qualify','confirm'], candidates=rows))
    (dest/'selection.json').chmod(0o444)
    print(winner)
if __name__=='__main__':
    main()
