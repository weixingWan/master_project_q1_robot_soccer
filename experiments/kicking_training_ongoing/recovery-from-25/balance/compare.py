"""Matched terminal changes for the native, course-length training screens."""
import json
from pathlib import Path
from screen import HERE
def compare(panel,tag):
    path=HERE/'review'/panel/tag; base=path.parent/'frozen'
    rows=[]
    for f in sorted(path.glob('1*.json')):
        if not (base/f.name).exists():continue
        a=json.loads((base/f.name).read_text());b=json.loads(f.read_text())
        rows.append(dict(seed=a['seed'],layout=a['layout'],distance=a['initial_conditions']['base_case']['distance'],
                         parent=a['terminal_cause'],candidate=b['terminal_cause'],gain=int(b['success'])-int(a['success']),
                         parent_touch=a['first_touch_s'],candidate_touch=b['first_touch_s']))
    return rows
if __name__=='__main__':
    import sys,collections
    rows=compare(sys.argv[1],sys.argv[2]);print(collections.Counter(x['gain'] for x in rows))
    for x in rows:
        if x['gain'] or (x['parent']=='fall')!=(x['candidate']=='fall'):print(x)
