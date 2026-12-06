"""Compute paired membership of gains, losses, and causes for the portable gaze candidate."""
from pathlib import Path
import json
from statistics import mean

here=Path(__file__).resolve().parent
root=here.parent/'review'/'qualify'
a=root/'frozen'
b=root/'onpolicy-waist'
identity=json.loads((b/'identity.json').read_text())
assert identity['starts']==json.loads((a/'identity.json').read_text())['starts']
rows=[]
for layout,st in identity['starts']:
    p=Path(f"{st['seed']}.json")
    if not (b/p).exists(): continue
    old,new=[json.loads((d/p).read_text()) for d in [a,b]]
    assert old['initial_conditions']==new['initial_conditions']
    rows.append((layout,old,new))
for label,ls in [('all',range(24)),('0.8m',range(6,12)),('0.8m +60',[10,11])]:
    q=[(x,y) for l,x,y in rows if l in ls]
    if q:
        print(label,len(q),'goals',sum(x['success'] for x,y in q),sum(y['success'] for x,y in q),'gain/loss',sum(not x['success'] and y['success'] for x,y in q),sum(x['success'] and not y['success'] for x,y in q),'falls',sum(x['fall'] for x,y in q),sum(y['fall'] for x,y in q))
