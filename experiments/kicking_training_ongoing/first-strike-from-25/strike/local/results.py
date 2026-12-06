from pathlib import Path
from collections import Counter,defaultdict
import json,statistics
D=Path(__file__).resolve().parent;ROOT=D.parent/'runs'
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def details(panel,name):
    parent=ROOT/panel/'parent';c=ROOT/panel/name
    if not c.exists():return {}
    matches=[(read(parent/f.name),read(f)) for f in sorted(c.glob('[0-9]*.json'))]
    assert all(x['seed']==y['seed'] and x['initial_conditions']==y['initial_conditions'] for x,y in matches)
    out={}
    for key,subset in [('all',matches),('target',[(a,b) for a,b in matches if a['layout'] in (6,7)]),('controls',[(a,b) for a,b in matches if a['layout'] not in (6,7)]),('near_positive',[(a,b) for a,b in matches if a['layout'] in (10,11)]),('1.5m',[(a,b) for a,b in matches if 12<=a['layout']<18]),('3m',[(a,b) for a,b in matches if a['layout']>=18])]:
        if not subset:continue
        def stats(r):
            angles=[z['signed_error'] for z in r if z['signed_error'] is not None]
            return dict(n=len(r),goals=sum(z['verified_success'] for z in r),first=sum(z['first_bout_goal'] for z in r),falls=sum(z['fall'] for z in r),outs=sum(z['terminal_cause']=='out' for z in r),signed_release_median_deg=round(statistics.median(angles),2) if angles else None,absolute_release_median_deg=round(statistics.median(map(abs,angles)),2) if angles else None)
        out[key]=dict(parent=stats([a for a,b in subset]),candidate=stats([b for a,b in subset]),rescued=[a['seed'] for a,b in subset if not a['verified_success'] and b['verified_success']],lost=[a['seed'] for a,b in subset if a['verified_success'] and not b['verified_success']])
    return out
if __name__=='__main__':
    rs=defaultdict(list)
    for f in sorted((D/'paired').glob('*/*.json')):
        r=read(f);rs[r['mode']].append(r)
    matched={m:dict(n=len(r),goals=sum(q['verified_success'] for q in r),first=sum(q['first_bout_goal'] for q in r),median_signed=round(statistics.median(q['signed_error'] for q in r if q['signed_error'] is not None),2)) for m,r in rs.items()}
    tagged={pn:{n:info for n in ('targeted','targeted-tight','targeted-control') if (info:=details(pn,n))} for pn in ('local-train','local-confirm')}
    save(D/'paired-results.json',dict(matched=matched,panels=tagged))
    print(matched)
    for panel,a in tagged.items():
        for n,o in a.items():print(panel,n,[(g,o[g]['parent']['goals'],o[g]['candidate']['goals'],o[g]['candidate']['n']) for g in ('all','target','controls') if g in o])
