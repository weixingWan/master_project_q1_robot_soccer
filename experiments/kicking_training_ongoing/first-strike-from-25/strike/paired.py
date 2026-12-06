"""Summarize paired completed starts without mixing contradictory denominators."""
import json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def rows(folder):return {r['seed']:r for f in folder.glob('[0-9]*.json') for r in [read(f)]}
def compare(base,alt):
    ids=sorted(alt.keys()&base.keys());assert all(base[i]['initial_conditions']==alt[i]['initial_conditions'] for i in ids)
    def stats(q,ix):
        z=[q[i] for i in ix];errors=[r['abs_error'] for r in z if r['abs_error'] is not None];speeds=[r['release_speed'] for r in z if r['release_speed'] is not None]
        return dict(n=len(z),goals=sum(r['verified_success'] for r in z),first=sum(r['first_bout_goal'] for r in z),falls=sum(r['fall'] for r in z),contacts=sum(r['first_touch_s'] is not None for r in z),release_error_median_deg=round(statistics.median(errors),2) if errors else None,release_speed_median=round(statistics.median(speeds),2) if speeds else None)
    out={}
    for k,ix in [('all',ids),('0.8m',[i for i in ids if 6<=base[i]['layout']<12]),('0.8m+60',[i for i in ids if base[i]['layout'] in (10,11)]),('3m',[i for i in ids if base[i]['layout']>=18])]:
        out[k]=dict(parent=stats(base,ix),candidate=stats(alt,ix),gained=[i for i in ix if alt[i]['verified_success'] and not base[i]['verified_success']],lost=[i for i in ix if base[i]['verified_success'] and not alt[i]['verified_success']])
    return out
if __name__=='__main__':
    b=rows(H/'runs/mini/parent')|rows(H/'runs/other/parent')
    r={}
    for panel,base in [('train',b),('confirmation',rows(H/'runs/confirmation/parent'))]:
        root=H/'runs'/panel
        if root.exists() and base:
            r[panel]={d.name:compare(base,rows(d)) for d in root.iterdir() if d.name!='parent'}
    (H/'paired-results.json').write_text(json.dumps(r,indent=2)+'\n')
    for k,z in r.items():print(k,{n:[a['all'][k0]['goals'] for k0 in ('parent','candidate')] for n,a in z.items()})
