"""Summarize completed training-only matched comparisons."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
out={}
for panel in ('search','fresh','handback'):
    root=D/'runs'/panel
    states={dr.name:{int(p.stem):read(p) for p in dr.glob('[0-9]*.json')} for dr in root.iterdir() if (dr/'summary.json').is_file()}
    out[panel]={}
    base=states['incumbent']
    for tag,rows in states.items():
        assert set(rows)==set(base) and all(r['initial_conditions']==base[i]['initial_conditions'] for i,r in rows.items())
        rec=read(root/tag/'summary.json')
        rec['paired_first_rescues']=sum(r['first_strike'] and not base[i]['first_strike'] for i,r in rows.items())
        rec['paired_first_losses']=sum(not r['first_strike'] and base[i]['first_strike'] for i,r in rows.items())
        close=[r for r in rows.values() if r['layout'] in (10,11)]
        rec['close_right']=dict(n=len(close),first=sum(r['first_strike'] for r in close),
            goals=sum(r['verified_success'] for r in close),contact=sum(r['first_touch_s'] is not None for r in close),falls=sum(r['fall'] for r in close))
        rec['right_by_distance']={}
        for label,layouts in [('0.4',(4,5)),('0.8',(10,11)),('1.5',(16,17)),('3.0',(22,23))]:
            group=[r for r in rows.values() if r['layout'] in layouts]
            if group:rec['right_by_distance'][label]=dict(n=len(group),first=sum(r['first_strike'] for r in group),goals=sum(r['verified_success'] for r in group),contact=sum(r['first_touch_s'] is not None for r in group),falls=sum(r['fall'] for r in group))
        out[panel][tag]=rec
(D/'results.json').write_text(json.dumps(out,indent=2)+'\n')
