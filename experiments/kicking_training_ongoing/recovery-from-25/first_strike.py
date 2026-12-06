"""Count what the student accomplished before returning to the ball on the fresh test panels."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def make():
    out={}
    for panel in ('mixed','close'):
        d=D/'review'/panel/'challenger'
        rr=[read(p) for p in d.glob('[0-9]*.json')];assert len(rr)==read(d/'summary.json')['all']['n']
        good=[r for r in rr if r['verified_success']];miss=[r for r in rr if not r['verified_success']]
        bins={}
        for cause in sorted({r['terminal_cause'] for r in rr}):
            ends=[r for r in rr if r['terminal_cause']==cause]
            values=[r['first_release_speed_m_s'] for r in ends if r['first_release_speed_m_s'] is not None]
            bins[cause]=dict(episodes=len(ends),observed_release=len(values),median_horizontal_first_release_m_s=median(values) if values else None)
        out[panel]=dict(episodes=len(rr),goals=len(good),goals_without_second_bout=sum(not r['retry_before_crossing'] for r in good),misses=len(miss),failure_causes=dict(Counter(r['terminal_cause'] for r in miss)),release_by_outcome=bins)
    return out
if __name__=='__main__':
    result=make();(D/'first-strike.json').write_text(json.dumps(result,indent=2)+'\n')
