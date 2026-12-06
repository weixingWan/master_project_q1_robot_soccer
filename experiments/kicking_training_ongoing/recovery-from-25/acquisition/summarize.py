import sys
import statistics
import json
from pathlib import Path
workspace=Path(__file__).resolve().parent
for panel,tag in [arg.split('/') for arg in sys.argv[1:]]:
    def read(name):
        return {file.stem:json.loads(file.read_text()) for file in (workspace/'review'/panel/name).glob('[0-9]*.json')}
    baseline=read('frozen');actual=read(tag)
    groups={'all':range(24),'close +60':[10,11],'far +60':[22,23],'medium +60':[16,17],'other':set(range(24))-{10,11,22,23,16,17}}
    output={}
    for key,layouts in groups.items():
        pairs=[(baseline[k],r) for k,r in actual.items() if k in baseline and r['layout'] in layouts]
        if not pairs:continue
        assert all(a['initial_conditions']==b['initial_conditions'] for a,b in pairs)
        def stats(rows):
            return dict(goals=sum(r['verified_success'] for r in rows),contact=sum(r['first_touch_s'] is not None for r in rows),falls=sum(r['fall'] for r in rows),effective=sum(r['effective_kick'] for r in rows),mean_score=statistics.mean(10*r['success']+5*r['progress'] for r in rows))
        a,b=zip(*pairs)
        output[key]=dict(n=len(a),frozen=stats(a),candidate=stats(b),rescues=sum(not x['verified_success'] and y['verified_success'] for x,y in pairs),losses=sum(x['verified_success'] and not y['verified_success'] for x,y in pairs))
    (workspace/f'{panel}-{tag}-matched.json').write_text(json.dumps(output,indent=2)+'\n')
    print(panel,tag,output['all'])
