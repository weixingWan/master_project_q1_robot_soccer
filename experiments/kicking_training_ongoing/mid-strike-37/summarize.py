from pathlib import Path
from collections import Counter
import json
D=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def main():
    d=read(D/'results.json')
    lines=['# Frozen mid-range strike policy','',
      '| Native training-disjoint group | Starts | Goals, protected 36 → specialist | Upright first kicks | Contacts | Falls | Goal rescues / losses |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for key,label in [('08_minus','0.8 m, −60°'),('15_straight','1.5 m, straight'),('targets','Two target geometries'),('guards','Additional layouts'),('all','Entire draw')]:
        z=d[key];a,b=z['parent'],z['specialist'];v=z['paired']['goal']
        lines.append(f"| {label} | {a['n']} | {a['goals']} → {b['goals']} | {a['upright_first']} → {b['upright_first']} | {a['contact']} → {b['contact']} | {a['falls']} → {b['falls']} | {v['gained']} / {v['lost']} |")
    freq={}
    for key,layouts in [('0.8 m/−60°',(6,7)),('1.5 m/0°',(14,15))]:
        c=Counter()
        for f in (D/'fresh/mid').glob('*.json'):
            r=read(f)
            if r['layout'] in layouts:c[(r['chosen'],r['feedback_gain'])]+=1
        freq[key]={f'{n} at gain {g}':i for (n,g),i in c.items()}
    (D/'motion-counts.json').write_text(json.dumps(freq,indent=2)+'\n')
    rec=read(D/'freeze.json')
    lines+=['','The original 36-goal policy selects its usual motion everywhere outside the two trained neighborhoods. The specialist fits each proposed whole motion’s rolling cross-goal line from perturbed training trajectories and changes the incumbent choice when its estimated margin clears the fitted threshold. The front end receives the ordinary local goal vector and yaw. The native policy still receives current proprioceptive feedback throughout the approach and kick. Where it returned the protected decision, complete episode outputs were checked for exact equality.', '',
       'The comparison used 320 matched new short physical strikes from 32 starting perturbations. An additional pass reconstructed the protected 36-goal policy’s original choices on the same starts. Each region contributed 16 fresh training starts. The independent certification drew another 24 per geometry, plus 16 guards, all under unmodified course physics.', '',
       '[Frozen course entry](student_policy.py) · [Weights](candidate.pt) · [Freeze and training receipt](freeze.json) · [Full paired results](results.json) · [Selected motion counts](motion-counts.json) · [Individual native episodes](fresh)']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:9]))
if __name__=='__main__':main()
