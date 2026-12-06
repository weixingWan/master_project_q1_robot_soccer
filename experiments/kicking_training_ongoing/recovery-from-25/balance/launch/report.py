from pathlib import Path
import json
D=Path(__file__).resolve().parent
files=lambda p:sorted(p.glob('[0-9]*.json'))
j=lambda p:json.loads(p.read_text())
sel=j(D/'selection.json');n=sel['best'];proof=j(D/'native-proof.json')['mature_by_actor'][n]
paired={}
for k in ('select','new'):
    base=D/k/'frozen';new=D/k/n
    rows=[]
    for f in files(new):
        a,b=j(base/f.name),j(f)
        rows.append(dict(seed=a['seed'],layout=a['layout'],parent=a['terminal_cause'],candidate=b['terminal_cause'],rescued=bool(b['success'] and not a['success']),lost=bool(a['success'] and not b['success'])))
    paired[k]=dict(parent=j(base/'summary.json'),candidate=j(new/'summary.json'),rows=rows,rescues=sum(r['rescued'] for r in rows),losses=sum(r['lost'] for r in rows))
(D/'paired.json').write_text(json.dumps(paired,indent=2)+'\n')
a=paired['new'];b=a['parent'];c=a['candidate']
lines=['# Two-column launch support experiment','',f'The selected {n} Actor scored {c["goals"]}/24 on a new matched sample spanning all layouts. The protected Actor scored {b["goals"]}/24. The pulse rescued {a["rescues"]} goals and lost {a["losses"]}. The fall count changed from {b["falls"]} to {c["falls"]}. The six 0.8 m starts produced {b["near_goals"]} parent goals and {c["near_goals"]} candidate goals. All starts are disjoint from root validation, test and instructor assessment.','',
'Only the existing clock columns 104 and 32 of decoder.6.weight changed. Their hidden activations are g and ELU(−4g). The added action is a fixed joint vector multiplied by ELU(−4g)−ELU(−4)g. At g=0 and g=1 the added term is zero in exact arithmetic. The same trained 79-observation, 50-frame policy and original controller execute each arm.','',
f'In direct comparisons on the same {proof["frames"]:,} mature observation histories (at least 0.8 s since reset), {proof["bitwise_identical"]:,} full raw-action vectors and {proof["joint_command_identical"]:,} bounded position commands matched bit for bit in single-example course inference. {proof["within_001_degree"]:,} of these mature bounded commands differed by at most 0.001°. The largest bounded joint-target change on a mature frame was {proof["max_joint_degrees"]:.5f} degrees. Near-upright mature histories can reactivate the approximate clock. A two-column edit cannot ensure equality on every mature history.','',
'The training-only selection, episode-by-episode paired outcomes, complete equality audit, and standard checkpoints are in selection.json, paired.json, native-proof.json, and the corresponding .pt files.']
(D/'results.md').write_text('\n'.join(lines)+'\n')
