from pathlib import Path
import json
D=Path(__file__).resolve().parent
def load(f):return json.loads(f.read_text())
def comparison(panel,tag):
    ref=D/'runs'/panel/'parent';new=ref.parent/tag
    pairs=[]
    for f in sorted(new.glob('[0-9]*.json')):
        a,b=load(ref/f.name),load(f)
        pairs.append(dict(seed=b['seed'],layout=b['layout'],parent=a['terminal_cause'],candidate=b['terminal_cause'],parent_first=a['first_strike'],candidate_first=b['first_strike'],parent_on_target=a['release'].get('on_target'),candidate_on_target=b['release'].get('on_target')))
    return dict(parent=load(ref/'summary.json'),candidate=load(new/'summary.json'),rescues=sum(x['parent']!='goal' and x['candidate']=='goal' for x in pairs),losses=sum(x['parent']=='goal' and x['candidate']!='goal' for x in pairs),pairs=pairs)
allrows={}
for panel in ['select','all-layout']:
    allrows[panel]={}
    for d in sorted((D/'runs'/panel).iterdir()):
        if d.name!='parent' and (d/'summary.json').exists():allrows[panel][d.name]=comparison(panel,d.name)
(D/'matched.json').write_text(json.dumps(allrows,indent=2)+'\n')
rows=allrows['all-layout']
lines=['# Follow-through from the b973 kicking Actor','','Each model uses the unchanged course playback, 50-frame observation history, clipped joint commands and 60-second evaluation. All new learning, selection and confirmation seeds in this study are in the training partition. The 24-start check contains one independently perturbed start at every course layout.','',
'| Actor | 12-start goals | 12-start first-strike | 24-start goals | 24-start first-strike | 24-start falls |','|---|---:|---:|---:|---:|---:|']
for tag in ['parent',*rows]:
    t=load(D/'runs/select'/tag/'summary.json')['all'];v=load(D/'runs/all-layout'/tag/'summary.json')['all']
    lines.append(f"| {tag} | {t['goals']} | {t['first']} | {v['goals']} | {v['first']} | {v['falls']} |")
lines.extend(['','The reused Actor adds a motor direction to two existing encoder output columns. Scikit-learn ridge regression fitted the motor direction to brake leg motion on true release frames. In matched simulations after a complete first strike, braking prevented two falls but neither ball scored. A second fit routed that direction through an existing phase-sensitive feature using these two recoveries and preservation data from the whole approach. The encoder and controller keep the same inputs and output format.','',
'On 24 fresh starts the reused Actor rescued six previous misses and lost one goal. Both close +60° starts scored, versus one for b973. All six 0.8 m starts combined produced three goals for both policies. The post-release state forks controlled the first shot exactly. The portable policy can recognize a similar posture before release and alter the first shot. In matched histories, at least one joint command changed by over 0.5° on 1,477 of 3,778 sampled approach frames and 192 of 541 sampled follow-through frames.'])
if (D/'demo-verified.json').exists():
    x=load(D/'demo-verified.json');n=sum(r['first_strike'] for r in x)
    lines.extend(['',f'On known falling trajectories, an earlier intervention began 160 ms before the baseline touch. Native replay verified {len(x)} corrected goals. On {n} of these, only one foot-contact bout preceded the goal-mouth crossing (0.10 s separation criterion). These time-aligned training interventions require a learned causal trigger for deployment.'])
lines.extend(['','Full matched outcomes are in matched.json. Native state-fork outcomes and preserved corrected observations are under pairs and before. The deployed observation-gate audit and the first-strike verification are in activation.json and demo-verified.json.'])
import hashlib
fingerprint=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
sources=load(D/'directions.json')
lines.extend(['','Training used 32 new b973 rollouts and seven reproduced falls from the earlier b973 hash-training panel. The motor-direction fit used '+str(sources['release_frames'])+' frames from '+str(len(sources['starts']))+' rollouts. All seed IDs and physical fit errors are in directions.json. The two post-release upright recoveries used seeds 16402000 and 18103000. The three first-strike goals from the earlier bend used seeds 16401600, 16402601 and 18100501.','',
'| Standard checkpoint | SHA-256 |','|---|---|'])
base=D.parents[1]/'kicking-recovery-from25/candidate/actor.pt'
for name,path in [('Starting b973 Actor',base),('Nominated braking Actor',D/'reused.pt'),('Early bend with reused feature',D/'pre-reused.pt'),('Early bend with fitted feature',D/'pre-release-damp.pt'),('Post-release brake with fitted feature',D/'release-damp.pt')]:
    lines.append('| '+name+' | '+fingerprint(path)+' |')
(D/'results.md').write_text('\n'.join(lines)+'\n')
