"""Fit a small kick-action correction with causal last hidden states of the frozen mixed Actor."""
import json
from collections import defaultdict
from pathlib import Path
import random
import numpy as np
import torch,yaml
from sklearn.linear_model import Ridge
from mechanisms import HERE,ROOT,EXPERT,VisionPolicy,TEACHER_SHA256
from expert.dataset import observation_history
from expert.collect import split_for
from q1_soccer.stage_objective import stage_success
D=HERE/"native_rl"; KEY="strike-local"
torch.set_num_threads(1)
rng=np.random.default_rng(230655)
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
pol=VisionPolicy(cfg).eval().requires_grad_(False)
base=torch.load(HERE/"steering/routed-mixed.pt",weights_only=True,map_location="cpu")
pol.load_state_dict(base["actor"],strict=True)
rows=json.loads((ROOT/"logs/kicking-assessment-collection/goals.json").read_text())["online"]
rows+=json.loads((HERE.parent/"kicking-training-audit-20261205-2216/coverage/goals.json").read_text())["online"]
groups=defaultdict(list)
for r in rows:
    m=json.loads((ROOT/r["metadata"]).read_text())
    assert m["split"]=="train" and split_for(m["seed"],TEACHER_SHA256)=="train" and stage_success(m,"kick_upright")
    groups[m["base_case_index"]%24].append((ROOT/r["trajectory"],m))
# Preserve all in-band successes; draw up to twenty-four off-band anchors per layout.
entries=[]
for layout,rows in sorted(groups.items()):
    random.Random(5750+layout).shuffle(rows)
    for i,(f,m) in enumerate(rows if 6<=layout<12 else rows[:24]):
        entries.append((f,m,layout,i%6==0))
features=[];targets=[];times=[];phases=[];inband=[];held=[];cell=[]
manifest=[]
for f,m,layout,hold in entries:
    with np.load(f) as d:
        obs,ini,raw=d["observations"],d["initial_history"],d["raw_actions"]
    touch=m["first_touch_s"]/m["control_dt"]
    # Cover the full scoring sequence and sample every frame surrounding the strike.
    tick=np.unique(np.r_[np.linspace(0,len(obs)-1,min(60,len(obs)),dtype=int),
                         np.arange(max(0,int(touch)-18),min(len(obs),int(touch)+13)),
                         np.arange(0,min(35,len(obs)),3)])
    h=torch.tensor(np.stack([observation_history(obs,int(i),ini) for i in tick])).float()
    u=pol.decoder[:-1](torch.cat((h[:,0],pol.encoder(h.flatten(1))),-1))
    delta=raw[tick,:12]-pol.decoder[-1](u).numpy()[:,:12]
    phase=(tick-touch>=-17)&(tick-touch<=10)&(tick>=30)
    features.append(u.numpy());targets.append(delta);times.append(tick)
    phases.append(phase);inband.append(np.full(len(tick),6<=layout<12))
    held.append(np.full(len(tick),hold));cell.append(np.full(len(tick),layout))
    manifest.append(dict(trajectory=str(f.relative_to(ROOT)),seed=m["seed"],layout=layout,offline_holdout=hold))
X,Y,T,phase,band,test,layout=map(np.concatenate,(features,targets,times,phases,inband,held,cell))
strike=phase&band
# Zero target outside the active kick, including the launch period on every layout.
goal=np.zeros_like(Y);goal[strike]=Y[strike]
w=np.zeros(len(X),float)
# Total influence per layout is capped to protect underrepresented headings.
for rule,mass in [(strike,1.),(~band&phase,.75),(~band&~phase,.45),(band&~phase,.40)]:
    ids=np.unique(layout[rule&~test])
    for k in ids:
        use=rule&(layout==k)&~test
        w[use]=len(X)*mass/(len(ids)*sum(use))
reg=Ridge(alpha=40.,fit_intercept=True)
reg.fit(X[~test],goal[~test],sample_weight=w[~test])
delta=reg.predict(X)
rms=lambda a:float(np.sqrt(np.mean(np.square(a))))
# Bound magnitude on fit episodes; independent holdout metrics are reported separately.
scale=min(1.,.065/max(rms(delta[(~test)&strike]),1e-10),
          .014/max(rms(delta[(~test)&(~band)]),1e-10),
          .009/max(rms(delta[(~test)&(T<30)]),1e-10))
with torch.no_grad():
    pol.decoder[-1].weight[:12]+=torch.from_numpy(reg.coef_*scale).float()
    pol.decoder[-1].bias[:12]+=torch.from_numpy(reg.intercept_*scale).float()
report=dict(trajectory_counts={k:len(v) for k,v in groups.items()},train_episodes=sum(not h for _,_,_,h in entries),
            offline_holdout_episodes=sum(h for _,_,_,h in entries),weights_scale=scale,frames=len(X),target="earliest physical contact -17 through +10 steps, excluding the launch phase",
            native_check="Six 0.8 m layouts with two fresh perturbations each, unchanged instructor _kicking_episode, paired with frozen mixed on identical starts.")
for key,mask in dict(strike=strike,off_band=~band,launch=T<30).items():
    mask=mask&test
    report[key]=dict(frames=int(sum(mask)),correction_rms=rms(scale*delta[mask]),incumbent_error=rms(goal[mask]),candidate_error=rms(goal[mask]-scale*delta[mask]))
(D/"strike-data.json").write_text(json.dumps(manifest,indent=2))
(D/"strike-fit.json").write_text(json.dumps(report,indent=2))
torch.save(dict(format=base["format"],actor=pol.state_dict(),teacher_sha256=TEACHER_SHA256),D/(KEY+".pt"))
print(report,flush=True)
