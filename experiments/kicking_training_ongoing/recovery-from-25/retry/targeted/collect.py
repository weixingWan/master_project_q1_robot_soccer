"""Harvest course-verified second-strike goals from targeted private training starts."""
from pathlib import Path
import sys
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases,has_foot_contact
from expert.collect import EpisodeBuilder,split_for
from expert.dataset import validate_arrays
from q1_soccer.play import StudentPlayback
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]))
from review import PANELS,TEACHER,read,digest,dump,starts
ck=H.parents[1]/"combined/launch-search.pt";sha=digest(ck)
assert sha==read(ck.with_suffix(".json"))['sha256']
# Interleave all three groups in a reproducible, train-hash-only draw. Far
# layout order balances both ball positions and all headings (6/5/5).
far=[18,20,22,19,21,23]*2+[18,20,22,19]
layouts=[v for i in range(16) for v in (10+i%2,6+i%4,far[i])]
PANELS['targeted-harvest']=(16291100,layouts,'train')
plan=starts('targeted-harvest');assert len(plan)==48 and all(split_for(s['seed'],TEACHER)=='train' for _,s in plan)
assert len({s['seed'] for _,s in plan})==48
groups=['0.8m_+60','other_0.8m','3m']
protocol=dict(actor_sha256=sha,split_hash=TEACHER,episode_cap=48,groups=groups,criteria=dict(no_contact_s=.5,separation_m=.1,velocity_change_m_s=.2,before_goal=True),starts=plan)
if (H/'protocol.json').exists():assert read(H/'protocol.json')['actor_sha256']==sha
dump(H/'protocol.json',protocol)
torch.set_num_threads(1);p=StudentPlayback(ck,reset_mode='default').player
cases=fixed_cases()
foot={p.model.body(n).id for n in p.cfg['asset']['foot_names']};feet={g for g,b in enumerate(p.model.geom_bodyid) if b in foot and p.model.geom_contype[g]};ball=p.model.geom('soccer_ball').id

def observed(layout,st,record=False):
    hits=[];sep=[];vel=[];cross=None;builder=None
    dt=p.model.opt.timestep
    def physics():
        nonlocal cross
        xy=p.data.qpos[p.ball_addr:p.ball_addr+2];tick=p.physics_steps
        if cross is None and xy[0]>7 and abs(xy[1])<1.3:cross=tick
        sep.append(float(np.linalg.norm(xy-p.data.qpos[p.root_addr:p.root_addr+2])));vel.append(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2].copy())
        if has_foot_contact(p,feet,ball):hits.append(tick)
        if builder is not None:builder.on_physics()
    original=p.step
    def step(*a,**kw):
        nonlocal builder
        if record and builder is None:
            assert p.physics_steps==0
            builder=EpisodeBuilder(p)
        return original(*a,**kw,on_control=builder.on_control if record else None,on_physics=physics)
    p.step=step
    try:r=_kicking_episode(p,cases[layout],st,duration_s=60.)
    finally:p.step=original
    assert (r["first_touch_s"] is None and not hits) or np.isclose(r["first_touch_s"],hits[0]*dt)
    bouts=np.split(np.asarray(hits,int),np.flatnonzero(np.diff(hits)*dt>=.30)+1) if hits else []
    a=np.array(sep);v=np.array(vel)
    gaps=[]
    for b,n in zip(bouts,bouts[1:]):
        k=int(n[0]);j=int(b[-1]);gap=(k-j)*dt
        if gap<.50 or (cross is not None and k>=cross):continue
        d=a[j-1:k];dist=float(d.max()-max(d[0],d[-1]));base=v[max(0,k-1-round(.01/dt))]
        impulse=float(np.linalg.norm(v[k-1:k+round(.18/dt)]-base,axis=1).max())
        gaps.append(dict(time_s=k*dt,released_s=gap,separation_m=dist,velocity_change_m_s=impulse,qualifies=dist>=.1 and impulse>=.2))
    meta=arrays=None
    if record: arrays,meta=builder.finish(r['terminal_cause'])
    return dict(**r,foot_contact_bouts=len(bouts),goal_line_crossing_s=None if cross is None else cross*dt,secondary_contacts=gaps,strict_reapproach=any(g['qualifies'] for g in gaps)),meta,arrays

(H/'episodes').mkdir(exist_ok=True)
for idx,(layout,st) in enumerate(plan):
    f=H/'episodes'/f"{st['seed']}.json"
    if f.exists():
        a=read(f);assert a['actor_sha256']==sha and a['split']=='train'
        continue
    row,_,_=observed(layout,st);trajectory=None
    if row['verified_success'] and row['strict_reapproach']:
        repeated,meta,arrays=observed(layout,st,True)
        assert row==repeated and meta['policy_imitation_eligible'] and len(arrays['time'])==meta['steps']+1 and abs(arrays['time'][0])<1e-12
        saved=H/'goals';saved.mkdir(exist_ok=True)
        trajectory=saved/f"{st['seed']}.npz";tmp=trajectory.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(trajectory)
        with np.load(trajectory) as saved_data:validate_arrays(saved_data,meta)
        dump(trajectory.with_suffix('.json'),dict(**meta,seed=st['seed'],split='train',layout=layout,actor_sha256=sha,initial_conditions=row['initial_conditions'],course_verified_success=True,strict_reapproach=True,reproduced=True))
    dump(f,dict(**row,split='train',layout=layout,group=groups[idx%3],actor_sha256=sha,trajectory=str(trajectory.relative_to(H)) if trajectory else None))
    print(idx+1,layout,row['terminal_cause'],row['strict_reapproach'],bool(trajectory),flush=True)
rows=[read(H/'episodes'/f"{st['seed']}.json") for _,st in plan]
def stats(z):return dict(starts=len(z),touches=sum(r['first_touch_s'] is not None for r in z),goals=sum(r['verified_success'] for r in z),falls=sum(r['fall'] for r in z),genuine_reattempts=sum(r['strict_reapproach'] for r in z),scoring_reattempts=sum(r['strict_reapproach'] and r['verified_success'] for r in z))
summary=dict(total=stats(rows),groups={g:stats([r for r in rows if r['group']==g]) for g in groups},trajectories=[r['trajectory'] for r in rows if r['trajectory']],actor_sha256=sha)
dump(H/'summary.json',summary);print(summary)
