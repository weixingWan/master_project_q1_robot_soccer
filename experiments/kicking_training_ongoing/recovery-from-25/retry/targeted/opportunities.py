"""Replay the targeted train collection to measure first release and loose-ball opportunities."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from evaluate_q1 import fixed_cases,has_foot_contact
from expert.termination import FlatTerrain
from course_evaluation.runner import _kicking_episode
from q1_soccer.play import StudentPlayback
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]))
from review import read,dump,digest
checkpoint=H.parents[1]/'combined/launch-search.pt';protocol=read(H/'protocol.json')
assert digest(checkpoint)==protocol['actor_sha256']
torch.set_num_threads(1)
p=StudentPlayback(checkpoint,reset_mode='default').player
ball=p.model.geom('soccer_ball').id;foot={p.model.body(n).id for n in p.cfg['asset']['foot_names']}
feet={g for g,b in enumerate(p.model.geom_bodyid) if b in foot and p.model.geom_contype[g]}
dt=p.model.opt.timestep;cases=fixed_cases();nmax=round(60/dt)
boundary=(-.9*FlatTerrain.border_size,FlatTerrain.env_width+.9*FlatTerrain.border_size,FlatTerrain.env_length+.9*FlatTerrain.border_size)
velocity_address=p.model.jnt_dofadr[p.root_joint]
def window(mask):
    edge=np.flatnonzero(np.diff(np.r_[False,mask,False]));starts=edge[::2];lens=edge[1::2]-starts
    idx=np.flatnonzero((lens-1)*dt>=.2-1e-9)
    return round((starts[idx[0]]+1)*dt,3) if len(idx) else None
def key(d,s):return f"{d:g}m_{s:g}mps"
distances=[.75,1.,1.5];speedcaps=[.25,.5,.75,1.5,3.]
def replay(layout,st,prior):
    # Only arrays received through native physics callbacks are used for diagnostics.
    a=np.empty((nmax,9));hits=[];count=0
    def physics():
        nonlocal count
        pos=p.data.qpos;vel=p.data.qvel
        a[count,:2]=pos[p.ball_addr:p.ball_addr+2];a[count,2:4]=vel[p.ball_vel_addr:p.ball_vel_addr+2]
        a[count,4:7]=pos[p.root_addr:p.root_addr+3];v=vel[velocity_address:velocity_address+6];a[count,7]=v@v
        hit=has_foot_contact(p,feet,ball);a[count,8]=hit
        if hit:hits.append(count)
        count+=1
    step=p.step;p.step=lambda *args,**kw:step(*args,**kw,on_physics=physics)
    try:r=_kicking_episode(p,cases[layout],st,duration_s=60.)
    finally:p.step=step
    r=json.loads(json.dumps(r))
    assert all(r[k]==prior[k] for k in r),{k:(r[k],prior[k]) for k in r if r[k]!=prior[k]}
    a=a[:count];xy=a[:,:2];vx=a[:,2:4];root=a[:,4:7];idx=np.arange(count)
    speed=np.linalg.norm(vx,axis=1);distance=np.linalg.norm(xy-root[:,:2],axis=1)
    g=np.flatnonzero((xy[:,0]>7)&(abs(xy[:,1])<1.3));cross=g[0] if len(g) else count
    # End the opportunity search at the first out-of-play frame, even if the native
    # terminal check waits for the next control tick. The same fall tests apply as in Q1.
    out=np.flatnonzero((abs(xy[:,0])>7)|(abs(xy[:,1])>4.5));end=min(cross,out[0] if len(out) else count)
    eligible=(idx<end)&(a[:,8]==0)&(root[:,2]>=p.cfg['rewards']['terminate_height'])&(a[:,7]<=p.cfg['rewards']['terminate_vel'])&(root[:,0]>=boundary[0])&(root[:,1]>=boundary[0])&(root[:,0]<=boundary[1])&(root[:,1]<=boundary[2])
    ans=dict(seed=st['seed'],layout=layout,group=prior['group'],cause=r['terminal_cause'],goal=r['verified_success'],any_touch=bool(hits),before_goal_bouts={},release=None,opportunities={},before_next_bout=None,slow=None,rolling=None,fast=None,any_speed=None)
    hits=np.asarray(hits,int)
    before=hits[hits<cross]
    for gap in [.1,.3]:
        ans['before_goal_bouts'][str(gap)]=1+int((np.diff(before)*dt>=gap-1e-9).sum()) if len(before) else 0
    if not len(before):return ans
    groups=np.split(before,np.flatnonzero(np.diff(before)*dt>=.1-1e-9)+1)
    start=int(groups[0][-1]+1);stop=min(start+round(.04/dt),count,int(groups[1][0]) if len(groups)>1 else count,cross)
    if start>=stop:return ans
    # Mean velocity over 40 ms immediately after foot release, in world coordinates.
    vector=vx[start:stop].mean(0);v=float(np.linalg.norm(vector));toward=np.array([7.,0.])-xy[start];dot=float(vector@toward);cr=float(vector[0]*toward[1]-vector[1]*toward[0])
    ans['release']=dict(t_s=round((start+1)*dt,3),speed_m_s=v,abs_heading_error_deg=float(abs(np.degrees(np.arctan2(cr,dot)))) if v>=.2 else None)
    eligible &= (idx-start)*dt>=.5-1e-9
    for d in distances:
        for s in speedcaps:
            ans['opportunities'][key(d,s)]=window(eligible&(distance<=d)&(speed<=s))
    near=eligible&(distance<=1)
    ans['slow']=window(near&(speed<=.2));ans['rolling']=window(near&(speed>.2)&(speed<=.75));ans['fast']=window(near&(speed>.75));ans['any_speed']=window(near)
    ans['before_next_bout']=window(near&(speed<=.75)&(idx<(groups[1][0] if len(groups)>1 else count)))
    return ans
root=H/'opportunities';root.mkdir(exist_ok=True)
for layout,st in protocol['starts']:
    f=root/f"{st['seed']}.json"
    if not f.exists():dump(f,replay(layout,st,read(H/'episodes'/f.name)))
rows=[read(root/f"{st['seed']}.json") for _,st in protocol['starts']]
goals=[r for r in rows if r['goal']];failed=[r for r in rows if not r['goal']]
def desc(x):
    if not x:return dict(n=0)
    return dict(n=len(x),q25=round(float(np.quantile(x,.25)),3),median=round(float(np.median(x)),3),q75=round(float(np.quantile(x,.75)),3))
def release(z):
    raw=[r['release'] for r in z if r['release']];moving=[r for r in raw if r['abs_heading_error_deg'] is not None]
    return dict(episodes=len(z),contacted=sum(r['any_touch'] for r in z),all_measurable_speed_m_s=desc([r['speed_m_s'] for r in raw]),moving_speed_m_s=desc([r['speed_m_s'] for r in moving]),moving_heading_error_deg=desc([r['abs_heading_error_deg'] for r in moving]))
def op(r):return r['opportunities'].get(key(1,.75)) is not None
pools={'goals':goals,'all_failures':failed,**{c:[r for r in failed if r['cause']==c] for c in sorted(set(r['cause'] for r in failed))}}
summary=dict(sha256=protocol['actor_sha256'],reproduced=len(rows),first_bout_only_goals={k:sum(r['before_goal_bouts'][k]==1 for r in goals) for k in ('0.1','0.3')},goals=len(goals),release={k:release(v) for k,v in pools.items()},opportunities=dict(all_failures=len(failed),no_initial_contact=sum(not r['any_touch'] for r in failed),primary=sum(op(r) for r in failed),affected_seeds=[r['seed'] for r in failed if op(r)],before_next_bout=sum(r['before_next_bout'] is not None for r in failed),any_speed=sum(r['any_speed'] is not None for r in failed),slow_le_0_2=sum(r['slow'] is not None for r in failed),rolling_0_2_to_0_75=sum(r['rolling'] is not None for r in failed),over_0_75=sum(r['fast'] is not None for r in failed),both_slow_and_rolling=sum(r['rolling'] is not None and r['slow'] is not None for r in failed),by_cause={k:[sum(op(r) for r in v),len(v)] for k,v in pools.items() if k not in ('goals','all_failures')},sensitivity={key(d,s):sum(r['opportunities'].get(key(d,s)) is not None for r in failed) for d in distances for s in speedcaps}),measurement=dict(release='Mean horizontal ball velocity over first 40ms free after initial bout. Relative to vector from ball to goal center. Heading is absolute and suppressed for speed below 0.20 m/s.',opportunity='>=0.50s after release, in play and upright by course bounds; no foot contact; robot–ball horizontal distance <= threshold and horizontal speed <= cap continuously for 0.20s. Primary thresholds 1.0m and 0.75m/s. Counts episodes, not events.',bout='New bout starts after >=0.10s or >=0.30s off ball. Crossing is the first entry into the goal mouth.'))
dump(H/'first_strike_opportunities.json',summary);print(summary,flush=True)
