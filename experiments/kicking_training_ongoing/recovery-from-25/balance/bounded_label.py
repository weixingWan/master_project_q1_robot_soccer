"""Fit affordable feedback in raw-action space under both course command bounds."""
from pathlib import Path
import sys
import numpy as np
import torch
import mujoco as mj
from expert.dataset import observation_history
from screen import HERE,review
from label import directions
from q1_soccer.play import StudentPlayback
import json

torch.set_num_threads(1)
p=StudentPlayback(review.INCUMBENT,reset_mode='default').player;m=p.model;d=p.data
rt=m.body('pelvis').id;ba=p.ball_addr; bv=p.ball_vel_addr
limits=m.jnt_range[m.actuator_trnid[:,0]];bank=directions()
out=HERE/'bounded-labels';out.mkdir(exist_ok=True)
for f in sorted((HERE/'states').glob('*.npz'))[int(sys.argv[1])::2]:
    ep=np.load(f); r=json.loads(f.with_suffix('.json').read_text()); saved=out/f.name
    if saved.exists():continue
    q,v,w,t,tar,obs,pad=(ep[k] for k in ('qpos','qvel','warm','time','targets','obs','initial'))
    contact=round((r['first_touch_s'] or -1000)/.02)
    starts=set(contact+x for x in (-25,-19,-14,-10,-7,-3,4,10,20,30,48))
    if r['fall']:starts.update(len(t)-x for x in (33,26,21,16))
    dist=np.linalg.norm(q[:,:2]-q[:,ba:ba+2],axis=1)
    starts.update(i for i in range(max(12,contact+90),min(len(t)-20,800),40) if dist[i]<.82)
    starts=sorted(i for i in starts if i>=4 and i+16<len(t))
    if not starts:
        starts=[min(50,len(t)-17)]
    raw={}
    for i in sorted({j for i in starts for j in range(i,min(i+26,len(t)-1))}):
        h=torch.from_numpy(observation_history(obs,i,pad)).unsqueeze(0).float()
        raw[i]=p.policy(h[:,0],h)[0].numpy()
    costs=[];errs=[]
    for i in starts:
        # Allow up to half a second from the selected action through impact. For recovery use .32 s.
        n=min(max(16,min(26,contact+5-i)),len(t)-i-1)
        acts=np.stack([raw[j] for j in range(i,i+n)])
        ramp=np.clip((9-np.arange(n))/3,0,1)
        changed=acts[None,:,:]+bank[:,None,:]*ramp[None,:,None]
        limited=np.clip(p.default_pos+p.action_scale*np.clip(changed,-1,1),limits[:,0],limits[:,1])
        targets=np.clip(tar[i:i+n]+limited-limited[0],limits[:,0],limits[:,1])
        targets[0]=tar[i:i+n]  # exact control replay
        scores=[]
        for b,commands in enumerate(targets):
            mj.mj_resetData(m,d);d.qpos[:]=q[i];d.qvel[:]=v[i];d.time=t[i]
            mj.mj_forward(m,d);d.qacc_warmstart[:]=w[i]
            for cmd in commands:
                for _ in range(p.decimation):
                    d.ctrl[:]=np.clip(p.kp*(cmd-d.qpos[p.pos_addrs])-p.kd*d.qvel[p.vel_addrs],-p.effort_limits,p.effort_limits)
                    mj.mj_step(m,d)
            mj.mj_forward(m,d)
            g=-d.xmat[rt].reshape(3,3)[2]
            wx,wy,_=d.sensor('angular-velocity').data
            tilt=g[:2]+.08*np.array([wy,-wx])
            risk=1.45*np.linalg.norm(np.maximum(0,np.abs(tilt)-[.38,.16]))+6*max(0,.36-d.qpos[2])+.40*max(0,-.35-d.qvel[2])
            bx,by=d.qpos[ba:ba+2]; vel=d.qvel[bv:bv+2]; axis=np.array([7-bx,-by]);length=np.linalg.norm(axis);axis/=length
            along=vel@axis; side=abs(vel[1]*axis[0]-vel[0]*axis[1])
            # Penalize the predicted miss cone, normalized by remaining distance. Forward movement alone can be wide.
            shot=.95*max(0,side-max(0,along)*1.15/max(1,length))-.27*np.clip(along,-1,4)
            scores.append(risk+shot)
            if b==0:errs.append(abs(d.qpos-q[i+n]).max())
        costs.append(scores)
    np.savez(saved,i=starts,cost=costs,bank=bank,err=errs)
    print(r['layout'],len(starts),round(max(errs),8),flush=True)
