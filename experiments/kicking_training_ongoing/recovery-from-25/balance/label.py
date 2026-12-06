"""Label short-horizon balance and kick-direction corrections with the unchanged PD plant."""
from pathlib import Path
import json
import sys
import mujoco as mj
import numpy as np
from q1_soccer.play import StudentPlayback
from screen import HERE,review

def directions():
    basis=np.zeros((6,22))
    for base in (0,6):
        basis[0,base:base+6]=[-.34,0,0,.52,-.38,0]
        basis[1,base:base+6]=[.32,0,0,0,-.54,0]
        basis[2,base+1],basis[2,base+5]=.42,-.48
        sign=1 if base==0 else -1
        basis[3,base],basis[3,base+3]=sign*.44,-sign*.32
        basis[4,base+1],basis[4,base+5]=sign*.38,-sign*.44
        basis[5,base+2]=sign*.42
    basis[2,12]=-.16
    return np.concatenate([np.zeros((1,22)),basis,-basis]).astype('f')

def run():
    p=StudentPlayback(review.INCUMBENT,reset_mode='default').player
    m=p.model; d=p.data; root=m.body('pelvis').id; ba=p.ball_addr
    bank=directions(); n=12; phases=np.minimum(1,np.arange(n,0,-1)/4.)[:,None]
    offsets=phases[None,:,:]*(p.action_scale*bank)[:,None,:]
    dest=HERE/'labels';dest.mkdir(exist_ok=True)
    for f in sorted((HERE/'states').glob('*.npz'))[int(sys.argv[1])::2]:
        output=dest/f.name
        if output.exists():continue
        ep=np.load(f); report=json.loads(f.with_suffix('.json').read_text())
        q,v,w,target,t=(ep[k] for k in ('qpos','qvel','warm','targets','time'))
        contact=round((report['first_touch_s'] or 2.)/.02)
        ts=set(contact+off for off in (-35,-25,-18,-12,-8,-3,3,8,15,25,43,65))
        if report['fall']:ts.update(len(t)-off for off in (35,28,21,15))
        if not report['goal']:
            dist=np.linalg.norm(q[:,:2]-q[:,ba:ba+2],axis=1)
            ts.update(i for i in range(contact+70,len(t)-n,35) if dist[i]<.9)
        ts=sorted(i for i in ts if 2<=i<len(t)-n)
        costs=[]; errs=[]
        for i in ts:
            scores=[]
            for b in range(len(bank)):
                mj.mj_resetData(m,d)
                d.qpos[:]=q[i];d.qvel[:]=v[i];d.time=t[i]
                mj.mj_forward(m,d);d.qacc_warmstart[:]=w[i]
                for j,tar in enumerate(target[i:i+n]+offsets[b]):
                    for _ in range(p.decimation):
                        torque=p.kp*(tar-d.qpos[p.pos_addrs])-p.kd*d.qvel[p.vel_addrs]
                        d.ctrl[:]=np.clip(torque,-p.effort_limits,p.effort_limits)
                        mj.mj_step(m,d)
                mj.mj_forward(m,d)
                R=d.xmat[root].reshape(3,3);g=-R[2,:]
                wx,wy,_=d.sensor('angular-velocity').data
                # Predict the signed fall angle a further 100 ms at the achieved angular velocity.
                rates=np.array([wy,-wx]); tilt=g[:2]+.10*rates
                risk=np.maximum(0.,np.abs(tilt)-[.22,.14])
                posture=2.6*np.linalg.norm(risk)+max(0,.375-d.qpos[2])*9+max(0,-.32-d.qvel[2])*.55
                bx,by=d.qpos[ba:ba+2]; vx,vy=d.qvel[p.ball_vel_addr:p.ball_vel_addr+2]
                # Preserve forward ball speed and discourage paths that would miss the goal mouth.
                gdx=max(.2,7.-bx); axis=np.array([gdx,-by]);axis/=np.linalg.norm(axis)
                along,lateral=vx*axis[0]+vy*axis[1],-vx*axis[1]+vy*axis[0]
                ball=.09*max(-1.,min(4.,along))-.20*max(0.,abs(lateral)-.10)
                scores.append(posture-ball)
                if b==0:errs.append(np.max(np.abs(d.qpos-q[i+n])))
            costs.append(scores)
        np.savez(output,i=ts,cost=costs,err=errs,bank=bank)
        print(f.stem,len(ts),np.max(errs),flush=True)
if __name__=='__main__':run()
