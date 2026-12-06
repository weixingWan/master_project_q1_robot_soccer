"""Measure the winning contact patch on the foot, and its 3-D approach on both policies."""
import numpy as np
import mujoco
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback
from panel import e,P

class EndCapture(Exception):pass
torch.set_num_threads(1)
cases=fixed_cases();starts={s['seed']:(layout,s) for layout,s in e.starts('fit')}
out=P/'patch-traces';out.mkdir(exist_ok=True)
for tag,ck in [('original',e.ORIG),('starting',e.START)]:
    player=StudentPlayback(ck,reset_mode='default').player
    feet=[player.model.body(n).id for n in player.cfg['asset']['foot_names']]
    ballgeom=player.model.geom('soccer_ball').id
    for pair in e.read(P/'paired-reference/result.json'):
        if not pair['rescued']:continue
        seed=pair['seed'];file=out/f'{seed}-{tag}.npz'
        if file.exists():continue
        layout,st=starts[seed]
        correct=e.read(P/'paired-reference'/f'{seed}.json');t0=round(correct['first_touch_s']/.02)
        patch=[];obs=[];ball=[];pose=[];rotation=[];J=[];R=[]
        def capture(o,h,a):
            if len(obs)>t0+4:raise EndCapture()
            obs.append(o);ball.append(player.data.qpos[player.ball_addr:player.ball_addr+3].copy())
            pose.append(player.data.xpos[feet].copy())
            rotation.append(player.data.xmat[feet].reshape(2,3,3).copy())
            jac=[];rot=[]
            for side,body in enumerate(feet):
                j=np.zeros((3,player.model.nv));jr=np.zeros_like(j)
                mujoco.mj_jacBody(player.model,player.data,j,jr,body)
                ids=player.vel_addrs[6*side:6*side+6]
                jac.append(j[:,ids].copy());rot.append(jr[:,ids].copy())
            J.append(jac);R.append(rot)
        def physics():
            if patch:return
            pairs=player.data.contact.geom
            for idx in np.flatnonzero((pairs[:,0]==ballgeom)|(pairs[:,1]==ballgeom)):
                other=pairs[idx,1] if pairs[idx,0]==ballgeom else pairs[idx,0]
                body=int(player.model.geom_bodyid[other])
                if body in feet and player.data.contact.dist[idx]<=0:
                    local=player.data.xmat[body].reshape(3,3).T@(player.data.contact[idx].pos-player.data.xpos[body])
                    patch.extend([feet.index(body),*local,player.physics_steps*player.model.opt.timestep]);break
        orig=player.step;player.step=lambda *a,**k:orig(*a,**k,on_control=capture,on_physics=physics)
        try:_kicking_episode(player,cases[layout],st,duration_s=60.)
        except EndCapture:pass
        finally:player.step=orig
        if tag=='original':assert patch and abs(patch[-1]-correct['first_touch_s'])<1e-8
        else:
            with np.load(P/'runs/fit/incumbent'/f'{seed}.npz') as saved:
                assert np.array_equal(np.asarray(obs),saved['observations'][:len(obs)])
        np.savez_compressed(file,ball=ball,pose=pose,orientation=rotation,jac=J,angular_jac=R,first_patch=patch)
print('Exact matched control histories and original first contact confirmed.',flush=True)
