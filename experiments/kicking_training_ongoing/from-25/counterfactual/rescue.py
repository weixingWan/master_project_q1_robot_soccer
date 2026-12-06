"""Explore short alternative actions on matched failing training starts and retain real goal rescues."""
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from evaluate_q1 import fixed_cases
from course_evaluation.runner import _kicking_episode
from course_evaluation.protocol import DEFAULT_POSITION_JITTER_M,DEFAULT_YAW_JITTER_DEG
from expert.collect import split_for
from q1_soccer.play import StudentPlayback
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from review import INCUMBENT,HASH,TEACHER,dump,digest

class Pulse:
    def __init__(self,policy):
        self.actor=policy
    def start(self,center,delta):
        self.center=center
        self.delta=torch.tensor(delta,dtype=torch.float32)
        self.observations=[]
        self.actions=[]
        self.weights=[]
    def __call__(self,obs,history):
        t=len(self.actions)*.02
        u=(t-self.center+.28)/.34
        w=math.sin(math.pi*u)**2 if 0<u<1 else 0.
        action=self.actor(obs,history)+w*self.delta
        self.observations.append(obs.numpy()[0].copy())
        self.actions.append(action.numpy()[0].copy())
        self.weights.append(w)
        return action

def main():
    torch.set_num_threads(1)
    assert digest(INCUMBENT)==HASH
    player=StudentPlayback(INCUMBENT,reset_mode="default").player
    controller=Pulse(player.policy);player.policy=controller
    ball=player.model.geom("soccer_ball").id
    feet=[player.model.body(n).id for n in player.cfg["asset"]["foot_names"]]
    isfoot={g:feet.index(body) for g,body in enumerate(player.model.geom_bodyid) if body in feet}
    native_step=player.step
    foot=[]
    def step(*args,**kwargs):
        cause=native_step(*args,**kwargs)
        if not foot:
            for c in player.data.contact:
                a,b=int(c.geom1),int(c.geom2)
                fg=b if a==ball else a if b==ball else -1
                if fg in isfoot:
                    foot.append(isfoot[fg]);break
        return cause
    player.step=step
    cases=fixed_cases()
    attempts=HERE/"train";attempts.mkdir(exist_ok=True)
    for i in range(30):
        layout=6+i%6;seed=13_600_000+100*i
        while split_for(seed,TEACHER)!="train":seed+=1
        d=attempts/str(seed);d.mkdir(exist_ok=True)
        if (d/"done.json").exists():continue
        rng=np.random.default_rng(seed);angle=rng.uniform(0,math.tau)
        r=DEFAULT_POSITION_JITTER_M*math.sqrt(float(rng.random()))
        st=dict(seed=seed,case_id="private-training",position_offset_xy_m=[r*math.cos(angle),r*math.sin(angle)],
                yaw_offset_deg=float(rng.uniform(-DEFAULT_YAW_JITTER_DEG,DEFAULT_YAW_JITTER_DEG)))
        controller.start(-1.,np.zeros(22));foot.clear()
        b=_kicking_episode(player,cases[layout],st,duration_s=60.)
        dump(d/"baseline.json",dict(**b,layout=layout,first_foot=foot[0] if foot else None))
        np.savez_compressed(d/"baseline-observations.npz",obs=np.stack(controller.observations))
        winner=None
        if not b["success"] and foot and b["first_touch_s"] is not None:
            side=foot[0];j=6*side;opp=6-j
            # Evaluate a different swing plane and foot speed on exactly the failing start.
            # The strike time is available only to this training demonstrator.
            vectors=[(.20,.10,-.30,.18),(-.20,-.10,-.30,.18),
                     (0.,0.,-.45,.30),(0.,0.,.32,-.20)]
            vectors.extend(rng.uniform([-.32,-.16,-.48,-.22],[.32,.16,.28,.28],(4,4)))
            for trial,(yaw,roll,knee,pitch) in enumerate(vectors):
                delta=np.zeros(22,np.float32)
                delta[j:j+6]=[pitch,roll,yaw,knee,-.5*(pitch+knee),-.5*roll]
                delta[opp+2]=-.30*yaw
                controller.start(b["first_touch_s"],delta);foot.clear()
                c=_kicking_episode(player,cases[layout],st,duration_s=60.)
                dump(d/f"choice-{trial}.json",dict(**c,layout=layout,delta=delta.tolist(),trigger_s=b["first_touch_s"]))
                if c["success"]:
                    winner=trial
                    np.savez_compressed(d/"rescued-actions.npz",obs=np.stack(controller.observations),
                                        actions=np.stack(controller.actions),strength=np.array(controller.weights,dtype='f'),
                                        delta=delta)
                    break
        dump(d/"done.json",dict(seed=seed,layout=layout,base_goal=b["success"],winner=winner))
        print(i+1,layout,b["terminal_cause"],winner,flush=True)

if __name__=="__main__":main()
