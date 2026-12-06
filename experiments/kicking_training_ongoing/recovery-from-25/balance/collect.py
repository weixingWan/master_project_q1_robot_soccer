"""Record the protected Actor's own training states to label balance corrections in MuJoCo."""
from pathlib import Path
import numpy as np
import torch
from screen import HERE,review
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback

torch.set_num_threads(1)
player=StudentPlayback(review.INCUMBENT,reset_mode="default").player
directory=HERE/"states"
directory.mkdir(exist_ok=True)
cases=fixed_cases()
for layout,st in review.starts("balanced"):
    seed=st["seed"]; dest=directory/f"{seed}.npz"
    if dest.exists():continue
    values=[];pad=[]
    def capture(obs,history,action):
        d=player.data
        if not pad:pad.append(history.copy())
        values.append((obs, d.qpos.copy(),d.qvel.copy(),d.qacc_warmstart.copy(),player.targets.copy(),d.time))
    ordinary=player.step
    def observed(*args,**kwargs):return ordinary(*args,**kwargs,on_control=capture)
    player.step=observed
    try:r=_kicking_episode(player,cases[layout],st,duration_s=60.)
    finally:player.step=ordinary
    fields=list(zip(*values))
    np.savez_compressed(dest,obs=fields[0],qpos=fields[1],qvel=fields[2],warm=fields[3],targets=fields[4],time=fields[5],initial=pad[0])
    review.dump(dest.with_suffix(".json"),dict(layout=layout,**r))
    print(seed,layout,r["terminal_cause"],len(values),flush=True)
