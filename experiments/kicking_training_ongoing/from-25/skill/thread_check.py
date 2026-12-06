"""Check whether grader thread count changes one-history actions on collected observations."""
import json
import numpy as np
import torch
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from panels import BASE,HERE,STUDY,atomic
torch.set_num_threads(1)
actor=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())).eval()
actor.load_state_dict(torch.load(BASE,weights_only=True,map_location="cpu")["actor"])
paths=json.loads((STUDY/"training-examples-index.json").read_text())
histories=[]
for r in paths:
    with np.load(STUDY/r["trajectory"]) as f:
        o=f["observations"];h=f["initial_history"]
    for k in np.unique(np.r_[0,10,25,45,np.linspace(55,len(o)-1,8,dtype=int)]):
        histories.append(torch.tensor(observation_history(o,int(k),h))[None].float())
with torch.inference_mode():
    a=torch.cat([actor(h) for h in histories])
    torch.set_num_threads(2)
    b=torch.cat([actor(h) for h in histories])
dif=(a-b).abs()
rec=dict(episodes=len(paths),windows=len(a),identical_windows=int((dif.max(1).values==0).sum()),
         action_rmse=float(dif.square().mean().sqrt()),max_action_difference=float(dif.max()))
atomic(HERE/"thread-check.json",rec)
print(rec)
