"""Measure the action-learning signal when the teacher imitates its own goals."""
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

here=Path(__file__).resolve().parent
root=here.parents[1]
torch.set_num_threads(1)
teacher=VisionPolicy(yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text()),root/"shared/supermimic/expert/checkpoints/model_17800.pth").eval()
summary={}
for arm,folder in (("teacher goals",here.parent/"kicking-training-audit-20261205-2216/coverage/online"),
                   ("settled goals",here/"native/screen/settle"),("run-up goals",here/"approach/screen/early-runup")):
    squares=[[],[]]
    paths=sorted(folder.glob("*.npz"))
    for path in paths:
        m=json.loads(path.with_suffix(".json").read_text())
        assert m["split"]=="train" and m["verified_success"]
        with np.load(path) as d:
            obs=d["observations"]; h=d["initial_history"]; labels=d["raw_actions"]
        for i,frames in enumerate((np.arange(min(30,len(obs))),np.linspace(30,len(obs)-1,36,dtype=int))):
            histories=torch.from_numpy(np.stack([observation_history(obs,int(t),h) for t in frames])).float()
            with torch.inference_mode(): actions=teacher(histories).numpy()
            squares[i].append((actions-labels[frames])**2)
    summary[arm]=dict(episodes=len(paths),startup_action_rmse=float(np.sqrt(np.mean(np.concatenate(squares[0])))),
                      later_action_rmse=float(np.sqrt(np.mean(np.concatenate(squares[1])))))
(here/"imitation-signal.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary,flush=True)
