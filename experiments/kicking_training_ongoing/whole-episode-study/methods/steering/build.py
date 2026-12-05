"""Compile three causal ball-search strategies into the original Actor's input weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from q1_soccer.stage_objective import stage_success

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
cfg = yaml.safe_load((EXPERT / "configs/Q1.yaml").read_text())
source = ROOT / "shared/supermimic/expert/checkpoints/model_17800.pth"
features = [6, 7, 8, 9, 10, 11, 12]
parser=argparse.ArgumentParser()
parser.add_argument("--actor",type=Path)
args=parser.parse_args()
prefix=args.actor.stem+"-" if args.actor else ""

def desired(obs):
    goal = obs[:, 9:11]
    return (1 - obs[:, 8:9]) * 1.1 * goal / np.linalg.norm(goal, axis=1, keepdims=True).clip(.1)

known = ([HERE.parent/r for r in json.loads((HERE/"fit.json").read_text())["sources"]]
         if (HERE/"fit.json").exists() else sorted((HERE.parent / "native/screen").glob("*/*.npz")))
train, hold = [], []
for path in known:
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["split"] == "train" and stage_success(meta, "kick_upright")
    with np.load(path, allow_pickle=False) as f:
        frames = f["observations"]
    # Fit different seeds from the diagnostic holdout even when several arms score the same start.
    dest = hold if meta["base_case_index"] % 5 == 0 else train
    dest.append(frames[np.linspace(0,len(frames)-1,min(len(frames),120),dtype=int)])
x = np.concatenate(train)
held = np.concatenate(hold)
reg = Ridge(alpha=2.).fit(x[:,features], desired(x))
fit = dict(sources=[str(p.relative_to(HERE.parent)) for p in known],
           coefficients=reg.coef_.tolist(),intercept=reg.intercept_.tolist(),
           train_frames=len(x),other_layout_frames=len(held),features=features,
           withheld_vector_rmse=float(np.mean((reg.predict(held[:,features])-desired(held))**2)**.5))
for name in ("visibility", "forward", "affine"):
    # transformed observation = M @ original + b. The raw sensor is untouched.
    m = torch.eye(79)
    b = torch.zeros(79)
    m[8] = 0
    b[8] = 1
    if name == "forward":
        b[6] = 1.1
        m[6,8] -= 1.1
    if name == "affine":
        m[6:8,features] += torch.tensor(reg.coef_,dtype=m.dtype)
        b[6:8] = torch.tensor(reg.intercept_,dtype=m.dtype)
    pol = VisionPolicy(cfg,source).eval()
    if args.actor:
        pol.load_state_dict(torch.load(args.actor,weights_only=True,map_location="cpu")["actor"])
    with torch.no_grad():
        original = VisionPolicy(cfg).eval()
        original.load_state_dict(pol.state_dict())
        enc = pol.encoder[0]
        w = enc.weight.reshape(-1,50,79)
        enc.bias.add_(w.sum(1) @ b)
        w.copy_(w @ m)
        dec = pol.decoder[0]
        direct = dec.weight[:,:79]
        dec.bias.add_(direct @ b)
        direct.copy_(direct @ m)
        probe = torch.from_numpy(held[:100].reshape(2,50,79)).float()
        delta = (pol(probe)-original(probe @ m.T+b)).abs().max().item()
        assert delta < .0001
        fit[name] = {"max_action_error_from_compilation":delta}
    destination=HERE/f"{prefix}{name}.pt"
    if destination.exists():
        existing=torch.load(destination,weights_only=True,map_location="cpu")["actor"]
        assert all(torch.equal(existing[k],v) for k,v in pol.state_dict().items())
    else:
        torch.save(dict(format="primebot_supermimic_soccer_v1",actor=pol.state_dict()),destination)
(HERE/f"{prefix}fit.json").write_text(json.dumps(fit,indent=2)+"\n")
