"""Distill the causal waist controller into two early ELUs inside the standard Actor."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT.parent / "kicking-full-goal-20261206"
sys.path[:0] = [str(ROOT), str(ROOT / "contact")]
from gaze_policy import waist_delta
from review import INCUMBENT, HASH, digest, dump

torch.manual_seed(74833)
torch.set_num_threads(1)
cfg = yaml.safe_load((EXPERT / "configs/Q1.yaml").read_text())
assert digest(INCUMBENT) == HASH
checkpoint = torch.load(INCUMBENT, weights_only=True, map_location="cpu")
net = VisionPolicy(cfg).eval().requires_grad_(False)
net.load_state_dict(checkpoint["actor"])
clock = json.loads((ARCHIVE / "native_rl/routed.json").read_text())["lanes"]
files = [(r["seed"], ARCHIVE / r["trajectory"]) for r in
         json.loads((ARCHIVE / "training-goals.json").read_text())["trajectories"]]
for source in ("training", "training-near-right"):
    folder = ROOT / "contact" / source
    files.extend((seed, folder / f"{seed}.npz") for seed, _ in
                 json.loads((folder / "manifest.json").read_text())["goals"])
val = set(sorted({s for s, _ in files}, key=lambda s: hashlib.sha256(str(s).encode()).digest())[::5])
cols = [8, 9, 10, 70, 79 + clock[2]]
parts = []
dec = net.decoder
for seed, path in files:
    with np.load(path) as ep:
        obs, initial = ep["observations"], ep["initial_history"]
    tt = np.unique(np.r_[np.arange(0, min(170, len(obs)), 3), np.linspace(0, len(obs)-1, 60, dtype=int)])
    h = torch.from_numpy(np.stack([observation_history(obs, int(t), initial) for t in tt])).float()
    inputs = torch.cat([h[:, 0], net.encoder(h.flatten(1))], 1)
    a = dec[:2](inputs); b = dec[2:4](a); c = dec[4:6](b)
    y = waist_delta(h[:, 0], h, dec[6](c))
    parts.append((inputs, a, b, c, y, torch.tensor(tt), torch.full((len(tt),), seed not in val)))
x, a, b, c, y, times, train = [torch.cat(t) for t in zip(*parts)]
del parts
xs = x[:, cols]
mu, scale = xs[train].mean(0), xs[train].std(0).clamp_min(.05)
xx = (xs - mu) / scale
target = y < -.12
lr = LogisticRegression(C=.4, max_iter=500).fit(xx[train], target[train])
w = torch.nn.Parameter(torch.tensor(lr.coef_[0], dtype=torch.float32))
bias = torch.nn.Parameter(torch.tensor(lr.intercept_[0], dtype=torch.float32))
amp = torch.nn.Parameter(torch.tensor(.75))
opt = torch.optim.Adam([w, bias, amp], lr=.012)
active = y < -.055
groups = [torch.where(m & train)[0] for m in (active, ~active & (times < 30), ~active & (times >= 30))]

def predict(u):
    score = u @ w + bias
    return -amp * (F.elu(score + 1) - F.elu(score - 1)) / 2

def rms(v):
    return float(v.detach().square().mean().sqrt())

best = None
for i in range(1201):
    if i % 100 == 0:
        with torch.no_grad():
            err = predict(xx) - y
            stats = dict(active=rms(err[~train & active]), off=rms(err[~train & ~active]),
                         early=rms(err[~train & (times < 28)]), all=rms(err[~train]))
            merit = stats["active"] + 2*stats["off"] + 2*stats["early"]
            if best is None or merit < best[0]:
                best = merit, i, stats, w.detach().clone(), bias.detach().clone(), amp.detach().clone()
    idx = torch.cat([g[torch.randint(len(g), (k,))] for g, k in zip(groups, (80, 100, 200))])
    loss = (predict(xx[idx]) - y[idx]).square().mean()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        amp.clamp_(.3, .80)

def reserve(hidden, downstream, count, protected):
    v = hidden[train].double()
    mean = v.mean(0)
    v -= mean
    cov = v.T @ v / len(v)
    inv = torch.linalg.inv(cov + .0005 * torch.eye(len(mean)))
    ranks = (downstream.weight.norm(dim=0) / inv.diag().sqrt()).argsort().tolist()
    remove = [j for j in ranks if j not in protected][:count]
    keep = [j for j in range(len(mean)) if j not in remove]
    coef = torch.linalg.solve(cov[keep][:, keep] + .00005*torch.eye(len(keep)), cov[keep][:, remove])
    offset = mean[remove] - mean[keep] @ coef
    old = downstream.weight[:, remove].clone()
    downstream.weight[:, keep] += old @ coef.float().T
    downstream.bias += old @ offset.float()
    downstream.weight[:, remove] = 0
    return remove

before = dec[6](c)
j0 = reserve(a, dec[2], 2, [clock[3]])
j1 = reserve(dec[:4](x), dec[4], 1, [clock[4]])[0]
j2 = reserve(dec[:6](x), dec[6], 1, clock[5])[0]
_, epoch, offline, coef, intercept, max_delta = best
coef = coef / scale
intercept -= coef @ mu
dec[0].weight[j0] = 0
dec[0].weight[torch.tensor(j0)[:, None], torch.tensor(cols)] = coef
dec[0].bias[j0] = intercept + torch.tensor([1., -1.])
dec[2].weight[j1] = 0; dec[2].weight[j1, j0] = torch.tensor([.5, -.5]); dec[2].bias[j1] = 0
dec[4].weight[j2] = 0; dec[4].weight[j2, j1] = 1; dec[4].bias[j2] = 0
report = dict(source=HASH, features=cols, starts=len({s for s, _ in files}),
              validation_starts=sorted(val), goal_trajectories=len(files), samples=len(y),
              active_targets=int(active.sum()), positive_targets=int((y>.055).sum()), selected_epoch=epoch,
              fitted_waist_amplitude=float(max_delta), offline_validation=offline,
              heldout_active_target_rms=rms(y[~train & active]), lanes=[j0, j1, j2], models={})
for tag, ratio in (("soft", .65), ("full", 1.)):
    dec[6].weight[13, j2] = -ratio * max_delta
    delta = dec(x) - before
    filename = HERE / (tag + ".pt")
    checkpoint["actor"] = net.state_dict()
    torch.save(checkpoint, filename)
    report["models"][tag] = dict(sha256=digest(filename),
        heldout_active_error=rms((delta[:, 13]-y)[~train & active]),
        heldout_inactive_error=rms((delta[:, 13]-y)[~train & ~active]),
        other_action_rms=rms(delta[~train][:, [j for j in range(22) if j != 13]]))
dump(HERE / "fit.json", report)
print(json.dumps(report))
