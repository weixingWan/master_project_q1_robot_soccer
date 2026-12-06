"""Redistribute the existing seven gravity taps using the native-trained goal-direction fit."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from review import HASH, INCUMBENT, digest, dump

torch.set_num_threads(1)
old = INCUMBENT.parents[1]
lanes, clockrow = json.loads((old / "native_rl/routed.json").read_text())["lanes"][:2]
direction = json.loads((HERE.parent / "skill/adaptive-fit.json").read_text())
weights = torch.tensor(direction["gate_coefficients"])
center = direction["gate_intercept"] + .90
assert digest(INCUMBENT) == HASH
base = torch.load(INCUMBENT, map_location="cpu", weights_only=True)
cfg = yaml.safe_load((EXPERT / "configs/Q1.yaml").read_text())
orig = VisionPolicy(cfg).eval().requires_grad_(False)
orig.load_state_dict(base["actor"])
for i, cut in enumerate(lanes, 1):
    assert orig.encoder[0].weight[cut].nonzero().flatten().tolist() == [4*i*79+2]
    assert orig.encoder[2].weight[:, cut].nonzero().flatten().tolist() == [clockrow]
assert orig.encoder[2].weight[clockrow].nonzero().flatten().sort().values.tolist() == sorted(lanes)

# Use complete legal history windows and cover all four distances in the numerical audit.
episodes = json.loads((old / "training-goals.json").read_text())["trajectories"][::4]
parts = []
for item in episodes:
    with np.load(old / item["trajectory"]) as ep:
        obs, initial = ep["observations"], ep["initial_history"]
    t = np.unique(np.r_[np.arange(min(len(obs), 50)), np.linspace(55, len(obs)-1, 45, dtype=int)])
    h = np.stack([observation_history(obs, int(i), initial) for i in t])
    parts.append((torch.from_numpy(h).float(), torch.from_numpy(t)))
hist, times = [torch.cat(v) for v in zip(*parts)]
with torch.no_grad():
    target = orig(hist)
    old_first = orig.encoder[:2](hist.flatten(1))[:,lanes]
    original_clock = orig.encoder[:4](hist.flatten(1))[:,clockrow]
report = dict(source=HASH, source_file=str(INCUMBENT), clock_inputs=lanes, clock_output=clockrow,
              sensor_coefficients=weights.tolist(), sensor_intercept=center, sole_clock_inputs_verified=True,
              audit_trajectories=len(episodes), audited_windows=len(times), candidates={})
for tag, extension, amplitude in (("weak", 1., .35), ("strong", 1., .72),
        ("stretch-weak", 1.35, .35), ("stretch-strong", 1.35, .72)):
    net = VisionPolicy(cfg).eval().requires_grad_(False)
    net.load_state_dict(base["actor"])
    first, second = net.encoder[0], net.encoder[2]
    lags = [4,8,12,16] + [round(t*extension) for t in (20,24,28)]
    for k, sign in ((0,-1), (1,-1), (2,-1), (4,1), (5,1), (6,1)):
        lane = lanes[k]
        lag = (k+1)*4
        gravity_weight = first.weight[lane,lag*79+2].clone()
        first.weight[lane,lag*79+2] = 0
        first.weight[lane,lags[k]*79+2] = gravity_weight
        # At reset the two taps receive equal and opposite offsets. After a tap
        # saturates, its value is -1 independent of the sensed goal direction.
        first.weight[lane,9:11] = sign * 8*amplitude*weights
        first.bias[lane] += 7 + sign*8*amplitude*center
        old_w = second.weight[clockrow,lane].clone()
        second.weight[clockrow,lane] = old_w/8
        second.bias[clockrow] += old_w/8-old_w
    with torch.no_grad():
        cur = net(hist)
        new_first = net.encoder[:2](hist.flatten(1))[:,lanes]
        new_clock = net.encoder[:4](hist.flatten(1))[:,clockrow]
        saturated = old_first.eq(-1).all(1) & new_first.eq(-1).all(1)
        diff = cur-target
        late = times >= 55
        flat = diff[saturated]
        err = dict(saturated_windows=int(saturated.sum()), saturated_action_max_abs=float(flat.abs().max()),
                   saturated_action_rms=float(flat.square().mean().sqrt()),
                   late_fraction_saturated=float((late & saturated).sum()/late.sum()),
                   active_launch_clock_rms=float((new_clock-original_clock)[times<50].square().mean().sqrt()))
        assert err["saturated_action_max_abs"] < .0001
        original = orig.state_dict()
        changed = {key: int((v != original[key]).sum()) for key,v in net.state_dict().items()
                   if not torch.equal(v,original[key])}
        assert set(changed) == {"encoder.0.weight","encoder.0.bias","encoder.2.weight","encoder.2.bias"}
        dest = HERE/(tag+".pt")
        torch.save({**base, "actor":net.state_dict()}, dest)
        report["candidates"][tag] = dict(sha256=digest(dest), lags=lags, amplitude=amplitude, audit=err,
                                         changed_parameters=changed)
dump(HERE/"build.json", report)
print(json.dumps(report["candidates"]))
