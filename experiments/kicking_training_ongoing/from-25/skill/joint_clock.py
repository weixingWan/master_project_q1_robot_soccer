"""Correct the 25-goal Actor's trained heading-conditioned release using past command history."""
import json
import numpy as np
import torch
from panels import HERE,STUDY,atomic
torch.set_num_threads(1)
r=json.loads((HERE/"joint-clock-audit.json").read_text());u=np.array(json.loads((HERE/"action-clock-audit.json").read_text())["direction"])
gate=json.loads((HERE/"adaptive-fit.json").read_text())
ck=torch.load(HERE/"adaptive-release.pt",map_location="cpu",weights_only=True)
W=ck["actor"]["encoder.0.weight"].view(-1,50,79)
ids=json.loads((STUDY/"native_rl/routed.json").read_text())["lanes"][0]+gate["surplus_units"]
for i in ids:
    hit=(W[i,:,2]<-1e5).nonzero().flatten();assert len(hit)==1
    lag=int(hit[0])+r["previous_command_lag_offset"]
    W[i,lag,57:79]=-r["previous_command_strength"]*torch.tensor(u,dtype=W.dtype)
# Check the direction on actual training recoveries and separately diagnose unseen incumbent
# traces, which are never used to fit coefficients or select different command directions.
bags={"corrective_training":[(p,"observations") for p in (HERE/"recovered-training").glob("*.npz")],
      "incumbent_traces":[(p,"observations") for p in (HERE.parent/"contact/episodes").glob("*.npz")]}
diagnostics={}
for name,items in bags.items():
    regular=[];reset=[];gravity=[];corrected=[];total=0
    for p,field in items:
        with np.load(p) as z:o=z[field]
        c=o[:,57:]@u;g=-(2**20)*(1+o[:,2]);reset.append(c[0]);regular.append(c[1:]);total+=len(c)-50
        gravity.extend(np.flatnonzero(np.exp(np.minimum(0.,g[50:]))>.01))
        corrected.extend(np.flatnonzero(np.exp(np.minimum(0.,g[50:]-r["previous_command_strength"]*c[50:]))>.01))
    a=np.concatenate(regular)
    diagnostics[name]=dict(episodes=len(items),mature_frames=total,all_reset_zero=bool(not np.any(reset)),
                 nonreset_signed_command_min=float(a.min()),gravity_mature_classified_reset=len(gravity),
                 joint_mature_classified_reset=len(corrected))
assert all(v["all_reset_zero"] for v in diagnostics.values())
torch.save(ck,HERE/"joint-clock.pt")
atomic(HERE/"joint-clock-fit.json",dict(parent="adaptive-release.pt",initial_baseline="25/40",corrected_lanes=ids,
    teacher_hash_training_goals=370,holdout=diagnostics,selection="One matched 24-layout hash-training panel. Advance if 0.8 m scores increase, total goals do not decrease and falls rise by at most two.",panel_start=4940000))
print(diagnostics)
