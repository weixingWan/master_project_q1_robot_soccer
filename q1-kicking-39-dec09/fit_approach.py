"""Fit correction choices on new starts where the baseline selects motion 54."""
import json
from collections import defaultdict
from pathlib import Path
import torch
from approach_student import OPTIONS
from refined_student import start_features

def reward(row):
    return row["goal"] + .20*row["progress"] - .10*(row["fall"] and row["touch"] is None)

pairs=defaultdict(dict)
for line in Path("train.jsonl").read_text().splitlines():
    row=json.loads(line)
    pairs[row["seed"]][row["mode"]]=row
assert len(pairs)==14
features,gains=[],[]
for mode in pairs.values():
    assert set(mode)=={"fitted",*OPTIONS}
    base=mode["fitted"]
    features.append(start_features(base["obs"]).tolist())
    gains.append([reward(mode[k])-reward(base) for k in OPTIONS])
pack=torch.load("phase.pt",map_location="cpu",weights_only=True)
pack["approach_replacement"]=dict(features=features,gains=gains,options=list(OPTIONS))
torch.save(pack,"approach.pt")
