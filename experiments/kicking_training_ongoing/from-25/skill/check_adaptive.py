"""Paired follow-on for the conditional clock trained solely on the 12 training starts."""
import json
import torch
from panels import HERE,atomic,evaluate
torch.set_num_threads(1)
result={"name":"adaptive-release","fitted_from":"train/incumbent and train/slow-release",
        "fresh_start_rule":"More verified goals, with at most two additional falls, to advance"}
for panel in ("focus","all"):
    old=evaluate("incumbent",panel);new=evaluate("adaptive-release",panel)
    result[panel]={"incumbent":old,"adaptive-release":new}
    if new["goals"]<=old["goals"] or new["falls"]>old["falls"]+2:
        result["conclusion"]="Did not pass "+panel
        break
else:result["conclusion"]="Passed both paired native panels"
atomic(HERE/"adaptive-decision.json",result)
