"""Freeze one deployment-compatible training winner before evaluating on fresh starts."""
import json
import torch
from panels import HERE,atomic,evaluate

names=["fast-release","slow-release","camera-denoise","camera-history","sight-release","sight-brake"]
rule={"training":12,"focus":18,"all":24,"candidates":names,
      "rank":["goals","fewer falls","effective kicks","name"],
      "all_layouts_requirement":"Strictly more verified goals on the 18 fresh focused starts and at most two additional falls."}
if __name__=="__main__":
    import sys
    atomic(HERE/"rule.json",rule)
    if "--run" not in sys.argv:raise SystemExit
    torch.set_num_threads(1)
    table={name:json.loads((HERE/"train"/name/"summary.json").read_text()) for name in names+["incumbent"]}
    choice=min(names,key=lambda n:(-table[n]["goals"],table[n]["falls"],-table[n]["effective"],n))
    summary={"train":table,"selected":choice}
    atomic(HERE/"frozen-choice.json",summary)
    for panel in ("focus","all"):
        old=evaluate("incumbent",panel)
        new=evaluate(choice,panel)
        summary[panel]={"incumbent":old,choice:new}
        if new["goals"]<=old["goals"] or new["falls"]>old["falls"]+2:
            summary["conclusion"]="Did not pass "+panel
            break
    else:
        summary["conclusion"]="Passed both focused and all-layout native panels"
    atomic(HERE/"decision.json",summary)
