"""Couple the incumbent's pre-existing launch clock to recent legal visibility flags."""
import json
import torch
from panels import BASE,HERE,STUDY

ck=torch.load(BASE,map_location="cpu",weights_only=True)
ids=json.loads((STUDY/"native_rl/routed.json").read_text())["lanes"][0]
for name,factor,gain in (("sight-release",1.42,-1.15),("sight-brake",.82,.38)):
    saved={**ck,"actor":{key:w.clone() for key,w in ck["actor"].items()}}
    w=saved["actor"]["encoder.0.weight"].view(-1,50,79)
    for neuron in ids:
        lag,channel=torch.nonzero(w[neuron]).flatten().tolist()
        assert channel==2
        value=w[neuron,lag,channel].clone()
        w[neuron,lag,channel]=0.
        w[neuron,round(lag*factor),channel]=value
        w[neuron,[0,2,4],8]=gain/3
    # Once upright resets have cleared these frames the ELUs return to their saturated value.
    torch.save(saved,HERE/(name+".pt"))
