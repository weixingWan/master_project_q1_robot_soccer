"""Alter only the elapsed-launch detector's legal proprioceptive sample times."""
import json
import torch
from panels import BASE,HERE,STUDY

ck=torch.load(BASE,weights_only=True,map_location="cpu")
ids=json.loads((STUDY/"native_rl/routed.json").read_text())["lanes"][0]
for name,factor in [("fast-release",.58),("slow-release",1.55)]:
    saved={**ck,"actor":{key:w.clone() for key,w in ck["actor"].items()}}
    w=saved["actor"]["encoder.0.weight"].view(-1,50,79)
    lags=[]
    for neuron in ids:
        lag,channel=torch.nonzero(w[neuron]).flatten().tolist()
        assert channel==2
        new=round(lag*factor)
        value=w[neuron,lag,channel].clone()
        w[neuron,lag,channel]=0.
        w[neuron,new,channel]=value
        lags.append(new)
    torch.save(saved,HERE/(name+".pt"))
    print(name,lags)
