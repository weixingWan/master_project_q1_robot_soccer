"""Retain the live visual signal for striking while supplying search cues to the gait history."""
from pathlib import Path
import torch

here=Path(__file__).resolve().parent
routed=torch.load(here.parent/"native_rl/routed.pt",weights_only=True,map_location="cpu")
steered=torch.load(here/"routed-affine.pt",weights_only=True,map_location="cpu")
# Both sources are the same physical launch-clock Actor, with one input transform between them.
# The compass and goal are legal sensors. No ball truth, layout number or evaluation rows are used.
fit=__import__("json").loads((here/"routed-fit.json").read_text())
offset=torch.zeros(79)
offset[8]=1
offset[6:8]=torch.tensor(fit["intercept"])
for name,lag_weights,direct in [
    ("mixed",torch.full((50,),.5),.5),
    ("memory",torch.linspace(0.,1.,50).clamp(max=.8),0.),
]:
    a={k:v.clone() for k,v in routed["actor"].items()}
    w=a["encoder.0.weight"].view(-1,50,79)
    a["encoder.0.bias"]+=(w*lag_weights[None,:,None]).sum(1)@offset
    sw=steered["actor"]["encoder.0.weight"].view_as(w)
    w.add_((sw-w)*lag_weights[None,:,None])
    for k in ("decoder.0.weight","decoder.0.bias"):
        a[k].lerp_(steered["actor"][k],direct)
    target=here/f"routed-{name}.pt"
    if target.exists():
        prev=torch.load(target,weights_only=True,map_location="cpu")["actor"]
        assert all(torch.equal(v,prev[k]) for k,v in a.items())
    else:
        torch.save(dict(format=routed["format"],actor=a),target)
