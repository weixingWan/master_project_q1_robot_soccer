"""Compose a trained launch Actor with the independently fitted ball-search transform."""
import argparse
import json
from pathlib import Path
import torch
import yaml
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("name")
args=parser.parse_args()
fit=json.loads((here.parent/"steering/routed-fit.json").read_text())
saved=torch.load(here/f"{args.name}.pt",map_location="cpu",weights_only=True)
m=torch.eye(79)
b=torch.zeros(79)
m[8,8]=.5;b[8]=.5
m[6:8,fit["features"]]+=.5*torch.tensor(fit["coefficients"])
b[6:8]=.5*torch.tensor(fit["intercept"])
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
source=VisionPolicy(cfg).eval();source.load_state_dict(saved["actor"])
actor=VisionPolicy(cfg).eval();actor.load_state_dict(saved["actor"])
with torch.no_grad():
    w=actor.encoder[0].weight.view(-1,50,79)
    actor.encoder[0].bias+=w.sum(1)@b
    w.copy_(w@m)
    w=actor.decoder[0].weight[:,:79]
    actor.decoder[0].bias+=w@b
    w.copy_(w@m)
    torch.manual_seed(884)
    h=torch.randn(8,50,79);h[:,:,2]=-1
    err=(actor(h)-source(h@m.T+b)).abs().max().item()
    assert err<.0001,err
torch.save({**saved,"actor":actor.state_dict(),"vision_transform":"50% fitted affine search","compile_error":err},here/f"{args.name}-search.pt")
print(args.name,err)
