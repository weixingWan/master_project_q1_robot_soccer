"""Combine independently learned waist feedback with the exact seven delayed launch clocks."""
import argparse
from pathlib import Path
import torch
from copy import deepcopy
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import INCUMBENT,digest,HASH
parser=argparse.ArgumentParser()
parser.add_argument("clock",type=Path)
parser.add_argument("waist",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
assert digest(INCUMBENT)==HASH
def read(p):return torch.load(p,map_location="cpu",weights_only=True)
torch.set_num_threads(1)
base=read(INCUMBENT)["actor"];source=read(args.clock);waist=read(args.waist)["actor"]
for k in base:
    if k in ("decoder.6.weight","decoder.6.bias"):
        assert torch.equal(base[k],source["actor"][k])
        assert all(torch.equal(base[k][i],waist[k][i]) for i in range(22) if i!=13)
        source["actor"][k][13]=waist[k][13]
    else:assert torch.equal(base[k],waist[k])
torch.save(source,args.output)
