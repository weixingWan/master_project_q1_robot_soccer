"""Combine separately trained parameter changes relative to the protected Actor."""
import argparse
from pathlib import Path
import torch
from review import BASE,SHA,digest,dump

p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('sources',nargs='+',help='path@coefficient')
a=p.parse_args();assert digest(BASE)==SHA
torch.set_num_threads(1)
original=torch.load(BASE,map_location='cpu',weights_only=True);state=original['actor']
out={k:v.clone() for k,v in state.items()};touched={};specs=[]
for arg in a.sources:
    path,weight=arg.rsplit('@',1);path=Path(path);weight=float(weight)
    new=torch.load(path,map_location='cpu',weights_only=True)['actor'];assert state.keys()==new.keys()
    keys={}
    for k in state:
        dv=(new[k]-state[k]);mask=dv!=0
        if mask.any():
            previous=touched.setdefault(k,torch.zeros_like(mask));overlap=int((mask&previous).sum());previous|=mask
            if overlap and k not in ('decoder.6.weight','decoder.6.bias'):
                raise ValueError(f'Overlapping internal parameters in {k} require an explicit design')
            # Preserve exact source values on nonoverlapping changes of unit strength.
            if weight==1 and not overlap: out[k][mask]=new[k][mask]
            else:out[k]+=weight*dv
            keys[k]=dict(changed=int(mask.sum()),overlap=overlap)
    specs.append(dict(file=str(path),sha256=digest(path),coefficient=weight,tensors=keys))
a.output.parent.mkdir(exist_ok=True,parents=True);assert not a.output.exists()
torch.save(dict(original,actor=out),a.output)
dump(a.output.with_suffix('.json'),dict(parent=SHA,sha256=digest(a.output),sources=specs))
