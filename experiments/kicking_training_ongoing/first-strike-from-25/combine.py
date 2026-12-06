"""Apply two trained changes to the same immutable parent, preserving disjoint weights exactly."""
import argparse
from pathlib import Path
import torch
from evaluate import START,H,digest,dump,read

def combine(out,pieces):
    torch.set_num_threads(1);assert digest(START)==H
    saved=torch.load(START,weights_only=True,map_location='cpu');par=saved['actor'];result={k:v.clone() for k,v in par.items()}
    seen={};specs=[]
    for source,gain in pieces:
        actor=torch.load(source,weights_only=True,map_location='cpu')['actor'];changes={}
        for k,old in par.items():
            mask=actor[k]!=old
            if not mask.any():continue
            last=seen.get(k,torch.zeros_like(mask));overlap=int((last&mask).sum());seen[k]=last|mask
            if overlap and not k.startswith('decoder.6.'):raise RuntimeError(f'Incompatible overlapping internal representation: {k}')
            if gain==1 and not overlap:result[k][mask]=actor[k][mask]
            else:result[k].add_(actor[k]-old,alpha=gain)
            changes[k]=[int(mask.sum()),overlap]
        specs.append(dict(path=str(source),sha256=digest(source),gain=gain,changes=changes))
    if out.exists():
        info=read(out.with_suffix('.json'));assert info['sources']==specs and info['sha256']==digest(out);return
    out.parent.mkdir(exist_ok=True,parents=True);torch.save(dict(saved,actor=result),out)
    dump(out.with_suffix('.json'),dict(parent=H,sources=specs,sha256=digest(out)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('parts',nargs='+');a=p.parse_args()
    combine(a.out,[(Path(s.rsplit('@',1)[0]),float(s.rsplit('@',1)[1])) for s in a.parts])
