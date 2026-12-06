"""Matched native curriculum. Reuse identical baseline episodes only when no motor transition is selected."""
import sys
from pathlib import Path
import numpy as np
import torch
from panel import D,s
from student_policy import load
def evaluate(name,models):
    pairs=s.starts(name);root=D/'runs'/name
    ckpaths={n:D/(n+'.pt') for n in models}
    if name=='demonstrate':
        root=D/'runs/demonstrate'
        valid=[(l,st) for l,st in pairs if l in (4,5)][:6]+[(l,st) for l,st in pairs if l not in (4,5)][:6]
    else:valid=pairs
    for n in ['parent']+models:
        p=c=None
        dr=root/n;dr.mkdir(exist_ok=True,parents=True);rows=[];checked=0;reuse=0
        for l,st in valid:
            seed=st['seed'];f=dr/f'{seed}.json'
            if not f.exists():
                if p is None:p,c=s.model(s.BASE if n=='parent' else ckpaths[n])
                base=root/'parent'/f'{seed}.json';obsfile=base.with_suffix('.npy')
                if n!='parent':
                    if obsfile.exists():o=np.load(obsfile)
                    else:
                        with np.load(base.with_suffix('.npz')) as ep:o=ep['observations'][0]
                    use=c.choose(o)
                    if name=='demonstrate' and not use and checked>0:
                        # choose() is latched on the first observed control. No switch throughout means identical parent actions.
                        r=s.read(base);reuse+=1
                    else:
                        r=s.run_episode(p,c,l,st)
                        if not use:
                            assert r==s.read(base) or s.read(base)==__import__('json').loads(__import__('json').dumps(r)),('unselected mismatch',seed,n)
                            checked+=1
                        else:assert c.use
                else:
                    initial=[]
                    def peek(o,h,a):
                        if not initial:initial.append(o.copy())
                    r=s.run_episode(p,c,l,st,peek);np.save(obsfile,initial[0])
                s.dump(f,r)
                print(name,n,seed,l,r['verified_success'],r['first_strike'],r['upright_extra_2s'],flush=True)
            rows.append(s.read(f))
        group={t:s.stats([r for r in rows if filt(r)]) for t,filt in [('all',lambda r:True),('target',lambda r:r['layout'] in (4,5)),('other',lambda r:r['layout'] not in (4,5)),('next',lambda r:r['layout'] in (10,11))] if any(filt(r) for r in rows)}
        # Keep the full 24-start demonstration baseline distinct from this matched subset.
        s.dump(dr/('matched-short.json' if name=='demonstrate' else 'summary.json'),group)
        print(name,n,'summary',[(t,v['goals'],v['upright_first'],v['falls']) for t,v in group.items()],'identical branches',checked,reuse,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);evaluate(sys.argv[1],sys.argv[2:])
