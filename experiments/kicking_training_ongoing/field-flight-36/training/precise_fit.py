"""Choose flight interpolation on withheld training draws with native counterfactual shots."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys
import numpy as np
import torch
from train import D,BASE,Bridge,read,dump,model,run_episode,prev,starts,stats
from shots import catalogue
from precise_policy import predictions,PrecisePolicy
def unpack(r):
    gx,gy,c,s=r['obs'];rot=np.array([[c,-s],[s,c]])
    yaw=np.arctan2(gy,gx);goal=rot@[gx,gy]
    ok=bool(r['cause']!='fall' and r['flight'] and r['flight'][-1][0]>.8)
    local=np.zeros(4)
    if ok:
        z=np.array(r['flight'][-4:]);xy=z[-1,1:3];vel=z[:,3:].mean(0)
        robot=np.array([7.,0.])-goal
        local=np.r_[(xy-robot)@rot,vel@rot]
    return [yaw,*local,float(ok),float(r['bouts']>1),float(np.arctan2(goal[1],goal[0])),r['seed']]

def provisional(r):
    if not r['flight'] or r['cause']=='fall' or r['bouts']!=1 or r['speed'] is None or r['speed']<.20:return 0.,-1.
    y=abs(r['projected_y'])
    return float(y<1.20),np.clip(1.-y/1.30,-1.,1.)

def fit(name,near):
    base=torch.load(D/'close-physical.pt',map_location='cpu',weights_only=True)
    groups=defaultdict(dict);full=defaultdict(list)
    for folder in ['shot-fit','shot-dense']:
        for f in sorted((D/folder).glob('*/*.json')):
            r=read(f);i=r['id']
            if near and r['layout'] not in (4,5):continue
            full[i].append(unpack(r));groups[r['seed']][i]=r
    arrays={i:np.array(rows) for i,rows in full.items() if len(rows)>=8}
    cfgs=list(product((.42,1.15,2.6),(.035,.40),(.14,.54),(0.,.85)))
    all_seeds=sorted(groups)
    # Deterministic spaced sample within both training designs, including each field sector.
    seeds=all_seeds if near else all_seeds[::2]
    fig=[]
    for cfg in cfgs:
        score=margin=oracle=0.;n=0
        for seed in seeds:
            records=groups[seed];opts=[i for i in records if i in arrays]
            if len(opts)<2:continue
            o=np.zeros(79);o[9:13]=records[opts[0]]['obs']
            chosen=max(opts,key=lambda i:predictions(o,arrays[i],cfg,seed))
            goal,m=provisional(records[chosen]);score+=goal;margin+=m
            oracle+=max(provisional(records[i])[0] for i in opts);n+=1
        fig.append((score,margin,n,cfg,oracle))
    best=max(fig);_,_,n,cfg,_=best
    base.update(flight={str(i):a.tolist() for i,a in arrays.items()},parameters=cfg)
    dest=D/(name+'.pt');torch.save(base,dest)
    dump(D/(name+'-fit.json'),dict(seeds=len(groups),trials=sum(map(len,full.values())),curves=len(arrays),chosen=cfg,
         held_seed_estimate=[float(v) for v in (best[0],best[1],best[2],best[4])],grid=fig))
    print(name,len(arrays),best,flush=True)

def check(name,panel):
    prev.prior.PANELS.update({'precise-near':(26_850_000,[4,5]*20,'train'),
        'precise-general':(26_880_000,[i%24 for i in range(72)],'train')})
    pack=torch.load(D/(name+'.pt'),weights_only=True,map_location='cpu');c=PrecisePolicy(pack)
    p,_=model(BASE);p.policy=Bridge(c);out=D/panel/name;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for l,st in starts(panel):
        f=out/(str(st['seed'])+'.json')
        if not f.exists():
            r=run_episode(p,c,l,st);dump(f,dict(r,chosen=c.selected_id))
        rows.append(read(f))
    dump(out/'summary.json',stats(rows));print(panel,stats(rows),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='fit':fit(sys.argv[2],sys.argv[3]=='near')
    else:check(sys.argv[1],sys.argv[2])
