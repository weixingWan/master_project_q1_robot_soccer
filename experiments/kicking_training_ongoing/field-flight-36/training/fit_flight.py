"""Fit the local flight of each motion from real training rollouts, then check complete goals."""
from pathlib import Path
import sys
import numpy as np
import torch
from shots import catalogue
from train import D,BASE,Bridge,read,dump,model,run_episode,prev,starts,stats
from flight_policy import FlightPolicy
def fit(dest,minimum):
    pack,sources=catalogue();ex=[];meters=[]
    for r in sources:
        cx,sy,n,c,s=r['start'];ex.append([n*(cx*c-sy*s),n*(cx*s+sy*c)])
        m=read(Path(r['source']).with_suffix('.json'))
        d=m.get('initial_conditions',{});dist=d.get('base_case',d).get('distance')
        if dist is None:dist=m.get('distance')
        # Supervised range label on training records only.
        if dist is None:dist=(.4,.8,1.5,3.)[r['layout']//6]
        meters.append(float(dist))
    library={};n=0
    for f in sorted((D/'shot-fit').glob('*/*.json')):
        r=read(f);i=r['id'];gx,gy,c,s=r['obs']
        yaw=np.arctan2(gy,gx);rot=np.array([[c,-s],[s,c]])
        ok=r['cause']!='fall' and r['flight'] and r['flight'][-1][0]>.8
        local=np.zeros(4)
        if ok:
            z=np.asarray(r['flight'][-4:]);pos=z[-1,1:3];v=z[:,3:].mean(0)
            world_robot=np.array([7.,0.])-rot@np.array([gx,gy])
            local=np.r_[(pos-world_robot)@rot,v@rot]
        library.setdefault(str(i),[]).append([float(yaw),*local.tolist(),float(bool(ok)),float(r['bouts']>1)])
        n+=1
    library={i:rows for i,rows in library.items() if len(rows)>=minimum}
    if not library:raise ValueError('No completed motion curves')
    pack.update(flight=library,context_examples=ex,context_ranges=meters,primitive_range=meters,band_deg=1.4,risk=.18)
    torch.save(pack,D/(dest+'.pt'))
    dump(D/(dest+'-fit.json'),dict(curves=len(library),trials=n,eligible_minimum=minimum,
         per_motion={i:len(rows) for i,rows in library.items()}))
def check(name,panel,band,risk):
    prev.prior.PANELS.update({'flight-near':(26_510_000,[4,5]*16,'train'),
        'flight-general':(26_540_000,list(range(24))*3,'train'),
        'flight-independent':(26_570_000,[i%24 for i in range(40)]+[4,5]*8,'train')})
    pack=torch.load(D/(name+'.pt'),weights_only=True,map_location='cpu');pack.update(band_deg=band,risk=risk)
    c=FlightPolicy(pack);p,_=model(BASE);p.policy=Bridge(c)
    out=D/panel/(name+'-'+str(band)+'-'+str(risk));out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for l,s in starts(panel):
        f=out/(str(s['seed'])+'.json')
        if not f.exists():
            r=run_episode(p,c,l,s)
            dump(f,dict(r,chosen=c.selected_id))
        rows.append(read(f))
    groups={k:stats(rr) for k,rr in [('all',rows),('target',[r for r in rows if r['layout'] in (4,5)])] if rr}
    dump(out/'summary.json',groups);print(panel,name,groups['all'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
    else:check(sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]))
