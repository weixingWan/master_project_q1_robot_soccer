"""Learn which complete scored motions keep their launch under fresh physical starts."""
import argparse
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from train import D,C,BASE,Bridge,model,read,dump,prev,starts
from motion_policy import MotionPolicy
from evaluate_q1 import fixed_cases,place_case
prev.prior.PANELS.update({'shot-fit':(26_400_000,list(range(24))*12,'train'),
                          'shot-develop':(26_440_000,list(range(24))*3,'train')})

def catalogue():
    bank=os.environ.get('Q1_MOTION_BANK','broad')
    pack=torch.load(D/(bank+'.pt'),weights_only=True,map_location='cpu')
    src=read(D/(bank+'-fit.json'))['sources'];assert len(src)==len(pack['motions'])
    rows=[]
    for i,path in enumerate(src):
        r=read(Path(path).with_suffix('.json'))
        l=r.get('layout',r.get('base_case_index'))
        first=r.get('first_touch_s',r.get('first_touch_time_s'))
        if first is None:
            with np.load(path) as z:first=.002*np.flatnonzero(z['foot_ball_contact'].ravel())[0]
        rows.append(dict(id=i,layout=l,first=float(first),start=pack['features'][i],source=path))
    return pack,rows

def init():
    global p,c,rows,feet,ball
    torch.set_num_threads(1)
    pack,rows=catalogue()
    p,_=model(BASE);c=MotionPolicy(pack);p.policy=Bridge(c)
    ids={p.model.body(n).id for n in p.cfg['asset']['foot_names']}
    feet=np.isin(p.model.geom_bodyid,list(ids))&(p.model.geom_contype!=0)
    ball=p.model.geom('soccer_ball').id

def shot(args):
    phase,layout,st,idx=args
    f=D/phase/str(idx)/f"{st['seed']}.json"
    if f.exists():return
    record=rows[idx];timestep=p.model.opt.timestep
    c.reset(0)
    c.select=lambda o:c.data[idx]
    place_case(p,dict(fixed_cases()[layout],**st))
    first=None;last=None;bouts=0;reason=None;samples=[];inputs=[];xy0=None
    limit=record['first']+1.90
    def capture(o,h,a):
        if not inputs:inputs.extend(float(x) for x in o[9:13])
    while p.physics_steps*timestep<limit:
        reason=p.step(auto_reset=False,on_control=capture)
        if reason:break
        k=p.physics_steps
        if p.data.ncon:
            pairs=p.data.contact.geom
            idxs=np.flatnonzero((pairs[:,0]==ball)|(pairs[:,1]==ball))
            if any(feet[pairs[i,1] if pairs[i,0]==ball else pairs[i,0]] and p.data.contact.dist[i]<=0 for i in idxs):
                if last is None or (k-last)*timestep>=.1:bouts+=1
                if first is None:first=k;xy0=p.data.qpos[p.ball_addr:p.ball_addr+2].copy()
                last=k
        if first is not None and k%30==0:
            pos=p.data.qpos[p.ball_addr:p.ball_addr+2];v=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]
            samples.append([(k-first)*timestep,*map(float,pos),*map(float,v)])
            if (k-first)*timestep>1.15:break
    if first is not None and len(samples)>=2:
        arr=np.array(samples);lasts=arr[-4:];vx,vy=lasts[:,3:].mean(0);x,y=lasts[-1,1:3]
        remaining=7.-x
        projected=y+remaining*vy/max(vx,.01)
        speed=float(np.hypot(vx,vy))
        displacement=float(np.linalg.norm(lasts[-1,1:3]-xy0))
        # Once the ball is rolling, the late velocity predicts its line at the mouth.
        # This is a training estimate; certification uses the course's full simulation.
        margin=np.clip((1.30-abs(projected))/.60,-2.,1.)
        forward=np.clip((vx-.55)/.55,-1.,1.)
        merit=.25+.4*margin+.28*forward+.12*np.clip(displacement,0,1)-.25*(bouts>1)
    else:projected=speed=displacement=None;merit=-1.
    if reason=='fall':merit-=.8
    dump(f,dict(seed=st['seed'],layout=layout,id=record['id'],obs=inputs,first_s=None if first is None else first*timestep,
        bouts=bouts,cause=reason,projected_y=projected,speed=speed,displacement=displacement,merit=float(merit),flight=samples))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=1);ap.add_argument('--repeats',type=int,default=4)
    ap.add_argument('--region',choices=['near','other','all'],default='all')
    args=ap.parse_args()
    init()
    phase='shot-fit';cases=starts(phase)[:args.repeats*24]
    jobs=[]
    for l,st in cases:
        if (args.region=='near' and l not in (4,5)) or (args.region=='other' and l in (4,5)):continue
        for r in rows:
            if r['layout']//2!=l//2:continue
            f=D/phase/str(r['id']);f.mkdir(parents=True,exist_ok=True)
            if not (f/f"{st['seed']}.json").is_file():jobs.append((phase,l,st,r['id']))
    if args.workers==1:
        for i,job in enumerate(jobs,1):
            shot(job)
            if i%50==0:print(i,len(jobs),flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
            for i,_ in enumerate(pool.map(shot,jobs,chunksize=8),1):
                if i%50==0:print(i,len(jobs),flush=True)
if __name__=='__main__':main()
