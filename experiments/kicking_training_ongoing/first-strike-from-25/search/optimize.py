"""Native policy search over three motor-feedback timescales in the student decoder."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
import yaml
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern,WhiteKernel
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from evaluate import START,H,prior,episode,counts,digest,dump,read,starts
from q1_soccer.play import StudentPlayback
from expert.runtime import ROOT as EXPERT

# Units are seconds. Only the mapping from the actual proprioceptive observation
# to the student's motor activations changes. Encoded camera history is identical.
unit=np.array([.010,.012,.016])
initial={'unchanged':[0,0,0],'sag-forward':[1,0,0],'sag-back':[-1,0,0],'turn-forward':[0,1,0],'turn-back':[0,-1,0],
         'tilt-forward':[0,0,1],'tilt-back':[0,0,-1],'swing-support':[1,-1,1],'slow-support':[-1,1,1]}
layouts=[0,3,4,6,9,10,11,12,14,16,18,23]
prior.PANELS['search-fit']=(18_410_000,layouts,'train')
prior.PANELS['search-check']=(18_430_000,list(range(24))+[4,6,10,11,14,23],'train')

def checkpoint(tag,params):
    if tag=='unchanged':return START
    out=D/(tag+'.pt')
    if out.exists():return out
    assert digest(START)==H
    payload=torch.load(START,map_location='cpu',weights_only=True)
    W=payload['actor']['decoder.0.weight'];raw=W.clone()
    cfg=yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())['normalization']
    sag,turn,tilt=unit*np.array(params)
    for j in range(14):
        horizon=sag if j%6 in [0,3,4] and j<12 else turn
        W[:,35+j]+=float(horizon*cfg['dof_pos']/cfg['dof_vel'])*raw[:,13+j]
    # Near upright, the derivative of projected gravity is (+yaw-free pitch rate, -roll rate).
    W[:,4]+=float(tilt*cfg['gravity']/cfg['ang_vel'])*raw[:,0]
    W[:,3]-=float(tilt*cfg['gravity']/cfg['ang_vel'])*raw[:,1]
    torch.save(payload,out)
    return out
def run(panel,tag,params):
    path=checkpoint(tag,params);d=D/panel/tag;d.mkdir(exist_ok=True,parents=True)
    ident=dict(sha256=digest(path),params_s=(unit*params).tolist(),parent=H)
    if (d/'identity.json').exists():assert read(d/'identity.json')==ident
    else:dump(d/'identity.json',ident)
    pairs=starts(panel);p=None
    for l,st in pairs:
        f=d/(str(st['seed'])+'.json')
        if not f.exists():
            if p is None:p=StudentPlayback(path,reset_mode='default').player
            dump(f,episode(p,l,st))
    rs=[read(d/(str(st['seed'])+'.json')) for _,st in pairs];s=counts(rs);dump(d/'summary.json',s)
    print(panel,tag,s['first'],s['goals'],s['falls'],flush=True);return s
def utility(s):
    return (s['first']+.30*s['goals']-.32*s['post_falls']+.08*s['on_target'])/s['n']
def refine():
    names=list(initial);ys=[utility(read(D/'search-fit'/n/'summary.json')) for n in names]
    X=np.array(list(initial.values()))
    gp=GaussianProcessRegressor(kernel=Matern(length_scale=.9,nu=1.5)+WhiteKernel(.025),alpha=.025,optimizer=None,normalize_y=True).fit(X,ys)
    rng=np.random.default_rng(183182);grid=rng.uniform(-1.35,1.35,(1100,3))
    grid=grid[np.min(np.linalg.norm(grid[:,None,:]-X[None,:,:],axis=-1),axis=1)>.32]
    mean,std=gp.predict(grid,return_std=True);new={}
    for i in np.argsort(-(mean+.12*std)):
        x=grid[i]
        if all(np.linalg.norm(np.array(y)-x)>.65 for y in new.values()):new['learned-'+str(len(new))]=x.tolist()
        if len(new)==3:break
    dump(D/'refinements.json',new);return new
def shortlist():
    arms=dict(initial,**read(D/'refinements.json'))
    ranked=sorted((k for k in arms if k!='unchanged'),key=lambda k:-utility(read(D/'search-fit'/k/'summary.json')))
    top=ranked[:3];dump(D/'shortlist.json',{k:arms[k] for k in ['unchanged',*top]})
def main():
    torch.set_num_threads(1);mode=sys.argv[1]
    if mode=='refine':refine();return
    if mode=='shortlist':shortlist();return
    arms,panel=(initial,'search-fit') if mode=='initial' else (read(D/'refinements.json'),'search-fit') if mode=='learned' else (read(D/'shortlist.json'),'search-check')
    index=int(sys.argv[2]);parts=int(sys.argv[3])
    for k,params in list(arms.items())[index::parts]:run(panel,k,params)
if __name__=='__main__':main()
