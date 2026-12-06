"""Choose a learned kick by its native rolling direction, approach range and contact reliability."""
from pathlib import Path
import numpy as np
import torch
from flight_policy import FlightPolicy,body_rotation

def predictions(o,rows,cfg,skip=None):
    yaw=np.arctan2(o[10],o[9]);world=body_rotation(o)
    line=world@o[9:11]
    az=np.arctan2(line[1],line[0])
    diff=np.arctan2(np.sin(rows[:,0]-yaw),np.cos(rows[:,0]-yaw))
    hd=rows[:,7]-az
    keep=np.ones(len(rows),dtype=bool) if skip is None else rows[:,8]!=skip
    if not keep.any() or np.min(abs(diff[keep]))>.26:return -10.
    band,across,risk,linear=cfg
    w=np.exp(-.5*(diff/np.deg2rad(band))**2)
    w*=across+(1-across)*np.exp(-.5*(hd/np.deg2rad(2.))**2)
    w*=keep
    if w.sum()<1e-8:return -10.
    w/=w.sum()
    delta=(o[9:11]-rows[:,1:3])@world.T
    vel=rows[:,3:5]@world.T
    dx,dy=delta.T;vx,vy=vel.T
    y=np.clip(-dy+dx*vy/np.maximum(vx,.03),-6,6)
    if linear:
        valid=w*((rows[:,5]>0)&(vx>.12))
        if valid.sum()>.05:
            valid/=valid.sum()
            a=diff-valid@diff
            slope=(valid*a)@(y-valid@y)/((valid*a)@a+np.deg2rad(.28)**2)
            y=y-linear*slope*diff
    # Treat forward velocity above the required rolling speed as sufficient.
    # Reliability and goal-mouth clearance dominate small speed differences.
    req=np.maximum(.17,dx/36.)
    power=np.clip((vx-req)/.13,-1,1)
    clearance=np.clip((1.30-np.abs(y))/.95,-1,1)
    q=np.where(rows[:,5]>0,.80*clearance+.20*power-.26*rows[:,6],-1.)
    mu=w@q
    variance=w@((q-mu)**2)
    return mu-risk*np.sqrt(variance)-.02*np.min(abs(diff[keep]))/np.deg2rad(band)

class PrecisePolicy(FlightPolicy):
    def __init__(self,pack):
        super().__init__(pack)
        self.parameters=pack['parameters']
        self.all_candidates=list(self.library)

    def select(self,o):
        world=body_rotation(o)
        distance=world@o[9:11]
        d2=((self.expertise-distance)**2).sum(1)
        w=np.exp(-.5*(d2-d2.min())/.12**2);observed=(w@self.meters)/w.sum()
        best=-10.;choice=None
        for i in self.all_candidates:
            if abs(self.primitive_range[i]-observed)>.18:continue
            v=predictions(o,self.library[i],self.parameters)
            if v>best:best,choice=v,i
        self.selected_id=choice
        if choice is None:return None
        return self.data[choice]

def load(checkpoint:Path,device='cpu'):
    return PrecisePolicy(torch.load(checkpoint,map_location='cpu',weights_only=True))
