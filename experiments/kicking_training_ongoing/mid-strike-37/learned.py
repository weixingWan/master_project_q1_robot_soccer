"""Portable specialist using observed initial pose, matched rolling paths and calibrated feedback gains."""
from pathlib import Path
import numpy as np
import torch

def extract(z):
    gx,gy,c,s=z;return float(np.arctan2(gy,gx)),float(np.arctan2(s*gx+c*gy,c*gx-s*gy))

def predicted(z,rr,band,risk):
    angle,az=extract(z);gx,gy,c,s=z
    rows=np.asarray(rr);ds=rows[:,0]-angle;dz=rows[:,1]-az
    w=np.exp(-.5*(ds/np.deg2rad(band))**2)*(.25+.75*np.exp(-.5*(dz/np.deg2rad(2.))**2))
    if np.abs(ds).min()>np.deg2rad(8) or w.sum()<1.e-6:return -2.
    w/=w.sum()
    dx0=gx-rows[:,2];dy0=gy-rows[:,3]
    dx=c*dx0-s*dy0;dy=s*dx0+c*dy0
    vx=c*rows[:,4]-s*rows[:,5];vy=s*rows[:,4]+c*rows[:,5]
    end=-dy+dx*vy/np.maximum(vx,.04)
    # Align locally estimated first-order heading sensitivity from the actual rolling trajectories.
    ww=w*rows[:,6]*(vx>.18)
    if ww.sum()>.2:
        ww/=ww.sum();d=ds-ww@ds
        slope=(ww*d)@(end-ww@end)/((ww*d)@d+np.deg2rad(.62)**2)
        end-=np.clip(slope,-48,48)*.68*ds
    required=np.maximum(.16,dx/29.)
    z1=np.where(rows[:,6]>.5,.85*np.clip((1.3-np.abs(end))/.80,-1.25,1.)+.15*np.clip((vx-required)/.17,-1.25,1.),-1.45)
    mu=w@z1
    return float(mu-risk*np.sqrt(w@(z1-mu)**2))

# PrecisePolicy is supplied by the protected standalone course source before packaging.
class MidPolicy(PrecisePolicy):
    def __init__(self,pack):
        super().__init__(pack);self.mid=pack['mid_specialist'];self.standard_gain=self.gain;self.original_id=None;self.changed=False
    def select(self,o):
        x=o[9:13]
        self.gain=self.standard_gain;original=super().select(o);self.original_id=self.selected_id;self.changed=False
        key,choice=decide_mid(self.mid,x,self.original_id)
        if choice is None:return original
        self.selected_id=int(choice[0]);self.gain=choice[1]
        self.changed=self.original_id!=self.selected_id or self.gain!=self.standard_gain
        return self.data[self.selected_id]

def decide_mid(mid,x,old):
    yaw,az=extract(x);gx,gy,c,s=x
    world=np.array([c*gx-s*gy,s*gx+c*gy]);cent=np.asarray(mid['contexts']);d2=np.sum((cent-world)**2,axis=1)
    w=np.exp(-.5*(d2-d2.min())/.12**2);distance=w@np.asarray(mid['distances'])/w.sum()
    for key,sub in mid['regions'].items():
        if abs(distance-sub['distance'])>.18 or abs(yaw-sub['mean_heading'])>.15:continue
        cfg=sub['rule'];choice=choose_from(sub['library'],sub['options'],x,old,cfg)
        return key,choice
    return None,None
def choose_from(library,options,x,old,cfg):
    if cfg['kind']=='parent':return None
    if cfg['kind']=='fixed':return options[cfg['index']]
    scores=[predicted(x,library[str(i)],cfg['band'],cfg['risk']) for i in range(len(options))]
    best=int(np.argmax(scores))
    ref=next((i for i,option in enumerate(options) if option[0]==old and option[1]==.85),None)
    base=scores[ref] if ref is not None else cfg['floor']
    return options[best] if scores[best]>=max(cfg['floor'],base+cfg['margin']) else None
def load(checkpoint:Path,device='cpu'):
    return MidPolicy(torch.load(checkpoint,map_location='cpu',weights_only=True))
