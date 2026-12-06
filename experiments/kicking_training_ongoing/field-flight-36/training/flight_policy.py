"""Predict the ball's late flight for each learned whole-body motion from the sensed start."""
from pathlib import Path
import numpy as np
import torch
from motion_policy import MotionPolicy,features

def body_rotation(o):
    return np.array([[o[11],-o[12]],[o[12],o[11]]])

class FlightPolicy(MotionPolicy):
    def __init__(self,pack):
        super().__init__(pack)
        self.library={int(i):np.asarray(v) for i,v in pack['flight'].items()}
        self.band=pack['band_deg']*np.pi/180.
        self.risk=pack['risk']
        self.expertise=np.array(pack['context_examples'])
        self.meters=np.array(pack['context_ranges'])
        self.primitive_range=pack['primitive_range']
        self.fallback=pack.get('fallback','nearest')
        self.minimum=pack.get('minimum',-.3)
        self.selected_id=None

    def select(self,o):
        z=features(o)
        yaw=np.arctan2(o[10],o[9])
        world=body_rotation(o)
        world_goal=world@o[9:11]
        d2=((self.expertise-world_goal)**2).sum(1)
        a=np.exp(-.5*(d2-d2.min())/.12**2)
        near_range=(a@self.meters)/a.sum()
        best=None;score=self.minimum
        for i,rows in self.library.items():
            if abs(self.primitive_range[i]-near_range)>.18:continue
            diff=np.arctan2(np.sin(rows[:,0]-yaw),np.cos(rows[:,0]-yaw))
            if abs(diff).min()>np.deg2rad(10):continue
            w=np.exp(-.5*(diff/self.band)**2)
            w/=max(w.sum(),1e-10)
            # Each training trial stores the observed foot release, rotated into
            # the initial body frame. Transform each outcome to the current goal.
            delta=(o[9:11]-rows[:,1:3])@world.T
            vel=rows[:,3:5]@world.T
            dx,dy=delta.T;vx,vy=vel.T
            cross=-dy+dx*vy/np.maximum(vx,.03)
            validity=rows[:,5]
            forward=np.clip((vx-.18)/.65,0,1)
            speed_margin=np.clip((vx-.25*np.sqrt(np.maximum(dx,0)/6))/.64,0,1)
            aim=np.clip((1.30-np.abs(cross))/.75, -1.,1.)
            # Positive margin rewards a centered release and allows for uncertain
            # late spin. Penalize falling or needing a second foot-contact bout.
            q=np.where(validity, .65*aim+.27*forward+.18*speed_margin-.22*rows[:,6],-1.)
            mu=w@q
            spread=np.sqrt(w@((q-mu)**2))
            s=mu-self.risk*spread-.018*np.min(np.abs(diff))/self.band
            if s>score:score=s;best=i
        self.selected_id=best
        if best is not None:return self.data[best]
        return super().select(o) if self.fallback=='nearest' else None
def load(checkpoint:Path,device='cpu'):
    return FlightPolicy(torch.load(checkpoint,map_location='cpu',weights_only=True))
