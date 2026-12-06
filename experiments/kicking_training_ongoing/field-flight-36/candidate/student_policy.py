"""Follow a learned whole-body motion using the student's local feedback around one demonstration."""
from pathlib import Path
import numpy as np
import torch
import yaml
from expert.runtime import ROOT
from q1_soccer.models import VisionPolicy

def features(o):
    g=np.asarray(o[9:11]);n=float(np.linalg.norm(g))
    return np.array([g[0]/n,g[1]/n,n,o[11],o[12]])

class MotionPolicy:
    def __init__(self,pack):
        self.net=VisionPolicy(yaml.safe_load((ROOT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
        self.net.load_state_dict(pack['actor'])
        self.data=pack['motions']
        self.features=np.array(pack['features'])
        self.width=np.array(pack['width'])
        self.gain=pack['gain']
        self.fade=pack['fade']
        self.anchors=pack.get('anchors')
        self.reset(0)

    def reset(self,seed):
        self.t=0
        self.track=None

    def select(self,o):
        costs=(((self.features-features(o))/self.width)**2).sum(1)
        i=int(np.argmin(costs))
        if costs[i]>12.:return None
        return self.data[i]

    @torch.inference_mode()
    def action(self,obs,h):
        k=self.t
        self.t+=1
        if k==0:self.track=self.select(obs.numpy())
        m=self.track
        if m is None or k>=len(m['u']):return self.net(h[None])[0]
        u=m['u'][k]
        if self.gain:
            # Ordinary proprioception and action history stay live. Condition the
            # existing feedback network on the motion's recorded sensory cues.
            hp=h.clone()
            ticks=(k-torch.arange(h.shape[0])).clamp_min(0)
            hp[:,6:13]=m['cues'][ticks]
            live=self.net(hp[None])[0].clamp(-1.,1.)
            u=u+self.gain*(live-m['nominal'][k])
        weight=min(1.,(len(m['u'])-k)/self.fade)
        if weight<1.:
            b=self.net(h[None])[0]
            return b+weight*(u-b)
        return u

    def act(self,observation):
        return self.action(torch.as_tensor(observation['observation']),torch.as_tensor(observation['history'])).numpy()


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

def predictions(o,rows,cfg):
    yaw=np.arctan2(o[10],o[9]);world=body_rotation(o)
    line=world@o[9:11]
    az=np.arctan2(line[1],line[0])
    diff=np.arctan2(np.sin(rows[:,0]-yaw),np.cos(rows[:,0]-yaw))
    hd=rows[:,7]-az
    keep=np.ones(len(rows),dtype=bool)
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
