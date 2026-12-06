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
"""Score a rolling trajectory in the observed goal frame and account for bearing uncertainty."""
import numpy as np

def margin_features(x,rows):
    gx,gy,c,s=x;angle=np.arctan2(gy,gx)
    distance=np.hypot(gx,gy);az=np.arctan2(s*gx+c*gy,c*gx-s*gy)
    delta=np.rad2deg(rows[:,0]-angle)
    if abs(delta).min()>6.:return np.full(8,-2.)
    dx=c*(gx-rows[:,1])-s*(gy-rows[:,2]);dy=s*(gx-rows[:,1])+c*(gy-rows[:,2])
    vx=c*rows[:,3]-s*rows[:,4];vy=s*rows[:,3]+c*rows[:,4]
    line=-dy+dx*vy/np.maximum(vx,.04)
    edge=1.3-np.maximum(abs(line),abs(line+vy))
    good=(rows[:,5]>.5)&(rows[:,6]<.5)&(vx>np.maximum(.18,dx/32.))
    quality=np.where(good,np.clip(edge/.92,-1.,1.)*.78+.22*np.clip((vx-.22)/.6,-1.,1.),-1.)
    site=.22+.78*np.exp(-.5*((rows[:,7]-az)/.035)**2-.5*((rows[:,8]-distance)/.24)**2)
    data=[]
    for w in (.38,1.05):
        log=-.5*(delta/w)**2+np.log(site);weights=np.exp(log-log.max());weights/=weights.sum()
        mean=weights@quality
        spread=np.sqrt(weights@(quality-mean)**2)
        data.extend((mean,spread,weights@((edge>.23)&good),sum(weights[abs(delta)<w])))
    return np.array(data)

def priorities(f):
    narrow=f[0]-.46*f[1]+.17*f[2]+.10*f[3]
    broad=f[4]-.34*f[5]+.19*f[6]+.08*f[7]
    return (.72*narrow+.28*broad,.24*narrow+.76*broad)

"""Predict complete, upright first-kick returns from previous physical training episodes."""
def verification_features(x,rr):
    if not len(rr):return [0.,0.,.65,.65,0.,0.,.65,.65,0.]
    gx,gy,c,s=x
    bearing=np.arctan2(gy,gx);az=np.arctan2(s*gx+c*gy,c*gx-s*gy)
    diff=np.abs(np.rad2deg(rr[:,0]-bearing))
    site=.25+.75*np.exp(-.5*((rr[:,1]-az)/.035)**2-.5*((rr[:,2]-np.hypot(gx,gy))/.22)**2)
    feat=[]
    for width in (.54,1.75):
        w=np.exp(-.5*(diff/width)**2)*site
        n=w.sum()
        feat.extend([np.log1p(n),np.sum(w*rr[:,4])/(1+n),
                     (1.3+w@rr[:,3])/(2+n),(1.3+w@rr[:,4])/(2+n)])
    feat.append(float(np.exp(-.5*(diff.min()/.6)**2)))
    return feat

def inputs(x,curve,proof,meters):
    a=margin_features(x,curve);b=verification_features(x,proof)
    return np.r_[a,b,meters,np.sin(np.arctan2(x[1],x[0])),np.hypot(x[0],x[1]),np.log1p(len(curve))]

def tree_probability(x,packed):
    pred=np.full(len(x),packed['initial']);ids=np.arange(len(x))
    for tree in packed['trees']:
        t=np.zeros(len(x),dtype=np.int32)
        while True:
            active=~tree['leaf'][t]
            if not active.any():break
            v=t[active];j=ids[active]
            left=x[j,tree['feature'][v]]<=tree['cut'][v]
            t[active]=np.where(left,tree['left'][v],tree['right'][v])
        pred+=tree['value'][t]
    return 1./(1.+np.exp(-np.clip(pred,-35,35)))

class VerifiedPolicy(MidPolicy):
    def __init__(self,pack):
        super().__init__(pack)
        bank=pack['verified_returns']
        self.curves={int(i):np.asarray(rows) for i,rows in bank['curves'].items()}
        self.proof={int(i):np.asarray(rows) for i,rows in bank['proof'].items()}
        self.stroke_groups=bank['groups'];self.gates=bank['gates']
        self.model={key:dict(initial=v['initial'],trees=[{k:np.asarray(z) for k,z in tree.items()}
                    for tree in v['trees']]) for key,v in bank['models'].items()}
    def select(self,o):
        previous=super().select(o);old=self.selected_id;x=o[9:13]
        if old is None:return previous
        group=self.stroke_groups[old];g=self.gates[str(group)]
        if g is None:return previous
        ids=[i for i in self.curves if self.stroke_groups[i]==group]
        if not ids:return previous
        meters=(.4,.8,1.5,3.)[group//3]
        a=np.array([inputs(x,self.curves[i],self.proof.get(i,[]),meters) for i in ids])
        p1=tree_probability(a,self.model['goals']);p2=tree_probability(a,self.model['first'])
        physics=.50*a[:,0]+.50*a[:,4]-.16*(a[:,1]+a[:,5])
        q=.70*p1+.30*p2+g[0]*physics+g[1]*(a[:,10]+a[:,14]-1.30)
        k=int(np.argmax(q))
        if old in ids and q[k]<q[ids.index(old)]+g[2]:return previous
        if p1[k]<g[3]:return previous
        self.selected_id=ids[k];self.gain=self.standard_gain
        return self.data[self.selected_id]

def load(checkpoint,device='cpu'):
    return VerifiedPolicy(torch.load(checkpoint,map_location='cpu',weights_only=True))
