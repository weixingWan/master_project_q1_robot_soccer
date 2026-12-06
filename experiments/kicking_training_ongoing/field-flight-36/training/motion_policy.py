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

def load(checkpoint:Path,device='cpu'):
    return MotionPolicy(torch.load(checkpoint,map_location='cpu',weights_only=True))
