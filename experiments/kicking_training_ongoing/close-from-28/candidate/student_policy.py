"""Observation-only first-kick motor policy using learned return estimates for its opening."""
from pathlib import Path
import numpy as np
import torch
import yaml
from expert.runtime import ROOT as EXPERT_ROOT
from q1_soccer.models import VisionPolicy

def opening_features(observation):
    goal=observation[9:11]
    length=max(float(np.linalg.norm(goal)),1.e-6)
    return np.array([goal[0]/length,goal[1]/length,length],dtype=np.float64)

class ClosePolicy:
    def __init__(self,package):
        cfg=yaml.safe_load((EXPERT_ROOT/'configs/Q1.yaml').read_text())
        self.actors=[]
        for key in ('parent','specialist'):
            net=VisionPolicy(cfg).eval().requires_grad_(False)
            net.load_state_dict(package[key],strict=True);self.actors.append(net)
        self.mode=package['opening'];self.choice=package['choice']
        self.reference=package.get('reference')
        if self.choice.get('centers') is not None:
            self.centers=np.array(self.choice['centers']);self.width=np.array(self.choice['width'])
            self.coefficients=np.array(self.choice['coef'])
        self.reset(0)
    def reset(self,seed):
        self.step=0;self.use=None;self.sight=[];self.handoff=None;self.last_specialist=None
    def choose(self,o):
        if self.choice['type']=='always':return True
        x=opening_features(o)[:self.centers.shape[1]]
        kernel=np.exp(-.5*np.sum(((self.centers-x)/self.width)**2,axis=1))
        return bool(kernel@self.coefficients+self.choice['bias']>self.choice['threshold'])
    @torch.inference_mode()
    def action(self,obs,history):
        o=obs.numpy();k=self.step;self.step+=1
        if self.use is None:
            self.use=self.choose(o)
            if self.use and self.reference is not None:
                ref=self.reference
                angle=float(np.arctan2(o[10],o[9]))
                squared=(ref['bearing'].numpy()-angle)**2
                logits=ref['quality'].numpy()-.5*squared/ref['width']**2
                w=np.exp(logits-logits.max());w=w/w.sum()
                self.reference_action=torch.from_numpy((ref['action'].numpy()*w[:,None,None]).sum(0)).float()
                self.reference_state=torch.from_numpy((ref['state'].numpy()*w[:,None,None]).sum(0)).float()
        if self.use and self.mode.get('vision_range') and k%2==0 and o[8]>.5:
            self.sight=[p for p in self.sight if k-p[0]<=15]+[(k,float(np.linalg.norm(o[6:8])))]
            if self.handoff is None and len(self.sight)>=3 and np.median([p[1] for p in self.sight])>self.mode['vision_range']:self.handoff=k
        end=self.mode['end'] if self.handoff is None else min(self.handoff,self.mode['end'])
        gain=self.mode['gain']*float(np.clip((end+self.mode['fade']-k)/self.mode['fade'],0,1)) if self.use else 0.
        h=history.unsqueeze(0)
        if gain==0.:return self.actors[0](h)[0]
        donor_h=h
        if 'aim_deg' in self.mode:
            # Give the donor a learned shot direction in its own goal-vector input.
            # Course observations and evaluator trajectories are unchanged.
            theta=self.mode['aim_deg']*np.pi/180
            if self.mode.get('bearing_gain'):
                if k==0:
                    self.initial_bearing=float(np.arctan2(o[10],o[9]))
                theta+=np.clip(self.mode['bearing_gain']*(self.initial_bearing-self.mode['reference_bearing']),-.18,.18)
            cos,sin=np.cos(theta),np.sin(theta)
            x,y=h[:,:,9],h[:,:,10]
            donor_h=h.clone()
            donor_h[:,:,9]=cos*x-sin*y;donor_h[:,:,10]=sin*x+cos*y
        b=self.actors[1](donor_h)[0]
        if 'phase_lead' in self.mode:
            prev=self.last_specialist;self.last_specialist=b
            if prev is not None:
                lo,hi=self.mode['phase_ticks']
                taper=min(1.,max(0.,(k-lo)/5),max(0.,(hi-k)/5))
                b=b+self.mode['phase_lead']*taper*(b-prev).clamp(-.4,.4)
        if self.reference is not None:
            ref=self.reference
            t=min(k,len(self.reference_action)-1)
            u=self.reference_action[t]
            q=self.reference_state[t]
            live=ref['live']
            feedback=(ref['kp']*(q[:22]-obs[13:35])+ref['kd']*(q[22:]-obs[35:57]))/ref['action_scale']
            b=live*b+(1.-live)*(u+feedback.clamp(-.45,.45))
        if gain==1.:return b
        a=self.actors[0](h)[0]
        return a+gain*(b-a)
    def act(self,observation):
        o=torch.as_tensor(observation['observation'],dtype=torch.float32)
        h=torch.as_tensor(observation['history'],dtype=torch.float32)
        return self.action(o,h).numpy()
def load(checkpoint:Path,device='cpu'):
    return ClosePolicy(torch.load(checkpoint,map_location='cpu',weights_only=True))
