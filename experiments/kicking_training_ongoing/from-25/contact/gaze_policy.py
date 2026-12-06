"""Causal reference intervention using only the ordinary soccer Actor's observations."""
import torch

def waist_delta(obs,hist,raw):
    bearing=torch.atan2(obs[:,10],obs[:,9])
    active=(bearing<-.22)&(hist[:,28,35:57].abs().amax(dim=1)>.0003)
    missing=(1.-hist[:,:14,8].mean(1)).square()
    desired=bearing.clamp(-.8,.8)/.6
    return .75*active*missing*(desired-raw[:,13]).clamp(-1.05,1.05)

class PhysicalGaze(torch.nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base

    def forward(self,obs,hist):
        raw=self.base(obs,hist)
        raw[:,13]+=waist_delta(obs,hist,raw)
        return raw
