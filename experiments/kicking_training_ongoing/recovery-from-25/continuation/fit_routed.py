"""Route a sparse causal pre-impact / retry correction through the existing sensor clock."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
import yaml
from torch.nn import functional as F
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from review import ROOT,BASE,SHA,digest,read,dump

def train():
    torch.set_num_threads(1);torch.manual_seed(126208);rng=np.random.default_rng(126208)
    assert digest(BASE)==SHA
    child=ROOT/'combined/launch-search.pt'
    package=torch.load(child,map_location='cpu',weights_only=True)
    net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
    net.load_state_dict(package['actor']);E=net.encoder
    template=torch.load(BASE,map_location='cpu',weights_only=True)['actor']
    old=ROOT.parent/'kicking-full-goal-20261206';lanes=read(old/'native_rl/routed.json')['lanes']
    chosen=read(D/'fit.json')['chosen_arms']
    seeds=[];hid=[];mid=[];obs=[];labels=[]
    def add(o,pad,y,t,seed):
        h=torch.from_numpy(np.stack([observation_history(o,int(i),pad) for i in t]))
        a=E[:2](h.flatten(1));hid.append(a);mid.append(E[2:4](a));obs.append(h[:,0]);labels.append(torch.from_numpy(y[t]).float());seeds.extend([int(seed)]*len(t))
    for f in sorted((D/'train').glob('*/done.json')):
        seed=f.parent.name;arm=chosen.get(seed,'parent')
        with np.load(f.parent/(arm+'.npz')) as ep:
            o=ep['obs'];y=ep['strength'];t=np.unique(np.r_[np.arange(min(len(o),85)),rng.integers(len(o),size=26)])
            add(o,ep['initial'],y,t,seed)
    refs={r['seed']:old/r['trajectory'] for r in read(old/'training-goals.json')['trajectories']}
    for tag in ('training','training-near-right'):
        folder=ROOT.parent/'kicking-from25/contact'/tag
        for seed,_ in read(folder/'manifest.json')['goals']:refs[seed]=folder/(str(seed)+'.npz')
    for seed,file in refs.items():
        with np.load(file) as ep:
            o=ep['observations'];phase=np.unique(np.r_[np.arange(min(80,len(o)),step=3),rng.integers(len(o),size=40)])
            add(o,ep['initial_history'],np.zeros(len(o),dtype='f'),phase,seed)
    S,H,M,O,y=torch.tensor(seeds),torch.cat(hid),torch.cat(mid),torch.cat(obs),torch.cat(labels)
    del hid,mid,obs
    held=read(D/'fit.json')['held_groups'];tr=~torch.isin(S,torch.tensor(held));active=y.abs()>.035
    mu=H[tr].mean(0);sd=H[tr].std(0).clamp_min(.12);x=(H-mu)/sd
    clock=1+H[:,lanes[0]].mean(1)
    positive=(tr&active).nonzero().flatten();off=(tr&~active).nonzero().flatten()
    q=2;unit=torch.nn.Linear(H.shape[1],q);out=torch.nn.Parameter(torch.tensor([.24,-.11]))
    opt=torch.optim.Adam([*unit.parameters(),out],lr=.003)
    def gate(x,c):
        val=unit(x)-30*c[:,None]
        return .5*(F.elu(val+1)-F.elu(val-1))@out
    best=None
    for step in range(1051):
        idx=torch.cat((positive[torch.randint(len(positive),(64,))],off[torch.randint(len(off),(220,))]))
        pred=gate(x[idx],clock[idx]);loss=(pred-y[idx]).square().mean()+.00012*unit.weight.square().sum()
        opt.zero_grad();loss.backward();opt.step()
        if step%35==0:
            with torch.no_grad():
                err=gate(x,clock)-y;on_rms=float(err[~tr&active].square().mean().sqrt());off_rms=float(err[~tr&~active].square().mean().sqrt());crit=on_rms+3*off_rms
                if best is None or crit<best[0]:best=(crit,step,on_rms,off_rms,tuple(p.detach().clone() for p in [unit.weight,unit.bias,out]))
    # Reserve four near-redundant middle features in the assembled encoder.
    protect=set(read(child.with_suffix('.json'))['new_ports'][1]+[lanes[1]])
    protect.update(torch.where(((E[2].weight!=0).sum(1)<100)&(E[2].weight!=template['encoder.2.weight']).any(1))[0].tolist())
    V=M[tr].double();avg=V.mean(0);V-=avg;cov=V.T@V/len(V);eye=torch.eye(len(avg),dtype=V.dtype)
    inv=torch.linalg.inv(cov+.0005*eye);W=E[4].weight;rnk=(W.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
    drop=[k for k in rnk if k not in protect][:2*q];keep=[k for k in rnk if k not in protect and k not in drop]
    coeff=torch.linalg.solve(cov[keep][:,keep]+.00008*eye[:len(keep),:len(keep)],cov[keep][:,drop]).float()
    original=net.decoder(torch.cat((O[~tr],E[4](M[~tr])),1))
    old_weight=W[:,drop].clone();W[:,keep]+=old_weight@coeff.T;E[4].bias+=old_weight@(avg[drop].float()-avg[keep].float()@coeff);W[:,drop]=0.
    compressed=net.decoder(torch.cat((O[~tr],E[4](M[~tr])),1))
    w,b,c=best[-1];w=w/sd;b=b-w@mu-30.;w[:,lanes[0]]-=30/len(lanes[0])
    E[2].weight[drop]=torch.cat((w,w));E[2].bias[drop]=torch.cat((b+1,b-1))
    W[lanes[2],drop]=torch.cat((c/2,-c/2))
    f=ROOT/'combined/causal-recovery.pt';assert not f.exists();torch.save(dict(package,actor=net.state_dict()),f)
    dump(f.with_suffix('.json'),dict(parent=SHA,launch_search=digest(child),trajectories=len(set(seeds)),native_rescues=len(chosen),held_active=int((~tr&active).sum()),step=best[1],active_rmse=best[2],inactive_rmse=best[3],reserved=drop,clock_latent=lanes[2],isolated_compression_rms=float((original-compressed).square().mean().sqrt()),sha256=digest(f)))
if __name__=='__main__':train()
