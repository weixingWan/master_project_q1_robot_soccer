"""Distill the three matched physical rescues into a bounded single-Actor steering gate."""
import json
import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from expert.runtime import ROOT as EXPERT
from expert.dataset import observation_history
from q1_soccer.models import VisionPolicy
from search import D,ROOT,actions
torch.set_num_threads(1)
parent=ROOT/'acquisition/latent-strong.pt';ck=torch.load(parent,map_location='cpu',weights_only=True)
net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
net.load_state_dict(ck['actor'],strict=True)
parts=[]
pulse=actions()['rotateL']
def add(file,ids,y,w,kind):
    ep=np.load(file)
    obs=ep['obs'];pad=ep['initial'];h=torch.from_numpy(np.stack([observation_history(obs,int(i),pad) for i in ids])).float()
    inp=torch.cat([h[:,0],net.encoder(h.flatten(1))],1)
    b=net.decoder[:4](inp);c=net.decoder[4:6](b)
    parts.append((b,c,torch.as_tensor(y,dtype=torch.float32),torch.as_tensor(w,dtype=torch.float32),np.full(len(ids),kind)))
for f in sorted((D/'prefixes').glob('*.npz')):
    with np.load(f) as ep:n=len(ep['obs'])
    ii=np.unique(np.r_[np.arange(0,min(90,n),7),np.linspace(0,n-1,35,dtype=int)])
    add(f,ii,np.zeros(len(ii)),np.full(len(ii),.40),'prefix')
for f in sorted((D/'train').glob('*/base.npz')):
    report=json.loads((f.parent/'result.json').read_text())
    if (f.parent/'rotateL.npz').exists():
        g=f.parent/'rotateL.npz';a=np.load(g);y=a['delta'][:,2]/pulse[2]
        ids=np.unique(np.r_[np.arange(min(36,len(y))),np.linspace(0,len(y)-1,65,dtype=int)])
        add(g,ids,y[ids],np.where(y[ids]>.12,6.,1.2),'rescued')
    else:
        a=np.load(f);n=len(a['obs']);ids=np.unique(np.r_[np.arange(min(35,n)),np.linspace(0,n-1,70,dtype=int)])
        add(f,ids,np.zeros(len(ids)),np.full(len(ids),1. if report['arms']['base']['goal'] else .35),'unmodified')
b,c,y,w=[torch.cat(a) for a in zip(*[p[:4] for p in parts])];k=np.concatenate([p[4] for p in parts]);mu=b.mean(0);scale=b.std(0).clamp_min(.10)
z=(b-mu)/scale
fit=LogisticRegression(C=.08,max_iter=500).fit(z.numpy(),(y>.32).numpy(),sample_weight=w.numpy())
coef=torch.nn.Parameter(torch.tensor(fit.coef_[0],dtype=torch.float32))
bias=torch.nn.Parameter(torch.tensor(fit.intercept_[0],dtype=torch.float32))
opt=torch.optim.Adam([coef,bias],lr=.008)
from torch.nn.functional import elu
for _ in range(220):
    s=z@coef+bias;pred=(elu(s+1)-elu(s-1))*.5
    err=(w*(pred-y).square()).mean()+.003*coef.square().mean()
    opt.zero_grad();err.backward();opt.step()
with torch.no_grad():
    score=z@coef+bias;pred=(elu(score+1)-elu(score-1))*.5
    # Reserve two predictable existing last-hidden units, compensating their original action contributions.
    v=c.double();mean=v.mean(0);center=v-mean;cov=center.T@center/len(center)
    inv=torch.linalg.inv(cov+.00005*torch.eye(len(mean)))
    error=net.decoder[6].weight.norm(dim=0)/inv.diag().sqrt()
    excluded=json.loads((ROOT.parent/'kicking-full-goal-20261206/native_rl/routed.json').read_text())['lanes'][5]
    remove=[j for j in error.argsort().tolist() if j not in excluded][:2];keep=[j for j in range(len(mean)) if j not in remove]
    a=torch.linalg.solve(cov[keep][:,keep]+.00004*torch.eye(len(keep)),cov[keep][:,remove]);offset=mean[remove]-mean[keep]@a
    out=net.decoder[6];orig=out(c);removed=out.weight[:,remove].clone()
    out.weight[:,keep]+=removed@a.float().T;out.bias+=removed@offset.float();out.weight[:,remove]=0.
    gain=coef/scale;intercept=bias-gain@mu
    net.decoder[4].weight[remove]=gain;net.decoder[4].bias[remove]=intercept+torch.tensor([1.,-1.])
    hidden=net.decoder[4:6](b);reconstruction=(out(hidden)-orig).square().mean().sqrt().item()
    direction=torch.tensor(pulse)
    for label,amp in [('compression-only',0.),('steer',1.),('soft',.55)]:
        out.weight[:,remove[0]]=direction*.5*amp;out.weight[:,remove[1]]=-direction*.5*amp
        torch.save({**ck,'actor':net.state_dict()},D/(label+'.pt'))
    result=dict(base=str(parent),rescues=3,legal_gate_features='second decoder hidden layer, 256',reserved_lanes=remove,
              reconstruction_rms=reconstruction,training_positive_frames=int((y>.32).sum()),
              positive_gate_rmse=float((pred[y>.32]-y[y>.32]).square().mean().sqrt()),
              preservation_gate_rms=float(pred[k=='prefix'].square().mean().sqrt()),
              max_prefix_gate=float(pred[k=='prefix'].max()),samples=len(w))
(D/'fit.json').write_text(json.dumps(result,indent=2));print(result)
