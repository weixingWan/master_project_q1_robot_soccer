"""Distill the original whole-body feedback gait and preserve the protected student's other skills."""
import copy
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from torch import nn
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from panel import D,s

torch.set_num_threads(1);torch.manual_seed(231010)
def load_net(ck):
    from q1_soccer.models import VisionPolicy
    pkg=torch.load(ck,map_location='cpu',weights_only=True)
    net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
    net.load_state_dict(pkg['actor']);return net,pkg

# Features are linear functions of the ordinary student history so the fitted head can be folded into it.
def features():
    chosen=[]
    for t,cols in ((0,list(range(13))+list(range(13,27))+list(range(35,49))),
                   (8,[0,1,3,4,6,7,8,9,10,11,12,13,14,16,19,20,22]),
                   (24,[0,1,3,4,6,7,8,9,10,11,12,13,14,16,19,20,22]),
                   (49,list(range(13))+[13,14,16,19,20,22])):
        chosen += [79*t+c for c in cols]
    return torch.tensor(chosen)

def data(parent,donor):
    first=D.parents[1]/'kicking-first-strike-from25'
    inputs=[(D/'runs/demonstrate/original','original'),(D/'runs/demonstrate/parent','protected'),(D.parent/'balance/runs/learn-close/original','original'),(D.parent/'approach/runs/fit/original','original'),(D.parent/'approach/runs/fit/starting','protected'),(D.parent/'approach/runs/fit/split','intervention'),(D.parent/'approach/runs/fit/balanced-split','intervention'),(first/'approach/runs/fit/incumbent','historical'),(first/'replay/goals','historical'),(D.parents[1]/'kicking-from25/contact/training-near-right','historical')]
    feats=features();stuff=[];names=[];good=set()
    for folder,tag in inputs:
        for f in sorted(folder.glob('[0-9]*.npz')):
            if not f.with_suffix('.json').is_file():continue
            m=s.read(f.with_suffix('.json'));seed=int(m['seed']);l=m.get('layout',m.get('base_case_index'))
            if l is None:continue
            if s.prev.prior.split_for(seed,s.prev.prior.TEACHER)!='train':raise ValueError(seed)
            targeted=l in (4,5);donor_success=targeted and tag=='original' and m.get('first_strike') and m.get('first_touch_s',99)<2.2
            if donor_success:good.add(seed)
            # Positive labels come from intact scoring gaits, plus corrective queries of this same donor on student states.
            if targeted and tag=='original' and not donor_success:continue
            with np.load(f) as ep:
                o=ep['obs'] if 'obs' in ep else ep['observations']
                ini=ep['initial'] if 'initial' in ep else ep['initial_history']
                times=np.unique(np.r_[np.arange(0,min(len(o),100),2),np.linspace(0,len(o)-1,23,dtype=int)])
                h=torch.from_numpy(np.stack([observation_history(o,int(k),ini) for k in times])).float()
            a=parent.encoder[:2](h.flatten(1));v=parent.encoder[2:4](a);z=parent.encoder[4](v);ori=donor.encoder(h.flatten(1));fwd=parent.decoder(torch.cat([h[:,0],z],1));want=donor.decoder(torch.cat([h[:,0],ori],1))
            gain=np.clip((90-times)/18,0,1).astype('f') if targeted else np.zeros(len(times),'f')
            stuff.append([h.flatten(1)[:,feats],h[:,0],a,v,z,ori-z,fwd,want,torch.from_numpy(gain),torch.full((len(times),),seed),torch.full((len(times),),l)])
            names.append([seed,l,tag,len(times),bool(donor_success)])
    X,O,A,V,Z,dZ,old,want,amp,seed,layout=[torch.cat(k) for k in zip(*stuff)]
    return X,O,A,V,Z,dZ,old,want,amp,seed,layout,names,good

def reserve(layer,values,requested,protect):
    # Compensate the original contribution of near-redundant channels in the neighboring layer.
    v=values.double();m=v.mean(0);z=v-m;cv=z.T@z/len(z)
    eye=torch.eye(len(m),dtype=torch.double);inv=torch.linalg.inv(cv+1e-4*eye)
    rank=(layer.weight.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
    drop=[i for i in rank if i not in protect][:requested]
    keep=[i for i in range(len(m)) if i not in protect and i not in drop]
    coef=torch.linalg.solve(cv[keep][:,keep]+4e-5*torch.eye(len(keep),dtype=torch.double),cv[keep][:,drop]).float()
    w=layer.weight[:,drop].clone();layer.weight[:,keep]+=w@coef.T
    layer.bias+=w@(m[drop].float()-m[keep].float()@coef);layer.weight[:,drop]=0
    return drop
def run():
    p,pkg=load_net(s.BASE);don,_=load_net(s.ORIGINAL)
    X,O,A,V,Z,delta,base,goal,amp,seeds,layouts,names,examples=data(p,don)
    idlist=sorted(set(seeds.tolist()),key=lambda n:hashlib.sha256(f'body-held-{n}'.encode()).digest())
    tr=~torch.isin(seeds,torch.tensor(idlist[::5]));te=~tr
    active=amp>.72;off=amp==0;tar=(layouts==4)|(layouts==5);nextg=(layouts==10)|(layouts==11)
    mu=X[tr].mean(0);sd=X[tr].std(0).clamp_min(.04);x=(X-mu)/sd
    # A PCA basis retains the coordinated 64-channel representation of all 22 actuators.
    _,sv,U=torch.linalg.svd(delta[active&tr],full_matrices=False);basis=U[:12].T
    y=(delta@basis)*amp[:,None];scale=y[active&tr].square().mean(0).sqrt().clamp_min(.015)
    # The first fit learns a small causal subnetwork, separately from the stock motor decoder.
    q1,q2=64,28
    head=nn.Sequential(nn.Linear(x.shape[1],q1),nn.ELU(),nn.Linear(q1,q2),nn.ELU(),nn.Linear(q2,12))
    nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
    opt=torch.optim.AdamW(head.parameters(),lr=.0022,weight_decay=.00015)
    groups=[(tr&v).nonzero().flatten() for v in [active,nextg&off,tar&~active,off&~tar&~nextg]]
    norms=(goal[active&tr].clamp(-1,1)-base[active&tr].clamp(-1,1)).square().mean(0).sqrt().clamp_min(.015)
    weights=[90,60,30,140]
    best=None
    def errors(z,m):
        return float(z[m].square().mean().sqrt())
    for it in range(1301):
        i=torch.cat([g[torch.randint(len(g),(n,))] for g,n in zip(groups,weights)])
        pred=head(x[i])*scale
        out=p.decoder(torch.cat([O[i],Z[i]+pred@basis.T],1))
        dg=base[i]+amp[i,None]*(goal[i]-base[i])
        loss=((pred-y[i])/scale).square().mean()*.4+((out.clamp(-1,1)-dg.clamp(-1,1))/norms).square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),6.);opt.step()
        if it%100==0:
            with torch.no_grad():
                idx=te.nonzero().flatten();pr=head(x[idx])*scale;out=p.decoder(torch.cat([O[idx],Z[idx]+pr@basis.T],1))
                e=out.clamp(-1,1)-(base[idx]+amp[idx,None]*(goal[idx]-base[idx])).clamp(-1,1)
                score=[errors(e,active[idx]),errors(e,nextg[idx]),errors(e,off[idx])]
                val=score[0]+score[1]*1.4+score[2]*1.4
                if best is None or val<best[0]:best=(val,it,score,copy.deepcopy(head.state_dict()))
    head.load_state_dict(best[-1]);head.eval().requires_grad_(False)
    E=p.encoder;new1=head[:2](x);learned=head[2:4](new1)
    preserve=set(torch.where((E[0].weight!=0).sum(1)<200)[0].tolist())
    preserve.update(s.read(s.FIRST/'vision/temporal/fit.json')['reserved_first'])
    drop1=reserve(E[2],A[tr][::3],q1,preserve)
    E[0].weight[drop1]=0.;features_idx=features()
    E[0].weight[torch.tensor(drop1)[:,None],features_idx[None,:]]=head[0].weight/sd
    E[0].bias[drop1]=head[0].bias-(head[0].weight/sd)@mu
    # Newly inserted features have exactly zero outgoing weights during compression.
    A2=A.clone();A2[:,drop1]=new1
    V2=E[2:4](A2)
    preserve2=set(torch.where((E[4].weight!=0).sum(0)<15)[0].tolist())|set(torch.where((E[2].weight!=0).sum(1)<180)[0].tolist())
    preserve2.update(s.read(s.FIRST/'vision/temporal/fit.json')['reserved_second'])
    preserve2.update([113,23,110,123,22,45])
    drop2=reserve(E[4],V2[tr][::2],q2,preserve2)
    E[2].weight[drop2]=0.;E[2].weight[torch.tensor(drop2)[:,None],torch.tensor(drop1)[None,:]]=head[2].weight
    E[2].bias[drop2]=head[2].bias;bv=E[4].bias.clone()
    V2[:,drop2]=learned
    comp=p.decoder(torch.cat([O,E[4](V2)],1));compress=errors(comp-base,te)
    stats={}
    for tag,gain in [('imitated-soft',.72),('imitated-full',1.),('imitated-plus',1.18)]:
        E[4].weight[:,drop2]=gain*(basis*scale)@head[4].weight
        E[4].bias.copy_(bv+gain*(basis*scale)@head[4].bias)
        path=D/(tag+'.pt');torch.save(dict(pkg,actor=p.state_dict()),path)
        out=p.decoder(torch.cat([O,E[4](V2)],1))-base
        stats[tag]=dict(sha256=s.digest(path),active_rms=errors(out-(goal-base),te&active),preservation_rms=errors(out,te&off))
    s.dump(D/'fit.json',dict(parent=s.H,donor=s.digest(s.ORIGINAL),native_original_first_goals=len(examples),demonstrator_seeds=sorted(examples),trajectories=len(names),seeds=len(idlist),held_seeds=idlist[::5],frames=len(X),latent_energy=float(sv[:12].square().sum()/sv.square().sum()),iterations=1300,selected_epoch=best[1],action_rmse_active_next_off=best[2],baseline_dist=errors(goal-base,te&active),compression_held_rms=compress,reserved=[drop1,drop2],candidates=stats,sources=names))
    print('trained',len(examples),len(names),len(X),best[2],compress,stats,flush=True)
if __name__=='__main__':run()
