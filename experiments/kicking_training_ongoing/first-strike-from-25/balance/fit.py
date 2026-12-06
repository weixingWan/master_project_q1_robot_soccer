"""Attach verified native follow-through corrections to legal, history-dependent phase features."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from expert.dataset import observation_history
from collect import D,OLD,PARENT,read,dump,StudentPlayback
torch.set_num_threads(1);regseed=3905
p=StudentPlayback(PARENT,reset_mode='default').player;net=p.policy.policy;E=net.encoder
saved=torch.load(PARENT,map_location='cpu',weights_only=True)
directions=np.load(D/'directions.npz');reserved=read(OLD/'combined/causal-recovery.json')['reserved']
before='--before' in sys.argv
label_folder='before' if before else 'pairs'
name_prefix='pre-' if before else ''
rows=[];chosen={}
for f in sorted((D/label_folder).glob('*/result.json')):
    r=read(f);base=r['records']['parent'];arms=r['records']
    good=[k for k,v in arms.items() if k!='parent' and (v['goal'] or (base['cause']=='fall' and v['cause']!='fall' and v['post']>=base['post']-.25))]
    for arm in good:
        chosen.setdefault(arm,[]).append((r['seed'],arms[arm]['goal']))
assert chosen,'no physically improved source'
# Prefer an explained, genuinely goal-converting intervention family. Upright rescues supply additional labels.
mode=max(chosen,key=lambda k:(sum(x[1] for x in chosen[k]),len(chosen[k])))
positive={s for s,g in chosen[mode]}
def add(ep,idx,target,w,seed,prefix):
    if not len(idx):return
    o,pad=ep['obs'],ep['initial'];h=torch.from_numpy(np.stack([observation_history(o,int(i),pad) for i in idx])).float()
    one=E[:2](h.flatten(1));mid=E[2:4](one)
    rows.append((one,mid,torch.tensor(target,dtype=torch.float32),torch.tensor(w,dtype=torch.float32),np.full(len(idx),seed),np.full(len(idx),prefix)))
for folder in ['learn/parent','prior/parent']:
    for f in sorted((D/folder).glob('[0-9]*.json')):
        r=read(f);ep=np.load(f.with_suffix('.npz'));n=len(ep['obs']);seed=r['seed'];rel=r['first_release']
        start=round(rel['verified_free_s']/.02) if rel else n
        if before and seed in positive: start=max(0,round(read(D/label_folder/str(seed)/'result.json')['onset']/.02))
        idx=np.unique(np.r_[np.arange(0,min(start,40),4),np.linspace(0,min(start,n)-1,45,dtype=int)])
        add(ep,idx,np.zeros(len(idx)),np.full(len(idx),.8),seed,True)
        if seed in positive:
            corrected=D/label_folder/str(seed)/(mode+'.npz')
            if corrected.exists():ep=np.load(corrected);ii=np.arange(min(68,len(ep['obs'])));y=ep['amp'][ii]
            else:
                ii=np.arange(start,min(start+65,n));t=(ii-start)*.02;y=np.clip(t/.12,0,1)*np.clip((1.18-t)/.36,0,1)
            add(ep,ii,y,np.where(y>.1,5.,1.),seed,False)
        else:
            idx=np.unique(np.r_[np.arange(start,min(start+65,n),3),np.linspace(0,n-1,35,dtype=int)])
            add(ep,idx,np.zeros(len(idx)),np.full(len(idx),2. if r['goal'] else .35),seed,False)
A,V,Y,W=[torch.cat([r[k] for r in rows]) for k in range(4)];seeds=np.concatenate([r[4] for r in rows]);prefix=np.concatenate([r[5] for r in rows])
# Reweight two existing recovery gates. Both preserve all other previously learned pathways.
g=.5*(V[:,reserved[:2]]-V[:,reserved[2:]])
direct=Ridge(alpha=.5,positive=True,fit_intercept=False).fit(g.numpy(),Y.numpy(),sample_weight=W.numpy())
u=torch.tensor(-.5*directions['settle'] if mode=='continue' else directions[mode]);coef=torch.from_numpy(direct.coef_).clamp(max=1.8)
def copy():return {k:v.clone() for k,v in saved['actor'].items()}
state=copy()
for i in range(2):
    state['encoder.4.weight'][:,reserved[i]]+=.5*u*coef[i];state['encoder.4.weight'][:,reserved[2+i]]-=.5*u*coef[i]
torch.save({**saved,'actor':state},D/(name_prefix+'reused.pt'))
# Explicit phase classification from causal 50-frame encoder features with an ELU-pair output.
mu=A.mean(0);sd=A.std(0).clamp_min(.12);z=(A-mu)/sd
logr=LogisticRegression(C=.035,max_iter=500).fit(z.numpy(),Y.numpy()>.40,sample_weight=W.numpy())
w=torch.nn.Parameter(torch.tensor(logr.coef_[0],dtype=torch.float32));b=torch.nn.Parameter(torch.tensor(logr.intercept_[0],dtype=torch.float32));opt=torch.optim.Adam([w,b],lr=.003)
for _ in range(130):
    sc=z@w+b;pred=.5*(F.elu(sc+1)-F.elu(sc-1))
    loss=(W*(pred-Y).square()).mean()+.00015*w.square().sum()
    opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():
    sc=z@w+b;pred=.5*(F.elu(sc+1)-F.elu(sc-1)); ww=w/sd;bb=b-ww@mu
    # Replace only two nearly redundant dense channels. Keep all sparse trained task channels intact.
    old=saved['actor']['encoder.4.weight'];VV=V.double();m=VV.mean(0);VV-=m;C=VV.T@VV/len(VV);eye=torch.eye(len(m),dtype=C.dtype)
    inv=torch.linalg.inv(C+.0003*eye);rank=(old.norm(dim=0)/inv.diag().sqrt()).argsort()
    protect=set(torch.where((old!=0).sum(0)<=4)[0].tolist())|set(reserved)
    drop=[int(j) for j in rank if int(j) not in protect][:2];keep=[j for j in range(len(m)) if j not in drop and j not in protect]
    approx=torch.linalg.solve(C[keep][:,keep]+.00004*eye[:len(keep),:len(keep)],C[keep][:,drop]).float()
    for name,amp in [('release-damp',.7),('release-full',1.1),('compression-control',0.)]:
        s=copy();out=s['encoder.4.weight'];bias=s['encoder.4.bias'];old_d=out[:,drop].clone()
        out[:,keep]+=old_d@approx.T;bias+=old_d@(m[drop].float()-m[keep].float()@approx)
        s['encoder.2.weight'][drop]=ww;s['encoder.2.bias'][drop]=bb+torch.tensor([1.,-1.]);out[:,drop[0]]=u*.5*amp;out[:,drop[1]]=-u*.5*amp
        torch.save({**saved,'actor':s},D/(name_prefix+name+'.pt'))
result=dict(mode=mode,directions=chosen,source_starts=len(set(seeds)),affected_starts=sorted(positive),samples=len(Y),positive_frames=int((Y>.4).sum()),reused_coefs=coef.tolist(),
            active_rmse=float((pred[Y>.4]-Y[Y>.4]).square().mean().sqrt()),prefix_rms=float(pred[prefix].square().mean().sqrt()),dropped=drop)
dump(D/(name_prefix+'fit.json'),result);print(result)
