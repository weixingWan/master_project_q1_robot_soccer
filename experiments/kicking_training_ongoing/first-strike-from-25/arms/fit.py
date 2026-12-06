"""Fit upper-body counter-swing from clean, upright first-strike trajectories."""
import hashlib
from pathlib import Path
import sys
import json
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from evaluate import START,H,prior,read,dump,digest
torch.set_num_threads(1)
rng=np.random.default_rng(184813);assert digest(START)==H
ck=torch.load(START,map_location='cpu',weights_only=True)
model=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
model.load_state_dict(ck['actor'])
logs=D.parents[1];pool=logs/'kicking-assessment-collection'
groups={k:[] for k in range(24)}
for row in read(pool/'goals.json')['online']:
    groups[int(row['base_case_index'])%24 if 'base_case_index' in row else int(read(logs.parent/row['metadata'])['base_case_index'])%24].append(row)
selected=[]
for layout,rr in groups.items():
    rr=sorted(rr,key=lambda r:hashlib.sha256(f"arm-contact-{r['seed']}".encode()).digest())
    selected.extend([(layout,r) for r in rr[:28]])
parts=[];ids=[];used=[];drop=0
for layout,r in selected:
    meta=read(logs.parent/r['metadata']);assert meta['split']=='train' and meta['verified_success']
    with np.load(logs.parent/r['trajectory']) as e:
        hits=np.flatnonzero(e['foot_ball_contact'].reshape(-1));q=e['qpos'];vel=e['qvel'];o=e['observations'];pad=e['initial_history']
        if not len(hits):continue
        free=hits[np.flatnonzero(np.diff(hits)*.002>=.10)[0]] if np.any(np.diff(hits)*.002>=.10) else hits[-1]
        ix=min(len(q)-1,int(free//10)+3)
        pos=q[ix,-7:-5];v=vel[ix,-6:-4];unit=np.array([7.,0.])-pos
        score=float(v@unit/max(np.linalg.norm(v)*np.linalg.norm(unit),1e-6))
        cross=np.flatnonzero((q[:,-7]>7)&(abs(q[:,-6])<1.3))
        if not len(cross) or free>cross[0]*10 or np.linalg.norm(v)<.45 or score<.972:
            drop+=1;continue
        before=hits[hits<cross[0]*10]
        if not len(before) or np.any(np.diff(before)*.002>=.10):
            drop+=1;continue
        idx=int(hits[0]//10)
        t=np.unique(np.r_[np.arange(max(0,idx-28),min(len(o),idx+53),2),np.arange(min(20,len(o)),step=4),rng.choice(len(o),size=15,replace=True)])
        h=torch.from_numpy(np.stack([observation_history(o,int(i),pad) for i in t]));X=model.decoder[:6](torch.cat([h[:,0],model.encoder(h.flatten(1))],1));old=model.decoder[6](X)
        target=torch.from_numpy(e['raw_actions'][t,14:22]).clamp(-1,1)
        residual=(target-old[:,14:].clamp(-1,1)).numpy()
        main=(t>=idx-14)&(t<idx+37)
        residual[~main]=0.
        weight=np.where(main,1.,1.4)
        parts.append((X.numpy(),old.numpy(),residual,weight,main));ids.extend([r['seed']]*len(t));used.append((r['seed'],layout))
X,U,Y,W,P=[np.concatenate(k) for k in zip(*parts)];del parts
ids=np.array(ids);unique=sorted(set(ids),key=lambda n:hashlib.sha256(f"arm-hold-{n}".encode()).digest());train=~np.isin(ids,unique[::6]);valid=~train
reports={};Ws=ck['actor']['decoder.6.weight'];bs=ck['actor']['decoder.6.bias']
for family,F in [('posture',X),('counter-swing',U[:,:14])]:
    # The compact model maps limb/waist motor patterns into arm corrections.
    # Both variants change only the eight shoulder/elbow channels in the last layer.
    mu=F[train].mean(0);sd=F[train].std(0).clip(.08);Z=(F-mu)/sd;best=None
    for reg in (20.,100.,500.,2500.):
        fit=Ridge(alpha=reg).fit(Z[train],Y[train],sample_weight=W[train])
        pred=fit.predict(Z[valid]);goal=P[valid]
        err=np.sqrt(np.mean((pred[goal]-Y[valid][goal])**2));drift=np.sqrt(np.mean(pred[~goal]**2))
        if best is None or err+.55*drift<best[0]:best=err+.55*drift,fit,reg,float(err),float(drift)
    _,fit,reg,err,drift=best
    A=torch.from_numpy((fit.coef_/sd).astype('f'));b=torch.from_numpy((fit.intercept_-fit.coef_@(mu/sd)).astype('f'))
    if family=='counter-swing':b=b+A@bs[:14];A=A@Ws[:14]
    for factor in (.45,1.):
        saved={**ck,'actor':{**ck['actor'],'decoder.6.weight':Ws.clone(),'decoder.6.bias':bs.clone()}}
        saved['actor']['decoder.6.weight'][14:]+=A*factor;saved['actor']['decoder.6.bias'][14:]+=b*factor
        tag=family+('-soft' if factor<1 else '-full');torch.save(saved,D/(tag+'.pt'))
        assert torch.equal(saved['actor']['decoder.6.weight'][:14],Ws[:14])
        reports[tag]=dict(regularization=reg,held_action_rmse=err,held_off_phase_drift=drift,factor=factor,sha256=digest(D/(tag+'.pt')))
dump(D/'fit.json',dict(parent=H,input_trajectories=len(selected),clean_scoring_trajectories=len(used),unique_seeds=len(unique),held_seeds=len(unique[::6]),frames=len(X),skipped_nonclean=drop,zero_active_rms=float(np.sqrt((Y[valid&P]**2).mean())),by_layout=np.bincount([l for _,l in used],minlength=24).tolist(),candidates=reports))
print(len(used),len(X),reports,flush=True)
