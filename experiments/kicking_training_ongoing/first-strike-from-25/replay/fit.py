"""Learn an action update from complete, newly rescued first-kick goals with successful controls."""
import copy
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from evaluate import H,START,read,dump,digest
from collect import choose

def main():
    torch.set_num_threads(1);torch.manual_seed(183905);assert digest(START)==H
    cfg=yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())
    policy=VisionPolicy(cfg).eval().requires_grad_(False)
    package=torch.load(START,map_location='cpu',weights_only=True)
    policy.load_state_dict(package['actor'])
    episodes=choose();g=D/'goals'
    assert all((g/(str(seed)+'.json')).exists() for seed in episodes)
    original=read(D.parents[1]/'kicking-fresh-70-training/bootstrap-sources.json')['expert_train']
    refs=[r for r in original if r['seed']<1000000];assert len(refs)==152
    sources=[(g/(str(seed)+'.npz'),seed,'anchor' if row[-1] else 'rescue') for seed,row in episodes.items()]
    sources += [(Path(r['trajectory']),r['seed'],'reference') for r in refs]
    X=[];Y=[];ids=[];cats=[];time_weights=[];manifest=[]
    for path,seed,category in sources:
        meta=read(path.with_suffix('.json'));assert meta['split']=='train' and meta['verified_success']
        with np.load(path) as e:
            o=e['observations'];k=int(np.flatnonzero(e['foot_ball_contact'].reshape(-1))[0]//10)
            if category=='reference':t=np.unique(np.linspace(0,len(o)-1,33,dtype=int))
            else:t=np.unique(np.r_[np.linspace(0,len(o)-1,72,dtype=int),np.arange(max(0,k-44),min(len(o),k+50),2)])
            h=torch.from_numpy(np.stack([observation_history(o,int(i),e['initial_history']) for i in t]))
            z=policy.decoder[:4](torch.cat([h[:,0],policy.encoder(h.flatten(1))],1));base=policy.decoder[4:](z)
            y=torch.from_numpy(e['raw_actions'][t]).clamp(-1,1)-base.clamp(-1,1) if category=='rescue' else torch.zeros_like(base)
            X.append(z);Y.append(y);ids.extend([seed]*len(t));cats.extend([category]*len(t))
            time_weights.extend(np.where((t>=k-36)&(t<=k+44),1.0,.6))
            if category!='reference':
                manifest.append(dict(seed=seed,category=category,layout=meta['base_case_index'],bytes=path.stat().st_size,source=meta['source_checkpoint'],path='goals/'+path.name))
    Z=torch.cat(X);Y=torch.cat(Y);ids=np.asarray(ids);cats=np.asarray(cats)
    C=np.where(cats=='rescue',0,np.where(cats=='anchor',1,2));ids_hold=[]
    for c in range(3):
        unique=sorted(set(ids[C==c]),key=lambda n:hashlib.sha256(f'first-imitation-{n}'.encode()).digest())
        ids_hold.extend(unique[::5])
    tr=~np.isin(ids,ids_hold);te=~tr;resc=C==0
    wt=np.asarray(time_weights)*np.choose(C,[1.,1.4,.45])
    block=policy.decoder[4:];V=block[:2](Z);W0=block[2].weight;b0=block[2].bias;A0=block(Z)
    scales=Y[tr&resc].square().mean(0).sqrt().clamp_min(.004)
    def errors(d):
        return [float(((d[te&(C==c)]-Y[te&(C==c)])/scales).square().mean().sqrt()) for c in range(3)]
    def risk(es):return es[0]+.55*es[1]+.35*es[2]
    mu=V[tr].mean(0);sd=V[tr].std(0).clamp_min(.08);Q=(V-mu)/sd
    ranked=[]
    for reg in (10.,60.,300.):
        lr=Ridge(alpha=reg).fit(Q[tr].numpy(),Y[tr].numpy(),sample_weight=wt[tr].astype('f'))
        mat=torch.from_numpy(lr.coef_)/sd;bi=torch.from_numpy(lr.intercept_)-mat@mu
        fitted=copy.deepcopy(block);fitted[2].weight.data+=mat;fitted[2].bias.data+=bi
        err=errors(fitted(Z).clamp(-1,1)-A0.clamp(-1,1));ranked.append((risk(err),err,'ridge-'+str(reg),fitted))
    # Local nonlinear imitation with explicit successful-start anchoring and grouped early stopping.
    fitted=copy.deepcopy(block).requires_grad_(True);opt=torch.optim.Adam(fitted.parameters(),lr=.000035)
    ix=np.flatnonzero(tr);prob=wt[ix]/wt[ix].sum();rng=np.random.default_rng(5219)
    for step in range(1,241):
        i=rng.choice(ix,size=160,p=prob)
        delta=fitted(Z[i]).clamp(-1,1)-A0[i].clamp(-1,1)
        loss=((delta-Y[i])/scales).square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(fitted.parameters(),2.);opt.step()
        if step%24==0:
            with torch.no_grad():err=errors(fitted(Z).clamp(-1,1)-A0.clamp(-1,1))
            ranked.append((risk(err),err,'nonlinear-'+str(step),copy.deepcopy(fitted).eval().requires_grad_(False)))
    report={}
    for name,selected in [('ridge',min(ranked[:3],key=lambda v:v[0])),('nonlinear',min(ranked[3:],key=lambda v:v[0]))]:
        _,err,which,fit=selected
        for gain in (.5,1.):
            state={**package['actor']}
            for key,v in fit.state_dict().items():
                layer,attr=key.split('.');key=f'decoder.{layer}.{attr}'
                state[key]=state[key]+gain*(v.detach()-state[key])
            tag=name+('-soft' if gain<1 else '-full');out=D/(tag+'.pt')
            torch.save(dict(package,actor=state),out);report[tag]=dict(sha256=digest(out),fit=which,gain=gain,held_error=err)
    dump(D/'goals/manifest.json',dict(new_episodes=len(manifest),first_strike_rescues=sum(c['category']=='rescue' for c in manifest),all_first_kick=True,split='train',episodes=manifest))
    dump(D/'fit.json',dict(parent=H,original_reference_training_starts=len(refs),new_training_rollouts=len(episodes),rescue_trajectories=sum(x[2]=='rescue' for x in sources),distinct_source_checkpoints=len({m['source'] for m in manifest}),held_seeds=len(ids_hold),frames=len(Y),uncorrected_held_error=errors(torch.zeros_like(Y)),candidates=report))
if __name__=='__main__':main()
