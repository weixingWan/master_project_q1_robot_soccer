"""Build motor options and fit a short-range strike correction from successful teacher trajectories."""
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
from study import BASE,ORIGINAL,H,read,dump,digest
def train():
    assert digest(BASE)==H
    ck=torch.load(ORIGINAL,map_location='cpu',weights_only=True)
    base=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False);base.load_state_dict(ck['actor'])
    pool=D.parents[1]/'kicking-assessment-collection/online'
    matches=[]
    for p in sorted(pool.glob('*.json')):
        m=read(p)
        if m['split']=='train' and m['verified_success'] and m['base_case_index'] in (4,5):matches.append((p,m))
    data=[]
    for p,m in matches:
        with np.load(p.with_suffix('.npz')) as z:
            obs=z['observations'];pad=z['initial_history'];hits=np.flatnonzero(z['foot_ball_contact'].ravel())
            if not len(hits):continue
            k=int(hits[0]//10)
            q=z['qpos'];cross=np.flatnonzero((q[:,-7]>7)&(abs(q[:,-6])<1.3))
            if not len(cross) or np.any(np.diff(hits[hits<10*cross[0]])*.002>=.1):continue
            ix=np.unique(np.r_[np.arange(0,min(len(obs),k+25,120),2),np.linspace(max(0,k-25),min(len(obs)-1,k+15),18,dtype=int),np.linspace(k,len(obs)-1,22,dtype=int)])
            h=torch.from_numpy(np.stack([observation_history(obs,int(i),pad) for i in ix]))
            feat=base.decoder[:6](torch.cat((h[:,0],base.encoder(h.flatten(1))),1));actions=base.decoder[6](feat)
            residual=(torch.from_numpy(z['raw_actions'][ix]).clamp(-1,1)-actions.clamp(-1,1)).numpy()
            phase=ix<k+10;residual[~phase]=0
            data.append((feat.numpy(),residual,phase,np.full(len(ix),m['seed'])))
    X,Y,P,I=[np.concatenate(x) for x in zip(*data)];tr=I%5!=0
    mu=X[tr].mean(0);sd=X[tr].std(0).clip(.1);Z=(X-mu)/sd
    options=[]
    for reg in (20.,120.,600.):
        r=Ridge(alpha=reg).fit(Z[tr],Y[tr],sample_weight=np.where(P[tr],1.,1.5))
        e=r.predict(Z[~tr])-Y[~tr];options.append((float(np.mean(e**2)),r,reg))
    err,model,reg=min(options,key=lambda t:t[0])
    w=torch.from_numpy((model.coef_/sd).astype('f'));b=torch.from_numpy((model.intercept_-model.coef_@(mu/sd)).astype('f'))
    for name,gain in [('trained-soft',.45),('trained-full',1.)]:
        state=dict(ck['actor']);state['decoder.6.weight']=state['decoder.6.weight']+gain*w
        state['decoder.6.bias']=state['decoder.6.bias']+gain*b
        torch.save(dict(ck,actor=state),D/(name+'.pt'))
    dump(D/'fit.json',dict(parent=digest(ORIGINAL),pool=len(matches),first_kick_sources=len(set(I)),held_seeds=len(set(I[~tr])),frames=len(I),held_rmse=err**.5,reg=reg))
def wrap(name,source,mode,choice=None):
    a=torch.load(BASE,map_location='cpu',weights_only=True)['actor']
    b=torch.load(source,map_location='cpu',weights_only=True)['actor']
    out=D/(name+'.pt')
    if out.exists():raise FileExistsError(out)
    torch.save(dict(format='q1_close_motor_policy_v1',parent=a,specialist=b,opening=mode,choice=choice or {'type':'always'}),out)
    return out
if __name__=='__main__':
    torch.set_num_threads(1);train()
    for name,don,end,fade,gain,vis in [('old-open',ORIGINAL,62,15,1.,0),('old-steady',ORIGINAL,140,25,1.,0),('open-blend',ORIGINAL,64,18,.72,0),('soft-open',D/'trained-soft.pt',65,22,1.,0),('full-open',D/'trained-full.pt',63,20,1.,0),('vision-handoff',ORIGINAL,110,17,1.,.55)]:
        wrap(name,don,dict(end=end,fade=fade,gain=gain,vision_range=vis))
