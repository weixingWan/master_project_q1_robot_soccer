"""Fit latent motor directions to release-phase braking and loaded-leg support."""
import numpy as np
import torch
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from collect import D,read,dump,PARENT,StudentPlayback
torch.set_num_threads(1)
p=StudentPlayback(PARENT,reset_mode='default').player;net=p.policy.policy;A=net.decoder
mats=[];ys=[];hs=[];rows=[]
manifest=D/'directions.json'
selected=set(read(manifest)['starts']) if manifest.exists() else None
for f in sorted((D/'learn/parent').glob('[0-9]*.json')):
    r=read(f)
    if selected is not None and r['seed'] not in selected:continue
    rel=r['first_release']
    if rel is None:continue
    ep=np.load(f.with_suffix('.npz'));o=ep['obs'];pad=ep['initial']
    first=int(round(rel['verified_free_s']/.02))
    ids=first+np.arange(0,46,3);ids=ids[ids<len(o)]
    if len(ids)==0:continue
    h=torch.from_numpy(np.stack([observation_history(o,int(i),pad) for i in ids])).float();z=net.encoder(h.flatten(1));x=torch.cat((h[:,0],z),1)
    a=A[0](x);b=A[2](A[1](a));c=A[4](A[3](b));raw=A[6](A[5](c))
    deriv=lambda v:torch.exp(v.clamp(max=0))
    j=A[6].weight[None,:,:]*deriv(c)[:,None,:];j=(j@A[4].weight)*deriv(b)[:,None,:]
    j=(j@A[2].weight)*deriv(a)[:,None,:];j=(j@A[0].weight[:,79:]).numpy()
    scale=p.action_scale;current=o[ids,13:35]/scale;velocity=o[ids,35:57]/(.1*scale)
    base=raw.numpy().clip(-1,1)
    # Damp leg motion after release while pulling excessive posture back toward the neutral stance.
    brake=(.45*current-.060*velocity-base)*.58
    bend=np.zeros_like(base)
    for k in (0,6):
        bend[:,k]=-.16; bend[:,k+3]=.32;bend[:,k+4]=-.20
        bend[:,k+1]=-.30*(o[ids,1]-.10*o[ids,3]);bend[:,k+5]=+.26*(o[ids,1]-.10*o[ids,3])
    bend=(bend-base)*.49
    weights=np.ones_like(base);weights[:,12:]=.25;weights[abs(raw.numpy())>1.04]=.08
    mats.append(j*weights[:,:,None]);ys.append(np.stack([brake.clip(-.55,.55)*weights,bend.clip(-.55,.55)*weights],2));hs.append(z.numpy());rows.append(r['seed'])
j=np.concatenate(mats);y=np.concatenate(ys);sd=np.concatenate(hs).std(0).clip(.15,2.5)
reg=Ridge(alpha=.40,fit_intercept=False).fit((j*sd).reshape(-1,64),y.reshape(-1,2))
u=reg.coef_*sd;u=np.array([d*min(1,4./np.linalg.norm(d)) for d in u],dtype='f')
settle=np.zeros(64,dtype='f');settle[56]=.55
np.savez(D/'directions.npz',brake=u[0],bend=u[1],settle=settle)
dump(D/'directions.json',dict(starts=rows,release_frames=len(y),norms=np.linalg.norm(u,axis=1).tolist(),reduction=[float(1-np.mean(((j@d)-y[:,:,k])**2)/np.mean(y[:,:,k]**2)) for k,d in enumerate(u)]))
