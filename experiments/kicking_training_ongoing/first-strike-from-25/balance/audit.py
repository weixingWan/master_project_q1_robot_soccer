"""Measure when the existing feature affects the candidate's actual target on parent histories."""
import numpy as np
import torch
from expert.dataset import observation_history
from collect import D,PARENT,StudentPlayback,read,dump
torch.set_num_threads(1)
p=StudentPlayback(PARENT,reset_mode='default').player
net=p.policy.policy
bound=p.model.jnt_range[p.model.actuator_trnid[:,0]]
cand=torch.load(D/'reused.pt',weights_only=True)['actor'];parent=torch.load(PARENT,weights_only=True)['actor']
changed=[k for k in cand if not torch.equal(cand[k],parent[k])]
delta=cand['encoder.4.weight']-parent['encoder.4.weight']; cols=torch.where((delta!=0).any(0))[0].tolist()
rows={k:[] for k in ('initial','approach','follow','later')}
for f in sorted((D/'learn/parent').glob('*.npz')):
    ep=np.load(f);o=ep['obs'];pad=ep['initial'];r=read(f.with_suffix('.json'))
    release=r['first_release'];at=(release['verified_free_s'] if release else (r['first_touch_s'] or 60.))
    for j in range(0,len(o),128):
        ids=np.arange(j,min(j+128,len(o)),3);h=torch.from_numpy(np.stack([observation_history(o,int(t),pad) for t in ids])).float();mid=net.encoder[:4](h.flatten(1));z=net.encoder[4](mid)
        a=net.decoder(torch.cat([h[:,0],z],1));b=net.decoder(torch.cat([h[:,0],z+mid@delta.T],1))
        cmd=lambda v:np.clip(p.default_pos+p.action_scale*v.numpy().clip(-1,1),bound[:,0],bound[:,1])
        dif=np.rad2deg(abs(cmd(b)-cmd(a)).max(1)); amp=.5*(mid[:,110]-mid[:,22]).numpy()
        t=ids*.02
        for name,mask in [('initial',t<.8),('approach',(t>=.8)&(t<at)),('follow',(t>=at)&(t<at+1.18)),('later',t>=at+1.18)]:
            rows[name].extend(zip(amp[mask],dif[mask]))
out=dict(changed_tensor=changed,columns=cols,phases={})
for k,v in rows.items():
    m=np.array(v);out['phases'][k]=dict(n=len(m),gate_mean=float(m[:,0].mean()),joint_max_deg_quantiles=np.percentile(m[:,1],[50,90,99,100]).tolist(),frames_above_half_degree=int((m[:,1]>.5).sum()))
dump(D/'activation.json',out);print(out)
