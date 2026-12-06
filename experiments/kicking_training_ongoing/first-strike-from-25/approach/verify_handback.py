"""Compare the exported gate and motor outputs on identical archived training histories."""
import numpy as np
import torch
from expert.dataset import observation_history
from q1_soccer.play import StudentPlayback
from panel import P,e
torch.set_num_threads(1)
p=StudentPlayback(e.START,reset_mode='default').player;net=p.policy.policy
snap={tag:torch.load(f,weights_only=True,map_location='cpu')['actor'] for tag,f in [('incumbent',e.START),('gentle',P/'handback-gentle.pt'),('full',P/'handback-full.pt')]}
for tag in ('gentle','full'):
    assert all(torch.equal(snap[tag][k],v) for k,v in snap['incumbent'].items() if k.startswith(('decoder','encoder.4')))
    cols=set(snap[tag]['encoder.0.weight'][793].reshape(50,79).abs().sum(0).nonzero().flatten().tolist())
    assert cols<=set([0,1,5,8,13,16,19,22,26,39,45,48])
result={tag:{} for tag in snap};maxrise={k:0. for k in snap};counter=0
for f in sorted((P/'runs/fit/incumbent').glob('[0-9]*.json')):
    m=e.read(f);t=np.arange(0,100,2)
    with np.load(f.with_suffix('.npz')) as z:o=z['observations'];ini=z['initial_history']
    t=t[t<len(o)]
    h=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in t]))
    n=h[:,::2,8].sum(1).numpy()
    outcomes={}
    for tag,weights in snap.items():
        net.load_state_dict(weights);a=net.encoder[:4](h.flatten(1));g=(a[:,113]-a[:,23])*.5
        raw=net.decoder(torch.cat((h[:,0],net.encoder[4](a)),1))
        outcomes[tag]=(g.numpy(),raw.numpy())
    counter+=len(t)
    for tag,(g,raw) in outcomes.items():
        old,ref=outcomes['incumbent'];maxrise[tag]=max(maxrise[tag],float(np.max(g-old)))
        masks={'rescued_blind':(m['seed'] in (18200400,18200503,18202900))&(t>=38)&(t<=52)&(n==0),
               '0.8m_right_confirmed':(m['layout'] in [10,11])&(n>=3)&(t<=60),'3m_right_confirmed':(m['layout'] in [22,23])&(n>=3)&(t<=90)}
        for group,mask in masks.items():
            for i in np.where(mask)[0]:
                result[tag].setdefault(group,[]).append([float(g[i]),float(abs(raw[i,13]-ref[i,13]))])
for tag,group in result.items():
    for name,v in list(group.items()):group[name]=dict(frames=len(v),mean_gate=np.mean(v,axis=0)[0],mean_abs_waist_change=np.mean(v,axis=0)[1])
assert max(maxrise.values())<1e-5
e.dump(P/'handback-verification.json',dict(changed_input_columns=sorted(cols),frames=counter,max_compiled_gate_increase=maxrise,groups=result))
