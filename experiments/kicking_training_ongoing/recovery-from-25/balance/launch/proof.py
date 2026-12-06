"""Check the two-coordinate identity on every control frame of 24 matched trajectories."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from expert.dataset import observation_history
from study import D,review
from q1_soccer.play import StudentPlayback
torch.set_num_threads(1)
batch=1 if '--native' in sys.argv else 96
p=StudentPlayback(review.INCUMBENT,reset_mode='default').player
net=p.policy.policy
base=torch.load(review.INCUMBENT,weights_only=True)['actor']
arms={k:torch.load(D/(k+'.pt'),weights_only=True)['actor'] for k in ['soft-brace','brace','brace-yaw']}
for k,d in arms.items():
    assert all(torch.equal(v,d[n]) for n,v in base.items() if n!='decoder.6.weight')
    changes=torch.nonzero(base['decoder.6.weight']!=d['decoder.6.weight']);assert set(changes[:,1].tolist())=={32,104}
rng={'all':[],'start':[],'transition':[],'mature':[]}; ginfo=[];by_arm={name:[] for name in arms};bounds=p.model.jnt_range[p.model.actuator_trnid[:,0]]
for f in sorted((D.parent/'states').glob('*.npz')):
    arr=np.load(f);obs=arr['obs'];pad=arr['initial'];first=[];amplitudes=[]
    for j in range(0,len(obs),batch):
        ts=np.arange(j,min(j+batch,len(obs)));h=torch.from_numpy(np.stack([observation_history(obs,int(t),pad) for t in ts])).float()
        x=torch.cat([h[:,0],net.encoder(h.flatten(1))],1);hid=net.decoder[:6](x);a=net.decoder[6](hid)
        g=hid[:,104];neg=hid[:,32]
        assert torch.max(torch.abs(neg-F.elu(-4*g)))<5e-7
        error=[];cmd=[]
        for name,state in arms.items():
            b=F.linear(hid,state['decoder.6.weight'],state['decoder.6.bias'])
            error.append((a-b).abs().max(1).values.numpy())
            targets=lambda out:np.clip(p.default_pos+p.action_scale*np.clip(out.numpy(),-1,1),bounds[:,0],bounds[:,1])
            cmd.append(abs(targets(a)-targets(b)).max(1))
            late=ts>=40
            by_arm[name].append(np.stack([error[-1][late],cmd[-1][late]],axis=1))
        maxerr=np.max(error,axis=0);maxcmd=np.max(cmd,axis=0);g=g.numpy()
        field=np.stack([g,maxerr,maxcmd,ts],axis=1)
        rng['all'].append(field);rng['start'].append(field[ts<=5]);rng['transition'].append(field[(ts>=6)&(ts<40)]);rng['mature'].append(field[ts>=40])
        first.extend(ts[(g>.001)&(g<.999)].tolist());amplitudes.extend(np.abs(neg.numpy()-np.expm1(-4.)*g))
    ginfo.append(dict(seed=int(f.stem),first_interior_step=min(first) if first else None,last_interior_step=max(first) if first else None,peak_pulse=float(max(amplitudes))))
result={'seeds':len(ginfo),'per_start_clock':ginfo,'by_phase':{},'unmodified_tensors':[k for k in base if k!='decoder.6.weight'],'only_modified_columns':[104,32]}
for tag,blocks in rng.items():
    m=np.concatenate(blocks);result['by_phase'][tag]=dict(frames=len(m),clock_min=float(m[:,0].min()),clock_max=float(m[:,0].max()),
        bit_identical_all_arms=int((m[:,1]==0).sum()),max_raw_difference=float(m[:,1].max()),max_bounded_joint_difference_degrees=float(np.rad2deg(m[:,2].max())),
        physically_identical_frames=int((m[:,2]==0).sum()))
result['mature_by_actor']={}
for name,blocks in by_arm.items():
    m=np.concatenate(blocks);result['mature_by_actor'][name]=dict(frames=len(m),bitwise_identical=int((m[:,0]==0).sum()),joint_command_identical=int((m[:,1]==0).sum()),max_abs_raw=float(m[:,0].max()),max_joint_degrees=float(np.rad2deg(m[:,1].max())),within_1e6_raw=int((m[:,0]<=1e-6).sum()),within_001_degree=int((np.rad2deg(m[:,1])<=.001).sum()),degree_percentiles=np.percentile(np.rad2deg(m[:,1]),[50,95,99,99.5,99.9]).tolist())
result['batch_size']=batch
review.dump(D/('native-proof.json' if batch==1 else 'proof.json'),result);print(result['by_phase'])
