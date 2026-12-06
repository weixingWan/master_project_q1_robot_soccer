"""Train and verify a discrete library of coherent feedback motions on training episodes."""
import sys
from pathlib import Path
import numpy as np
import torch
from expert.dataset import observation_history
from motion_policy import MotionPolicy,features
D=Path(__file__).resolve().parent
C=D.parents[1]/'kicking-close-from28'
sys.path.insert(0,str(C))
from study import read,dump,BASE,stats,starts,prev,model,run_episode
from bank.policy import parent_net
def normalize(path,maximum):
    m=read(path.with_suffix('.json'))
    with np.load(path) as z:
        o=z['observations'] if 'observations' in z else z['obs']
        u=z['actions'] if 'actions' in z else z['raw_actions'] if 'raw_actions' in z else z['raw']
        size=min(maximum,len(u))
        assert np.max(np.abs(o[1:size,57:79]-u[:size-1].clip(-1,1)))<2e-5
        init=z['initial_history'] if 'initial_history' in z else np.repeat(o[0:1],50,axis=0)
        return m,o[:size],u[:size].clip(-1,1),init

def learn(mode):
    actor=torch.load(BASE,weights_only=True,map_location='cpu')['actor']
    net=parent_net(actor)
    files=[]
    if mode in ('near','broad'):
        for a in ['whole/runs/demonstrate/original','balance/runs/learn-close/original','approach/runs/fit/original']:
            for f in sorted((C/a).glob('*.npz')):
                r=read(f.with_suffix('.json'))
                if r['first_strike'] and r['layout'] in (4,5) and not r['fall']:
                    files.append((f,int(r['first_touch_s']/.02)+55))
    if mode=='broad':
        for r in read(C/'bank/fit.json')['sources']:
            files.append((C.parent/r['path'],int(r['first'])+70))
    items=[];seen=set();obs=[];src=[]
    for f,end in files:
        if f.stem in seen:continue
        seen.add(f.stem)
        m,o,u,init=normalize(f,end)
        # One motion per saved scoring trajectory. Mixing action programs makes
        # a dynamically inconsistent reference when the stepping foot changes.
        nominal=[]
        with torch.inference_mode():
            for i in range(0,len(o),32):
                hist=np.stack([observation_history(o,j,init) for j in range(i,min(i+32,len(o)))])
                nominal.append(net(torch.from_numpy(hist).float()).clamp(-1,1))
        items.append(dict(u=torch.tensor(u,dtype=torch.float32),cues=torch.tensor(o[:,6:13]),nominal=torch.cat(nominal)))
        obs.append(features(o[0]).tolist());src.append(str(f))
    pack=dict(actor=actor,motions=items,features=obs,width=[.13,.13,.16,.16,.16],gain=.85,fade=20)
    torch.save(pack,D/(mode+'.pt'))
    dump(D/(mode+'-fit.json'),dict(sources=src,frames=sum(len(q['u']) for q in items)))
    print(mode,len(items),flush=True)

class Bridge(torch.nn.Module):
    def __init__(self,c):super().__init__();self.ctrl=c
    def forward(self,o,h):return self.ctrl.action(o[0],h[0])[None]

def run(mode,tag,panel):
    pack=torch.load(D/(mode+'.pt'),weights_only=True,map_location='cpu')
    p,_=model(BASE);ctrl=MotionPolicy(pack)
    gain={'single':0.,'feedback':.85,'soft':.32,'strong':1.25}[tag];ctrl.gain=gain
    p.policy=Bridge(ctrl)
    out=D/panel/(mode+'-'+tag);out.mkdir(parents=True,exist_ok=True)
    if panel=='self':
        f=Path(read(D/(mode+'-fit.json'))['sources'][0]);m=read(f.with_suffix('.json'));s=m['initial_conditions']
        pairs=[(m['layout'],dict(seed=m['seed'],case_id='private',yaw_offset_deg=s['yaw_offset_deg'],position_offset_xy_m=s['position_offset_xy_m']))]
    else:
        prev.prior.PANELS.update({'motion-near':(26_250_000,[4,5]*10,'train'),'motion-broad':(26_280_000,list(range(24))*2,'train'),
                                  'motion-confirm':(26_305_000,list(range(24))*2+[4,5]*4,'train')})
        pairs=starts(panel)
    rows=[]
    for l,s in pairs:
        f=out/(str(s['seed'])+'.json')
        if not f.exists():dump(f,run_episode(p,ctrl,l,s))
        rows.append(read(f))
    dump(out/'summary.json',stats(rows));print(panel,tag,stats(rows),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='learn':learn(sys.argv[2])
    else:run(*sys.argv[1:])
