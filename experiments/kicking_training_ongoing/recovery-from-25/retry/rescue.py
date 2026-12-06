"""Intervene only after an observed first touch in failed training episodes."""
import json
import numpy as np
import torch
from panel import HERE,INCUMBENT,LOGS,collect,starts,dump,run
from q1_soccer.play import StudentPlayback

modes=["brace","chase","soft-brace","unwind","damp","search"]
class Retry:
    def __init__(self,base,scale,donor):
        self.base=base;self.scale=torch.tensor(scale);self.donor=donor
    def start(self,mode,begin):
        self.i=0;self.mode=mode;self.begin=begin;self.memory=None
    def __call__(self,o,h):
        t=.02*self.i-self.begin;self.i+=1
        out=self.base(o,h)
        if t<0:return out
        if self.mode=="chase" and t<16.:
            # Use delivered ball sightings and the goal/compass to retain its location
            # after a weak release. The environment and its camera stream are unchanged.
            if self.memory is None:self.memory=h.clone()
            else:self.memory=torch.roll(self.memory,1,dims=1)
            self.memory[:,0]=o
            obs=h[0].numpy()
            seen=np.flatnonzero(obs[::2,8]>.5)*2
            if len(seen)>=2 and seen[0]<=30:
                ii=seen[:4];dx=obs[ii,6:8]-obs[ii,9:11]
                c,s=obs[ii,11],obs[ii,12]
                world=np.median(np.stack([c*dx[:,0]-s*dx[:,1],s*dx[:,0]+c*dx[:,1]],1),axis=0)
                c,s=obs[0,11:13];b=np.array([c*world[0]+s*world[1],-s*world[0]+c*world[1]])+obs[0,9:11]
                u=obs[0,9:11]-b;b+=.25*u/max(float(np.linalg.norm(u)),.1)
                self.memory[0,0,6:8]=torch.as_tensor(b);self.memory[0,0,8]=1.
            return self.base(o,self.memory)
        if self.mode=="search":return self.donor(o,h) if t<8. else out
        if t>=.7:return out
        # Smooth the new load on the planted leg after the foot hits the ball.
        w=min(1.,(t+.02)/.10,max(0.,(.7-t)/.20))
        if w<=0:return out
        original=out.clamp(-1.,1.)
        if self.mode=="damp":
            delta=(-.16*o[:,35:47]/self.scale[:12]).clamp(-.35,.35)
            out[:,:12]=original[:,:12]+w*delta
        elif self.mode=="unwind":
            out[:,12:16]=original[:,12:16]*(1.-.8*w)
        else:
            a=.60 if self.mode=="brace" else .27
            pose=(o[:,13:25]/self.scale[:12]).clamp(-1.,1.)
            out[:,:12]=original[:,:12]*(1.-a*w)+a*w*pose
        return out

def worker(shard):
    torch.set_num_threads(1)
    player=StudentPlayback(INCUMBENT,reset_mode="default").player
    donor=StudentPlayback(LOGS/"kicking-full-goal-20261206/steering/routed-affine.pt",reset_mode="default").player.policy
    policy=Retry(player.policy,player.action_scale,donor);player.policy=policy
    for i,(layout,st) in enumerate(starts("retry-fit")):
        base=json.loads((HERE/"retry-fit/parent"/f"{st['seed']}.json").read_text())
        if i%2!=shard or not base["bouts"] or base["success"] or base["early_goalward_travel_m"]>.26:continue
        # Multiple matched policies share exactly the incumbent's executed prefix.
        begin=base["first_touch_s"]+.06
        if base["steps"]*.002<=begin:continue
        dest=HERE/"matched"/str(st["seed"]);dest.mkdir(parents=True,exist_ok=True)
        for mode in modes:
            file=dest/(mode+".json")
            if file.exists():
                if json.loads(file.read_text())["success"]:break
                continue
            policy.start(mode,begin);r,data=collect(player,layout,st,True)
            assert base["first_touch_s"]==r["first_touch_s"]
            with np.load(HERE/"retry-fit/parent"/f"{st['seed']}.npz") as p:
                k=int(np.ceil(begin/.02))
                assert np.array_equal(p["observations"][:k+1],data["observations"][:k+1])
            dump(file,dict(**r,intervention=mode,start_time_s=begin,identical_prefix=k+1))
            if r["success"]:
                np.savez_compressed(dest/"rescued.npz",**data)
                print(st["seed"],mode,"GOAL",len(r["bouts"]),flush=True);break
            print(st["seed"],mode,r["terminal_cause"],len(r["bouts"]),flush=True)
if __name__=="__main__":
    run("retry-check","retry-phase-soft",HERE/"retry-phase-soft.pt")
    for k in (0,1):worker(k)
