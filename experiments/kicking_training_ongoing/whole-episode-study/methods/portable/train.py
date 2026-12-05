"""Transfer a neutral/ramped launch into the ordinary teacher-initialized 79x50 Actor."""
import argparse
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml
from expert.collect import atomic_json, split_for
from expert.runtime import ROOT as EXPERT
from q1_soccer.adaptive_train import TEACHER_SHA256
from q1_soccer.models import VisionPolicy
from q1_soccer.stage_objective import stage_success

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LOG=ROOT/"logs"
TEACHER=ROOT/"shared/supermimic/expert/checkpoints/model_17800.pth"


def corpus(use_recovery=False):
    rng=random.Random(4413)
    groups={}
    for manifest in (LOG/"kicking-assessment-collection/goals.json",LOG/"kicking-training-audit-20261205-2216/coverage/goals.json"):
        for row in json.loads(manifest.read_text())["online"]:
            groups.setdefault((row["seed"]%40)%24,set()).add(ROOT/row["trajectory"])
    rows=[]
    for layout,paths in sorted(groups.items()):
        chosen=rng.sample(sorted(paths),min(24,len(paths)))
        rows.extend((p,False,i%7==0) for i,p in enumerate(chosen))
    settled=sorted({p.resolve() for group in ("screen","launchdata") for p in (HERE.parent/"native"/group/"settle").glob("*.npz")})
    if use_recovery:
        settled.extend(sorted((HERE/"recovery-data").glob("*.npz")))
    rng.shuffle(settled)
    rows.extend((p,True,i%7==0) for i,p in enumerate(settled))
    starts=[]; lengths=[]; chunks=[]; provenance=[]; moving_errors=0; position=0
    for path,launch,holdout in rows:
        meta=json.loads(path.with_suffix(".json").read_text())
        assert stage_success(meta,"kick_upright") and split_for(meta["seed"],TEACHER_SHA256)=="train"
        with np.load(path,allow_pickle=False) as d:
            ob=d["observations"].astype(np.float32)
            assert np.array_equal(np.broadcast_to(ob[0],(50,79)),d["initial_history"])
        assert len(ob)>31
        moving=np.max(abs(ob[:,13:79]),axis=1)>1e-7
        moving_errors+=int(moving[0])+int(np.count_nonzero(~moving[1:]))
        starts.append(position);lengths.append(len(ob));chunks.append(ob);position+=len(ob)
        provenance.append(dict(path=str(path.relative_to(ROOT)),seed=meta["seed"],layout=(meta["seed"]%40)%24,settle=launch,holdout=holdout))
    observations=torch.from_numpy(np.concatenate(chunks)).to("cuda")
    return observations,torch.tensor(starts,device="cuda"),torch.tensor(lengths,device="cuda"),provenance,moving_errors


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--name",default="distill")
    p.add_argument("--steps",type=int,default=1100)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--lr",type=float,default=.00008)
    p.add_argument("--anchor",type=float,default=2)
    p.add_argument("--warm",type=Path)
    p.add_argument("--augment",action="store_true",help="Match the feedback law near closed-loop successful histories")
    p.add_argument("--recovery",action="store_true",help="Include verified successful mixed-rollin trajectories")
    a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(551)
    torch.set_float32_matmul_precision("high")
    cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
    target=VisionPolicy(cfg,TEACHER).to("cuda").eval().requires_grad_(False)
    actor=copy.deepcopy(target).requires_grad_(True)
    if a.warm:actor.load_state_dict(torch.load(a.warm,weights_only=True)["actor"])
    obs,starts,lengths,meta,errors=corpus(a.recovery)
    pools={}
    for hold in [True,False]:
        for launch in [True,False]:
            ids=[i for i,r in enumerate(meta) if r["holdout"]==hold and r["settle"]==launch]
            assert ids,(hold,launch)
            pools[hold,launch]=torch.tensor(ids,device="cuda")
    print("episodes",len(meta),"settled",sum(r["settle"] for r in meta),"frames",len(obs),"reset-cue violations",errors,flush=True)
    atomic_json(HERE/f"{a.name}-data.json",dict(episodes=meta,reset_proprio_cue_violations=errors,seed=551,source_teacher_sha256=TEACHER_SHA256,arguments={**vars(a),"warm":str(a.warm)}))
    history_offsets=torch.arange(50,device="cuda")
    def sample(hold,b,perturb=False):
        # Holding, ramping, handoff and ordinary control each get a quarter batch.
        # Two thirds of the trajectories come from the actual closed-loop reference controller.
        ids=[]
        for i in range(4):
            for launch,n in ((True,b//6),(False,b//4-b//6)):
                pool=pools[hold,launch];ids.append(pool[torch.randint(len(pool),(n,),device="cuda")])
        ids=torch.cat(ids)
        lower=torch.tensor([0,6,24,51],device="cuda").repeat_interleave(b//4)
        upper=torch.stack([torch.full_like(ids,6),torch.full_like(ids,24),torch.full_like(ids,51),lengths[ids]]).gather(0,torch.arange(4,device="cuda").repeat_interleave(b//4)[None])[0]
        ticks=(lower+torch.rand(b,device="cuda")*(upper-lower)).long()
        ticks=torch.minimum(ticks,lengths[ids]-1)
        hist=obs[starts[ids,None]+(ticks[:,None]-history_offsets).clamp_min(0)]
        if perturb:
            # Locally perturb only the sensor readings that can drift when a pupil
            # executes a slightly different action. The reset padding is exact.
            valid=(ticks[:,None]>history_offsets)[...,None]
            amp=torch.rand(b,1,1,device="cuda").square()*.45
            scale=hist.new_tensor([.3]*3+[.6]*3+[0.]*7+[.35]*22+[.55]*22+[1.]*22)
            noise=torch.randn(b,1,79,device="cuda")*.45+torch.randn_like(hist)*.25
            hist=hist+valid*amp*scale*noise
            # Heading, goal-vector and camera uncertainty differ across layouts.
            # Apply one heading change consistently throughout a causal excerpt.
            body_angle=torch.randn(b,1,device="cuda")*.13
            c,s=body_angle.cos(),body_angle.sin()
            for left in (6,9,11):
                xy=hist[:,:,left:left+2].clone()
                body_s=s if left==11 else -s
                hist[:,:,left]=c*xy[:,:,0]-body_s*xy[:,:,1]
                hist[:,:,left+1]=body_s*xy[:,:,0]+c*xy[:,:,1]
        with torch.no_grad():labels=target(hist)*((ticks-5)/25.).clamp(0,1)[:,None]
        return hist,labels,ticks
    val=[sample(True,a.batch,a.augment and i%2==1) for i in range(12)]
    opt=torch.optim.AdamW([{"params":actor.encoder.parameters(),"lr":a.lr*.40},{"params":actor.decoder.parameters(),"lr":a.lr}],weight_decay=0.)
    best=float("inf")
    for i in range(a.steps+1):
        if i%100==0 or i==a.steps:
            with torch.no_grad():
                err=torch.stack([((actor(x)-y)**2).reshape(4,-1).mean(1) for x,y,t in val]).mean(0).sqrt().cpu().tolist()
            score=sum(err[:3])+a.anchor*err[3]
            print(i,"hold/ramp/handoff/cruise RMSE",err,flush=True)
            if score<best or i==a.steps:
                checkpoint=dict(format="primebot_supermimic_soccer_v1",actor={k:v.detach().cpu() for k,v in actor.state_dict().items()},teacher_sha256=TEACHER_SHA256,gradient_steps=i,heldout_rmse=err)
                if score<best:
                    best=score
                    torch.save(checkpoint,HERE/f"{a.name}.pt")
                if i==a.steps:torch.save(checkpoint,HERE/f"{a.name}-last.pt")
        if i==a.steps:break
        x,y,t=sample(False,a.batch,a.augment)
        err=(actor(x)-y).square().mean(-1)
        loss=(err*torch.where(t>=30,a.anchor,1.)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()


if __name__=="__main__":
    main()
