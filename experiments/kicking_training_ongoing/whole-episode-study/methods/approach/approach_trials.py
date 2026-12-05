"""Train-only whole-episode trials of an observation-based approach and striking supervisor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mechanisms as m

HERE=Path(__file__).resolve().parent
DESCRIPTIONS={
    "settle":"Unchanged launch with the course Actor",
    "early-runup":"Increase the effective visible ball distance in the first 1.6 seconds of a medium/close start to elicit approach gait",
    "drive-through":"Add an onward target behind the visible ball in goal direction during near/medium starts",
    "turn-runup":"Walk to a point 1.15 m behind the ball, then turn and approach through it",
    "reacquire":"Retain a recent world-referenced ball sighting through longer occlusion, then aim through the ball"
}


class Approach:
    def __init__(self,teacher):
        self.teacher=teacher

    def reset(self,name):
        self.name=name
        self.step=0
        self.seen=-1
        self.initial_range=None
        self.stage="stage"
        self.staged_at=None
        self.switches=0
        self.active_ticks=0
        self.buf=None
        self.world=None

    def __call__(self,obs,hist):
        step=self.step
        self.step+=1
        ramp=min(1.,max(0.,(step-5)/25.))
        if self.name=="settle" or (self.name=="early-runup" and step>=130):
            return self.teacher(hist)*ramp
        o=obs[0].numpy()
        f=obs[0].clone()
        g=o[9:11]
        c,s=o[11:13]
        rot=np.array([[c,-s],[s,c]])
        visible=o[8]>.5
        if visible:
            b=o[6:8]
            w=rot@(b-g)
            self.world=w.copy()
            self.seen=step
            if self.initial_range is None:
                self.initial_range=float(np.linalg.norm(b))
        recent=self.world is not None and step-self.seen<=125
        use=self.initial_range is not None and self.initial_range<2.50
        if use and (visible or (recent and self.name in ("reacquire","turn-runup"))):
            b=o[6:8].copy() if visible else rot.T@self.world+g
            r=float(np.linalg.norm(b))
            unit=(g-b)/max(.10,float(np.linalg.norm(g-b)))
            if self.name=="early-runup" and step<80:
                strength=min(1.,max(0.,(80-step)/18.))
                b=b*min(3.,1.+strength*max(0.,2.75/max(r,.1)-1.))
            elif self.name in ("drive-through","reacquire"):
                b=b+.55*unit
            elif self.name=="turn-runup":
                waypoint=b-1.15*unit
                if self.stage=="stage" and (np.linalg.norm(waypoint)<.36 or step>180):
                    self.stage="strike"
                    self.staged_at=step
                    self.switches+=1
                b=waypoint if self.stage=="stage" else b+.45*unit
            f[6:8]=torch.from_numpy(b)
            f[8]=1.
            self.active_ticks+=1
        if self.buf is None:
            self.buf=hist.clone()
        else:
            self.buf=torch.roll(self.buf,1,dims=1)
        self.buf[0,0]=f
        return self.teacher(self.buf)*ramp


def init_native():
    torch.set_num_threads(1)
    config=m.yaml.safe_load((m.EXPERT/"configs/Q1.yaml").read_text())
    teacher=m.VisionPolicy(config,m.ROOT/"shared/supermimic/expert/checkpoints/model_17800.pth").eval()
    m.policy=SimpleNamespace(teacher=teacher)
    m.player=m.BoundedSoccerPlayer(seed=0,reset_mode="default",training_spawns=False,policy=torch.nn.Identity())


def init():
    global ctl
    init_native()
    ctl=Approach(m.policy.teacher)
    m.player.policy=ctl


def run(args):
    name,panel,seed=args
    folder=HERE/panel/name
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f"{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    ctl.reset(name)
    a,row=m._episode((seed,None,True,False,m.PERTURBED_RESET_PROTOCOL),player=m.player)
    obs=a["observations"]
    xy=a["qpos"][:,:2]
    ball=a["qpos"][:,29:31]
    dist=np.linalg.norm(xy-ball,axis=1)
    near=np.flatnonzero(dist<.32)
    visible=np.flatnonzero(obs[:,8]>.5)
    row.update(ever_seen=bool(len(visible)),first_seen_s=float(visible[0]*.02) if len(visible) else None,
               min_distance_m=float(dist.min()),near_s=float(len(near)*.02),at_1s=float(dist[min(50,len(dist)-1)]),
               at_3s=float(dist[min(150,len(dist)-1)]),at_8s=float(dist[min(400,len(dist)-1)]),
               xy_end=xy[-1].tolist(),ball_end=ball[-1].tolist(),dist_moved=float(np.linalg.norm(xy[-1]-xy[0])),
               observed_start_range=ctl.initial_range,active_ticks=ctl.active_ticks,stage_switches=ctl.switches)
    if hasattr(ctl,"demono"):
        row.update(demonstration_seed=int(ctl.bank["ref"][ctl.demono]),last_reference_step=ctl.phase)
    if panel!="transfer" and m.stage_success(row,"kick_upright"):
        assert m.split_for(seed,m.TEACHER_SHA256)=="train"
        row.update(split="train",training_source="perturbed",collecting_actor=name)
        m.validate_arrays(a,row)
        archive=path.with_suffix(".npz")
        with archive.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream,**a)
        archive.with_suffix(".tmp").replace(archive)
    m.atomic_json(path,row)
    return row


def seeds(panel):
    if panel=="transfer":
        result=[]
        for cohort in range(3):
            for i in range(40):
                s=8_960_000+10_000*cohort+i
                while m.split_for(s,m.TEACHER_SHA256)!="test":
                    s+=40
                result.append(s)
        assert len(set(result))==120 and set(result).isdisjoint(m.COURSE_SEEDS)
        return result
    if panel=="screen":
        return m.pool_seeds("screen")
    base={"verify":3_702_000,"fresh":3_700_000}[panel]
    result=[]
    for i in range(24):
        s=base+i
        while m.split_for(s,m.TEACHER_SHA256)!="train":
            s+=40
        result.append(s)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--panel",choices=["screen","verify","fresh","transfer"],default="screen")
    p.add_argument("--arms",nargs="+",choices=DESCRIPTIONS,required=True)
    p.add_argument("--workers",type=int,default=2)
    opt=p.parse_args()
    starts=seeds(opt.panel)
    m.atomic_json(HERE/f"protocol-{opt.panel}.json",dict(designs=DESCRIPTIONS,seeds=starts,source=("Hash-held-out test split, three complete independent 40-case cohorts; assessment only" if opt.panel=="transfer" else "Train-split perturbed whole episodes, no official assessment starts"),success="Verified upright goal with observed contact"))
    if opt.workers==1:
        init()
        # Interleaving preserves a paired interim estimate at any interruption.
        for seed in starts:
            for arm in opt.arms:
                run((arm,opt.panel,seed))
        for arm in opt.arms:
            rows=[run((arm,opt.panel,s)) for s in starts]
            print(arm,m.stage_counts(rows),flush=True)
    else:
        with ProcessPoolExecutor(opt.workers,initializer=init,mp_context=multiprocessing.get_context("fork")) as pool:
            for arm in opt.arms:
                rows=list(pool.map(run,[(arm,opt.panel,s) for s in starts]))
                print(arm,m.stage_counts(rows),flush=True)
