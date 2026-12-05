"""Whole-episode trials of observation, movement and strike mechanisms in native Q1 soccer."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import random
import numpy as np
import torch
import yaml
from expert.collect import atomic_json, split_for
from expert.control import BoundedSoccerPlayer
from expert.dataset import validate_arrays
from expert.runtime import ROOT as EXPERT
from q1_soccer.adaptive_train import COURSE_SEEDS, TEACHER_SHA256
from q1_soccer.models import VisionPolicy
from q1_soccer.rollout import _episode, PERTURBED_RESET_PROTOCOL
from q1_soccer.stage_objective import stage_success
from q1_soccer.stage_selection import stage_counts

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/"kicking-training-audit-20261205-2216"
ARMS={
    "teacher":"Unmodified course Actor",
    "settle":"Ramp from standing PD targets to the teacher's joint targets over the first 0.6 seconds",
    "crouch":"Lower the center of mass with a bilateral hip, knee and ankle offset",
    "action-filter":"Damp rhythmic oscillations by blending each requested action with the previous executed one",
    "short-range":"Compress the measured ball range to 55% in the policy's internal features",
    "goal-scale":"Scale the usual goal vector to 35% to reduce urgency of the approach",
    "body-frame":"Remove absolute compass heading while preserving body-relative ball and goal directions",
    "ball-memory":"Carry measured ball positions through occlusions using odometry and the last 0.6 s of sightings",
    "search-waypoint":"Steer toward the observed goal while searching for a lost ball",
    "behind-ball":"Approach a point behind a visible ball, on the line through the goal",
    "foot-line":"Bias the lateral approach to place the ball in the right foot's path",
    "side-skill":"Choose the original or mirrored native gait using the previously learned bearing rule",
    "goal-opening":"Use the start of a successful recorded approach, then hand control to the teacher",
    "tilt-brake":"Reduce the lower-body stride in proportion to measured tilt",
}
ARMS.update({
    "ramp-only":"Release the teacher smoothly from the first step without a neutral hold",
    "hold-only":"Allow a brief physical settling period and then hand over immediately",
    "soft-stride":"Reduce the teacher's normalized joint action amplitude to 70% throughout",
    "launch-side-skill":"Settle before choosing the gait according to the observed start bearing",
    "launch-foot-line":"Settle before applying lateral foot alignment",
    "launch-behind-ball":"Settle before following a waypoint behind the ball",
    "launch-ball-memory":"Settle before carrying previous ball sightings through occlusion",
    "launch-short-range":"Settle before using the compressed internal ball range",
    "launch-goal-scale":"Settle before reducing the internal goal-vector scale",
})
STATIC={"crouch","short-range","goal-scale","body-frame","soft-stride"}
BASES={"screen":3_670_000,"confirm":3_672_000,"launchdata":3_680_000,"transfer":8_950_000}


def pool_seeds(panel):
    base=BASES[panel]
    starts=[]
    if panel=="transfer": return list(range(base,base+120))
    for batch in range(8 if panel=="launchdata" else 1):
        for layout in range(24):
            seed=base+1000*batch+layout
            while split_for(seed,TEACHER_SHA256)!="train":
                seed+=40
            starts.append(seed)
    assert len(set(starts))==len(starts) and set(starts).isdisjoint(COURSE_SEEDS)
    return starts


def make_openings():
    # One feature and action sequence per complete, verified training demonstration.
    sources=json.loads((HERE.parent/"kicking-assessment-collection/goals.json").read_text())["online"]
    sources+=json.loads((OLD/"coverage/goals.json").read_text())["online"]
    groups={}
    for row in sources:
        groups.setdefault((row["seed"]%40)%24,[]).append(row)
    rng=random.Random(31337)
    features,actions=[],[]
    for rows in groups.values():
        for row in rng.sample(rows,min(32,len(rows))):
            p=ROOT/row["trajectory"]; m=json.loads(p.with_suffix(".json").read_text())
            assert split_for(m["seed"],TEACHER_SHA256)=="train" and stage_success(m,"kick_upright")
            with np.load(p,allow_pickle=False) as d:
                if len(d["raw_actions"])<50: continue
                features.append(d["observations"][0,9:13]); actions.append(d["raw_actions"][:50])
    np.savez_compressed(HERE/"openings.npz",features=np.stack(features),actions=np.stack(actions))


def static_policy(name, config, teacher):
    policy=VisionPolicy(config)
    policy.load_state_dict(teacher.state_dict())
    with torch.no_grad():
        scale=torch.ones(79); offset=torch.zeros(79)
        if name=="short-range":
            scale[6:8]=.55
        elif name=="goal-scale":
            scale[9:11]=.35
        elif name=="body-frame":
            scale[11:13]=0.;offset[11]=1.
        encoder=policy.encoder[0]; decoder=policy.decoder[0]
        encoder.bias.add_(encoder.weight.reshape(-1,50,79).sum(1)@offset)
        decoder.bias.add_(decoder.weight[:,:79]@offset)
        encoder.weight.reshape(-1,50,79).mul_(scale);decoder.weight[:,:79].mul_(scale)
        if name=="crouch":
            # In radians these offsets are −.066, +.108 and −.0455 per leg.
            policy.decoder[-1].bias[[0,6]]-=.06
            policy.decoder[-1].bias[[3,9]]+=.12
            policy.decoder[-1].bias[[4,10]]-=.07
        elif name=="soft-stride":
            policy.decoder[-1].weight.mul_(.7);policy.decoder[-1].bias.mul_(.7)
    return policy.eval()


class Controller:
    def __init__(self, teacher, mirrored, openings, static):
        self.teacher,self.mirrored,self.openings,self.static=teacher,mirrored,openings,static

    def reset(self,name):
        self.name=name
        self.tick=0

    def __call__(self,obs,hist):
        name=self.name;step=self.tick;self.tick+=1
        if name.startswith("launch-"):
            return self.action(name[7:],obs,hist,step)*min(1.,max(0.,(step-5)/25.))
        return self.action(name,obs,hist,step)

    def action(self,name,obs,hist,step):
        if name=="teacher" or name in self.static:
            return self.static.get(name,self.teacher)(hist)
        o=obs[0]
        if name=="side-skill":
            if step==0:
                b=float(o[10]/torch.linalg.vector_norm(o[9:11]))
                self.active=self.mirrored if b<=-.8681808412075043 else self.teacher
            return self.active(hist)
        if name in ("settle","ramp-only","hold-only","action-filter","tilt-brake","goal-opening"):
            action=self.teacher(hist)
            if name=="settle":
                return action*min(1.,max(0.,(step-5)/25.))
            if name=="ramp-only":
                return action*min(1.,step/25.)
            if name=="hold-only":
                return action*float(step>=5)
            if name=="action-filter":
                return .62*action+.38*obs[:,57:79]
            if name=="tilt-brake":
                lean=float(torch.linalg.vector_norm(o[:2]))
                action[:,:12]*=max(.40,1.-1.5*max(lean-.08,0.))
                return action
            if step==0:
                x=self.openings["features"]-o[9:13].numpy()
                self.opening=self.openings["actions"][np.argmin((x*x*np.array([.16,.16,1.,1.])).sum(1))]
            if step<45:
                strength=min(1.,(45-step)/12.)
                return (1-strength)*action+strength*torch.from_numpy(self.opening[step]).unsqueeze(0)
            return action
        h=hist.clone(); view=h[0]; original=hist[0]
        ball=original[:,6:8]
        goal=original[:,9:11]
        if name=="ball-memory":
            valid=original[:,8]>.5
            if valid.any():
                xy=ball-goal;c,s=original[:,11],original[:,12]
                world=torch.stack((c*xy[:,0]-s*xy[:,1],s*xy[:,0]+c*xy[:,1]),1)
                frames=torch.arange(len(view))
                recent=torch.where(valid,frames,len(view)).flip(0).cummin(0).values.flip(0)
                seen=(recent<50)&(recent-frames<=30)&~valid
                past=world[recent.clamp_max(49)]
                projected=torch.stack((c*past[:,0]+s*past[:,1],-s*past[:,0]+c*past[:,1]),1)+goal
                view[seen,6:8]=projected[seen];view[seen,8]=1
        elif name=="search-waypoint":
            lost=original[:,8]<.5
            direction=goal/torch.linalg.vector_norm(goal,dim=1,keepdim=True).clamp_min(.1)
            view[lost,6:8]=1.1*direction[lost];view[lost,8]=1
        elif name=="behind-ball":
            direction=torch.nn.functional.normalize(goal-ball,dim=1)
            strength=(torch.linalg.vector_norm(ball,dim=1)-.45).clamp(0.,.38)
            view[:,6:8]-=direction*strength[:,None]*original[:,8:9]
        elif name=="foot-line":
            view[:,7]+=.13*original[:,8]
        else:
            raise ValueError(name)
        return self.teacher(h)


def init_worker(arms=()):
    global policy,player
    torch.set_num_threads(1)
    config=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
    teacher=VisionPolicy(config,ROOT/"shared/supermimic/expert/checkpoints/model_17800.pth").eval()
    required={name.removeprefix("launch-") for name in arms} if arms else set(ARMS)
    mirrored=None
    if "side-skill" in required:
        mirrored=VisionPolicy(config).eval()
        mirrored.load_state_dict(torch.load(OLD/"mirrored-teacher.pt",weights_only=True,map_location="cpu"))
    static={name:static_policy(name,config,teacher) for name in STATIC & required}
    opening={}
    if "goal-opening" in required:
        with np.load(HERE/"openings.npz") as f:
            opening={k:f[k] for k in f.files}
    policy=Controller(teacher,mirrored,opening,static)
    # BoundedSoccerPlayer expects an nn.Module during initialization.
    player=BoundedSoccerPlayer(seed=0,reset_mode="default",training_spawns=False,
                               policy=torch.nn.Identity())
    player.policy=policy


def collect(task):
    name, panel, seed=task
    folder=HERE/"native"/panel/name;folder.mkdir(exist_ok=True,parents=True)
    meta=folder/f"{seed}.json"
    if meta.exists(): return json.loads(meta.read_text())
    policy.reset(name)
    arrays,row=_episode((seed,None,True,False,PERTURBED_RESET_PROTOCOL),player=player)
    if panel!="transfer" and stage_success(row,"kick_upright"):
        row.update(split="train",training_source="perturbed",collecting_actor=name)
        validate_arrays(arrays,row)
        path=folder/f"{seed}.npz"
        with path.with_suffix(".tmp").open("wb") as stream:np.savez_compressed(stream,**arrays)
        path.with_suffix(".tmp").replace(path)
    atomic_json(meta,row)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--panel",choices=BASES,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS));p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    if not (HERE/"openings.npz").is_file():make_openings()
    seeds=pool_seeds(args.panel)
    # Each arm is assessed on identical offsets and all 24 layouts, including ±60 degrees.
    protocol_id=hashlib.sha256(",".join(args.arms).encode()).hexdigest()[:8]
    atomic_json(HERE/f"protocol-{args.panel}-{protocol_id}.json",dict(arms={a:ARMS[a] for a in args.arms},seeds=seeds,
                reset=PERTURBED_RESET_PROTOCOL,selection="Fresh whole-episode goals, all six heading/distance extremes, contact and falls. Never use course rows for training."))
    def evaluate(mapper):
        for name in args.arms:
            rows=list(mapper(collect,[(name,args.panel,seed) for seed in seeds]))
            print(name,stage_counts(rows),flush=True)
    if args.workers==1:
        init_worker(args.arms)
        evaluate(map)
    else:
        with ProcessPoolExecutor(args.workers,initializer=init_worker,initargs=(args.arms,),mp_context=multiprocessing.get_context("fork")) as pool:
            evaluate(pool.map)
