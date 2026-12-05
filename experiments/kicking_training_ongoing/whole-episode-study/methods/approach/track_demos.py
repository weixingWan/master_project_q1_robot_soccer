"""Native, sensor-driven trajectory tracking aided by complete scoring demonstrations."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import random
import struct
from zipfile import ZIP_STORED, ZipFile
import numpy as np
import torch
import mechanisms as m
import approach_trials as trials

HERE=Path(__file__).resolve().parent
LIB=HERE/"training-demo-bank.npz"


def prepare():
    manifests=[m.HERE.parent/"kicking-assessment-collection/goals.json",m.OLD/"coverage/goals.json"]
    buckets=defaultdict(list)
    for manifest in manifests:
        for row in json.loads(manifest.read_text())["online"]:
            buckets[(row["seed"]%40%24,"original")].append(m.ROOT/row["trajectory"])
    for p in sorted((m.HERE/"native/launchdata/settle").glob("*.npz")):
        seed=int(p.stem)
        buckets[(seed%40%24,"launch")].append(p)
    rng=random.Random(29581)
    collected=set()
    obs,acts,poses,offsets,refs=[],[],[],[0],[]
    for key,paths in sorted(buckets.items()):
        for source in rng.sample(paths,min(72,len(paths))):
            seed=int(source.stem)
            if seed in collected:
                continue
            row=json.loads(source.with_suffix(".json").read_text())
            assert m.split_for(seed,m.TEACHER_SHA256)=="train" and m.stage_success(row,"kick_upright")
            assert seed not in m.COURSE_SEEDS and seed not in m.pool_seeds("screen")
            collected.add(seed)
            with np.load(source,allow_pickle=False) as f:
                o=f["observations"]
                act=f["raw_actions"]
            k=len(o)
            obs.append(o)
            acts.append(act)
            offsets.append(offsets[-1]+k)
            poses.append(start_features(o[0]))
            refs.append(seed)
    np.savez(LIB,obs=np.concatenate(obs),act=np.concatenate(acts),poses=np.stack(poses),
             offsets=np.array(offsets),ref=np.array(refs))
    m.atomic_json(HERE/"demo-bank-source.json", dict(seeds=refs,lengths=np.diff(offsets).tolist(),
        bank_size=len(refs),by_layout={str(i):sum(s%40%24==i for s in refs) for i in range(24)},
        sources=[str(p) for p in manifests]+["training-only launchdata/settle"],selection_rng=29581))
    print("Training bank",len(refs),"goals",sum(map(len,obs)),"frames",flush=True)


def start_features(o):
    c,s=o[11:13]
    gx,gy=o[9:11]
    return np.array([c*gx-s*gy,s*gx+c*gy,c,s],np.float32)


class Follower:
    def __init__(self,teacher,bank):
        self.teacher=teacher
        self.bank=bank

    def reset(self,name):
        self.name=name
        self.step=0
        self.phase=0
        self.initial_range=None
        self.switches=0
        self.active_ticks=0

    def __call__(self,obs,hist):
        step=self.step
        self.step+=1
        o=obs[0].numpy()
        b=self.bank
        if step==0:
            # Pose is entirely determined by the robot's goal vector and compass.
            # Position errors in meters, nearest heading weighted as 1.8 m/rad.
            error=((b["poses"]-start_features(o))*[1.,1.,1.8,1.8])**2
            self.demono=int(np.argmin(error.sum(1)))
            lo,hi=b["offsets"][self.demono:self.demono+2]
            self.o=b["obs"][lo:hi]
            self.a=b["act"][lo:hi]
        if self.phase>=len(self.a)-1:
            return self.teacher(hist)
        self.active_ticks+=1
        if self.name=="trajectory-replay":
            index=min(step,len(self.a)-1)
            self.phase=index
            return torch.from_numpy(self.a[index].copy()).unsqueeze(0)
        prior=self.phase
        if step:
            lo=prior
            hi=min(prior+5,len(self.a))
            idx=np.arange(lo,hi)
            ref_vec=self.o[lo:hi]
            # A small clock penalty allows sensor-driven phase alignment without
            # skipping a stride or tracking an earlier stance in the next cycle.
            phase_cost=(idx-(prior+1))**2*.07
            tilt=((ref_vec[:,:3]-o[:3])**2).sum(1)
            joints=((ref_vec[:,13:25]-o[13:25])**2).mean(1)
            rates=((ref_vec[:,35:47]-o[35:47])**2).mean(1)
            self.phase=int(idx[np.argmin(phase_cost+5.*tilt+3.*joints+rates)])
        k=self.phase
        if self.name=="trajectory-sensors":
            # Replay the demonstrator's noisy, delayed external measurements
            # while its teacher still reacts to the live 72 balance, joint and
            # previous-action features. All target observations came from
            # complete training goals and obey the native sensor convention.
            if step==0:
                self.sensor_history=hist.clone()
            else:
                self.sensor_history=torch.roll(self.sensor_history,1,dims=1)
            self.sensor_history[0,0]=obs[0]
            self.sensor_history[0,0,6:13]=torch.from_numpy(self.o[k,6:13].copy())
            return self.teacher(self.sensor_history)
        base=self.teacher(hist)
        # Stabilize using the same native observation and the deployed
        # course Actor, adding a bounded deviation toward the scoring action.
        if self.name=="trajectory-blend":
            return .55*base+.45*torch.from_numpy(self.a[k].copy()).unsqueeze(0)
        # Correct joint drift about the target demonstration and preserve a
        # closed-loop fraction of the generalist policy.
        q_error=self.o[k,13:35]-o[13:35]
        v_error=self.o[k,35:57]-o[35:57]
        correction=np.clip(.33*q_error+.12*v_error,-.22,.22)
        return .32*base+.68*torch.from_numpy(self.a[k]+correction).unsqueeze(0)


def init():
    trials.init_native()
    bank={}
    # Uncompressed NumPy members can be paged directly from the private
    # archive; each episode touches only one demonstration's small slice.
    with ZipFile(LIB) as archive, LIB.open("rb") as stream:
        for member in archive.infolist():
            assert member.compress_type==ZIP_STORED
            stream.seek(member.header_offset)
            header=stream.read(30)
            n,e=struct.unpack_from("<HH",header,26)
            stream.seek(n+e,1)
            assert np.lib.format.read_magic(stream)==(1,0)
            shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
            bank[Path(member.filename).stem]=np.memmap(
                LIB,dtype=dtype,mode="r",offset=stream.tell(),shape=shape,
                order="F" if fortran else "C")
    trials.ctl=Follower(m.policy.teacher,bank)
    m.player.policy=trials.ctl


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--build",action="store_true")
    p.add_argument("--arms",nargs="+",choices=["trajectory-replay","trajectory-blend","trajectory-feedback","trajectory-sensors"])
    p.add_argument("--panel",choices=["screen","fresh","verify"],default="screen")
    p.add_argument("--workers",type=int,default=2)
    opt=p.parse_args()
    if opt.build:
        prepare()
    if opt.arms:
        starts=trials.seeds(opt.panel)
        if opt.workers==1:
            init()
            for arm in opt.arms:
                rows=[trials.run((arm,opt.panel,s)) for s in starts]
                print(arm,m.stage_counts(rows),flush=True)
        else:
            with ProcessPoolExecutor(opt.workers,initializer=init,mp_context=multiprocessing.get_context("fork")) as pool:
                for arm in opt.arms:
                    rows=list(pool.map(trials.run,[(arm,opt.panel,s) for s in starts]))
                    print(arm,m.stage_counts(rows),flush=True)
