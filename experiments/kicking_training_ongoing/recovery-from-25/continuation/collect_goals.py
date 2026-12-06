"""Preserve complete scored training episodes from reset, including exact causal history and actions."""
import math
from pathlib import Path
import sys
import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from expert.collect import EpisodeBuilder,split_for
from expert.dataset import validate_arrays
from q1_soccer.play import StudentPlayback
from search import Action,ARMS,training_cases,D,BASE,SHA,TEACHER,digest,dump,read

def main():
    torch.set_num_threads(1);assert digest(BASE)==SHA
    table={str(r['seed']):r for r in training_cases()};chosen=read(D/'fit.json')['chosen_arms']
    out=D/'whole-goals';out.mkdir(exist_ok=True)
    p=StudentPlayback(BASE,reset_mode='default').player;ctrl=Action(p.policy);p.policy=ctrl
    index=[]
    for k,arm in sorted(chosen.items()):
        old=table[k];f=out/(k+'.npz');meta=f.with_suffix('.json')
        assert split_for(int(k),TEACHER)=='train'
        if not meta.exists():
            initial=old['initial_conditions'];st=dict(case_id='training-continuation',seed=int(k),position_offset_xy_m=initial['position_offset_xy_m'],yaw_offset_deg=initial['yaw_offset_deg'])
            onset,duration,amp=ARMS[arm];builder=None;original=p.step
            def observe(*args,**kwargs):
                nonlocal builder
                if builder is None:builder=EpisodeBuilder(p)
                if p.physics_steps%p.decimation==0:
                    # Use the same operations/order as the original floating-point search.
                    t=(p.physics_steps*p.model.opt.timestep-old['first_touch_s']-onset)/duration
                    ctrl.strength=amp*math.sin(math.pi*t)**2 if 0<t<1 else 0.
                return original(*args,**kwargs,on_control=builder.on_control,on_physics=builder.on_physics)
            p.step=observe
            try:row=_kicking_episode(p,fixed_cases()[old['layout']],st,duration_s=60.)
            finally:p.step=original
            expected=read(D/'train'/k/'done.json')['records'][arm]
            assert row['verified_success'] and row['steps']==expected['steps'] and row['first_touch_s']==expected['first']
            assert abs(row['post_touch_progress_m']-expected['post'])<1e-7
            arrays,labels=builder.finish('goal')
            assert labels['verified_success'] and labels['policy_imitation_eligible']
            labels.update(split='train',seed=int(k),layout=old['layout'],base_case_index=old['layout'],reset_protocol='course_v3_ball_offset',collecting_actor='protected-25 plus training-only timed '+arm,origin_sha256=SHA,teacher_sha256=TEACHER)
            validate_arrays(arrays,labels)
            with f.with_suffix('.part').open('wb') as stream:np.savez_compressed(stream,**arrays)
            f.with_suffix('.part').replace(f);dump(meta,dict(**labels,instructor=row,uncorrected_terminal=old['terminal_cause']))
        m=read(meta);index.append(dict(seed=int(k),arm=arm,layout=old['layout'],file=f.name,bytes=f.stat().st_size,uncorrected_terminal=old['terminal_cause'],duration_s=m['instructor']['steps']*.002))
        print(k,arm,index[-1]['duration_s'],flush=True)
    dump(out/'manifest.json',dict(total=len(index),episodes=index,source='instructor EpisodeBuilder; full native rollout; training only; privileged timing of demonstrator is never used by submitted actor'))
if __name__=='__main__':main()
