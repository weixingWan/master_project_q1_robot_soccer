"""Keep full first-kick rescues and successful incumbent controls from training starts."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from expert.collect import EpisodeBuilder,split_for
from expert.dataset import validate_arrays
from evaluate_q1 import fixed_cases
from course_evaluation.runner import _kicking_episode
from q1_soccer.play import StudentPlayback
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from evaluate import START,prior,read,dump,digest
R=D.parent
panels={
 'runs/screen':('starting',{'posture-full':'arms/posture-full.pt','inside-feedback':'combined/inside-feedback.pt','brace-aim':'combined/brace-aim.pt','vision-direct':'vision/strong.pt'}),
 'balance/runs/select':('parent',{'reused':'balance/reused.pt','pre-release-damp':'balance/pre-release-damp.pt'}),
 'balance/runs/all-layout':('parent',{'reused':'balance/reused.pt','pre-release-damp':'balance/pre-release-damp.pt'}),
 'strike/runs/confirmation':('parent',{'soft-inside':'strike/soft-inside.pt'}),
 'search/search-fit':('unchanged',{'sag-back':'search/sag-back.pt','swing-support':'search/swing-support.pt','learned-2':'search/learned-2.pt'}),
 'runs/arm-fit':('starting',{'posture-full':'arms/posture-full.pt','counter-swing-full':'arms/counter-swing-full.pt','posture-soft':'arms/posture-soft.pt'}),
}
def first(r):
    return r.get('first_strike',r.get('first_bout_goal',False))
def choose():
    selected={}
    for folder,(base,choices) in panels.items():
        path=R/folder
        if folder.startswith('strike') and not (path/base).exists():base='incumbent' if (path/'incumbent').exists() else 'base'
        assert (path/base).exists(),str(path/base)
        for f in (path/base).glob('[0-9]*.json'):
            b=read(f);seed=b['seed']
            assert split_for(seed,prior.TEACHER)=='train' and not 20261103<=seed<20261143
            possible=[]
            if first(b):possible=[(START,b)]
            else:
                for tag,source in choices.items():
                    fn=path/tag/f.name
                    if not fn.exists():continue
                    c=read(fn)
                    if first(c) and not c['fall']:
                        possible.append((R/source,c))
            if not possible:continue
            ck,r=min(possible,key=lambda v:v[1]['steps'])
            selected[seed]=(str(ck.relative_to(R)),str(path.relative_to(R)),r,b['terminal_cause'],first(b))
    return selected
def main():
    torch.set_num_threads(1)
    idx,parts=map(int,sys.argv[1:])
    selected=choose();out=D/'goals';out.mkdir(exist_ok=True)
    grouped=defaultdict(list)
    for i,seed in enumerate(sorted(selected)):
        if i%parts==idx:grouped[selected[seed][0]].append((seed,selected[seed]))
    for ck,items in grouped.items():
        p=None
        for seed,(_,panel,expected,base_cause,preserve) in items:
            outmeta=out/(str(seed)+'.json')
            if outmeta.exists():continue
            if p is None:p=StudentPlayback(R/ck,reset_mode='default').player
            b=None;initial=expected['initial_conditions'];origin=p.step
            def capture(*args,**kwargs):
                nonlocal b
                if b is None:b=EpisodeBuilder(p)
                return origin(*args,**kwargs,on_control=b.on_control,on_physics=b.on_physics)
            p.step=capture
            st=dict(seed=seed,case_id=expected['case_id'],position_offset_xy_m=initial['position_offset_xy_m'],yaw_offset_deg=initial['yaw_offset_deg'])
            try:r=_kicking_episode(p,fixed_cases()[expected['layout']],st,duration_s=60.)
            finally:p.step=origin
            assert r['verified_success'] and not r['fall'] and all(r[k]==expected[k] for k in ('first_touch_s','terminal_cause','steps','post_touch_progress_m'))
            arrays,labels=b.finish('goal')
            assert labels['policy_imitation_eligible'] and labels['verified_success']
            labels.update(split='train',seed=seed,base_case_index=expected['layout'],starting_terminal=base_cause,preserved_starting_first_strike=bool(preserve),first_strike=True,source_checkpoint=ck,source_sha256=digest(R/ck),instructor_episode=r,source_panel=panel,teacher_sha256=prior.TEACHER)
            validate_arrays(arrays,labels)
            file=outmeta.with_suffix('.npz')
            with file.with_suffix('.part').open('wb') as stream:np.savez_compressed(stream,**arrays)
            file.with_suffix('.part').replace(file);dump(outmeta,labels)
    print(idx,len(list(out.glob('*.json'))),'of',len(selected),flush=True)
if __name__=='__main__':main()
