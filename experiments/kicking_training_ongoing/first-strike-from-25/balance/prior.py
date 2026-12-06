"""Reproduce previously archived training falls of this same Actor for paired recovery supervision."""
from collect import D,OLD,PARENT,read,dump,observe,StudentPlayback,fixed_cases,np,torch,panels
from expert.collect import split_for
torch.set_num_threads(1)
p=StudentPlayback(PARENT,reset_mode='default').player
source=OLD/'review/train-integrate/causal-recovery';assert read(source/'identity.json')['sha256']==panels.digest(PARENT)
dest=D/'prior/parent';dest.mkdir(exist_ok=True,parents=True)
for f in sorted(source.glob('[0-9]*.json')):
    r=read(f)
    if not r['fall']:continue
    assert split_for(r['seed'],panels.TEACHER)=='train'
    st=dict(seed=r['seed'],case_id='private',**{k:r['initial_conditions'][k] for k in ('position_offset_xy_m','yaw_offset_deg')})
    if (dest/f.name).exists():continue
    a,t=observe(p,fixed_cases()[r['layout']],st,trace=True)
    assert a['steps']==r['steps'] and a['terminal_cause']==r['terminal_cause']
    np.savez_compressed((dest/f.name).with_suffix('.npz'),**t);dump(dest/f.name,dict(layout=r['layout'],**a));print(st['seed'],a['first_release'],flush=True)
