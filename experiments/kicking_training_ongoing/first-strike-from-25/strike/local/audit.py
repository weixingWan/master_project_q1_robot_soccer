"""Measure the deployed correction on fresh incumbent histories, without changing motor outputs."""
import numpy as np, torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from panels import *
torch.set_num_threads(1);p=StudentPlayback(BASE,reset_mode='default').player
model=p.policy.policy;info=read(HLOC/'gate-fit.json');lanes=info['reserved']
terms={}
for name in ['targeted','targeted-tight']:
    st=torch.load(HLOC/(name+'.pt'),weights_only=True)['actor'];terms[name]=(st['decoder.4.weight'][lanes],st['decoder.4.bias'][lanes])
out=HLOC/'activation';out.mkdir(exist_ok=True)
for layout,st in starts('local-confirm'):
    path=out/f"{st['seed']}.json"
    if path.is_file():continue
    base=read(H/'runs/local-confirm/parent'/path.name);all_g={k:[] for k in terms};obs=[]
    def hook(mod,inp):
        for name,(w,b) in terms.items():
            a=torch.nn.functional.elu(torch.nn.functional.linear(inp[0],w,b));all_g[name].append(float(.5*(a[0,0]-a[0,1])))
    def obs_hook(mod,inp):obs.append(inp[0][0,0].numpy().copy())
    k=model.decoder[4].register_forward_pre_hook(hook);h=model.register_forward_pre_hook(obs_hook)
    try:r=_kicking_episode(p,fixed_cases()[layout],st,duration_s=60.)
    finally:k.remove();h.remove()
    assert all(r[f]==base[f] for f in ['first_touch_s','terminal_cause','verified_success','steps','post_touch_progress_m'])
    i=int(round((r['first_touch_s'] or 0)/.02));idx=max(i-6,0);o=obs[idx];rec={}
    if i:
        for n,z in all_g.items():
            w=z[max(0,i-11):i+4];rec[n]=dict(peak=float(max(w)),mean=float(np.mean(w)))
    dump(path,dict(seed=st['seed'],layout=layout,goal=r['verified_success'],cause=r['terminal_cause'],measured_signed_error=base['signed_error'],first_side=base['first_side'],cue=dict(goal_bearing_deg=float(np.rad2deg(np.arctan2(o[10],o[9]))),right_hip_yaw_rad=float(o[21])),opening=rec))
rows=[read(out/(str(st['seed'])+'.json')) for _,st in starts('local-confirm')]
def by(g):
    q=[r for r in g if r['opening']]
    def stat(n):
        z=[r['opening'][n]['peak'] for r in q]
        return dict(median_peak=round(float(np.median(z)),3),active_over_half=sum(v>.5 for v in z)) if z else {}
    return dict(n=len(q),**{n:stat(n) for n in terms})
dump(HLOC/'fresh-activation.json',dict(target_wide=by([r for r in rows if r['layout'] in (6,7) and r['cause']=='out' and (r['measured_signed_error'] or 0)<-6]),target_scoring=by([r for r in rows if r['layout'] in (6,7) and r['goal']]),near_right=by([r for r in rows if r['layout'] in (10,11)]),far=by([r for r in rows if r['layout']>=12]),rows=rows))
