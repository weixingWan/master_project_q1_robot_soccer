"""Run fully native, reserved teacher-distribution starts with frozen file identities."""
import argparse
from pathlib import Path
import sys
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'kicking-field-gaits'))
import panels
from physical import prev,starts,stats,read,dump,digest,BASE,model,run_episode
cases=[i%24 for i in range(40)]
prev.prior.PANELS.update({'flight-mixed-a':(31_010_000,cases,'test'),
                          'flight-mixed-b':(31_030_000,cases,'test'),
                          'flight-target':(31_050_000,[4,5]*10+[10,11]*4,'test')})
def evaluate(job):
    panel,tag=job;torch.set_num_threads(1)
    if tag=='challenger':panels.registry[tag]=(D/'candidate/student_policy.py',D/'candidate/actor.pt')
    src,ck=panels.register(tag);sha=digest(ck);ssha=digest(src)
    lock=read(D/'candidate/selection.json')
    assert (sha,ssha)==(lock['sha256'],lock['module_sha256']) if tag=='challenger' else sha==lock['parent']
    pairs=starts(panel);out=D/'runs'/panel/tag;out.mkdir(exist_ok=True,parents=True)
    ident=dict(sha256=sha,module_sha256=ssha,seeds=[s['seed'] for _,s in pairs])
    if (out/'identity.json').exists():assert read(out/'identity.json')==ident
    else:dump(out/'identity.json',ident)
    rows=[];p=c=None
    for l,s in pairs:
        f=out/(str(s['seed'])+'.json')
        if not f.exists():
            if p is None:
                c=panels.load_policy(tag);p,_=model(BASE);p.policy=panels.Bridge(c)
            dump(f,run_episode(p,c,l,s))
        rows.append(read(f))
    groups={k:stats(rr) for k,rr in [('all',rows),('target',[r for r in rows if r['layout'] in (4,5)]),('mid_right',[r for r in rows if r['layout'] in (10,11)])] if rr}
    dump(out/'summary.json',groups);print(panel,tag,groups['all']['goals'],groups['all']['upright_first'],flush=True)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    ap=argparse.ArgumentParser();ap.add_argument('workers',type=int);ap.add_argument('jobs',nargs='+');a=ap.parse_args()
    torch.set_num_threads(1)
    jobs=[j.split('/') for j in a.jobs]
    if a.workers==1:
        for j in jobs:evaluate(j)
    else:
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('fork')) as pool:list(pool.map(evaluate,jobs))
