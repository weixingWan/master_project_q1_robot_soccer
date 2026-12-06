"""Two preregistered course-frequency, test-partition panels for a single frozen mid-range actor."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from multiprocessing import get_context
from pathlib import Path
import argparse
import hashlib
import shutil
import sys
import torch
D=Path(__file__).resolve().parent;C=D.parent/'kicking-close-from28'
sys.path.insert(0,str(C))
import study
from bank.native import Native
P=D.parent/'kicking-flight-study/candidate'
COURSE=[i%24 for i in range(40)]
PANELS={'mid-mixed-a':34_520_000,'mid-mixed-b':34_570_000}
for name,base in PANELS.items():study.prev.prior.PANELS[name]=(base,COURSE,'test')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def receipt():
    fr=study.read(D/'freeze.json');par=study.read(P/'selection.json')
    assert sha(D/'candidate.pt')==fr['sha256'] and sha(D/'student_policy.py')==fr['module_sha256']
    assert sha(P/'actor.pt')==par['sha256']==fr['parent'] and sha(P/'student_policy.py')==par['module_sha256']
    root=D/'candidate';root.mkdir(exist_ok=True)
    registered=(root/'selection.json').exists()
    for src,name in [(D/'student_policy.py','student_policy.py'),(D/'candidate.pt','actor.pt')]:
        dest=root/name
        if not dest.exists():shutil.copy2(src,dest);dest.chmod(0o444)
        assert sha(src)==sha(dest)
    if not registered:
        f=dict(winner='two mid-range strike specialists',sha256=fr['sha256'],module_sha256=fr['module_sha256'],
               parent=fr['parent'],parent_module_sha256=par['module_sha256'],
               frozen_utc=datetime.fromtimestamp((D/'freeze.json').stat().st_mtime,timezone.utc).isoformat(),
               mixed_registered_utc=datetime.now(timezone.utc).isoformat(),original_freeze_sha256=sha(D/'freeze.json'),
               panels=PANELS,selection_rule='Advance for the teacher assessment if pooled mixed goals at least tie the parent and the targeted cohort shows a gain.')
        study.dump(root/'selection.json',f);(root/'selection.json').chmod(0o444)
    return study.read(root/'selection.json')
def init():
    global player,controllers,bridges
    torch.set_num_threads(1)
    player,_=study.model(study.BASE);controllers={};bridges={}
    for t,folder in [('parent',P),('challenger',D/'candidate')]:
        m=study.module('frozen_mixed_'+t,folder/'student_policy.py')
        controllers[t]=m.load(folder/'actor.pt','cpu');bridges[t]=Native(controllers[t])
def pair(job):
    name,layout,st=job
    values=[]
    for tag in ('parent','challenger'):
        root=D/'mixed'/name/tag;root.mkdir(parents=True,exist_ok=True)
        f=root/f"{st['seed']}.json"
        if not f.exists():
            c=controllers[tag];player.policy=bridges[tag]
            r=study.run_episode(player,c,layout,st)
            study.dump(f,dict(**r,selected_motion=c.selected_id,specialist_active=bool(getattr(c,'changed',False))))
        values.append(study.read(f))
    a,b=values
    assert a['seed']==b['seed']==st['seed'] and a['initial_conditions']==b['initial_conditions']
    if not b['specialist_active']:
        for k in a:
            if k not in ('selected_motion','specialist_active'):assert a[k]==b[k],(name,st['seed'],k)
def main():
    q=argparse.ArgumentParser();q.add_argument('--workers',type=int,default=3);args=q.parse_args()
    torch.set_num_threads(1);fr=receipt();jobs=[];allseeds=set()
    for name in PANELS:
        ss=study.starts(name);out=D/'mixed'/name;out.mkdir(parents=True,exist_ok=True)
        seeds=[st['seed'] for _,st in ss];assert len(set(seeds))==40
        assert not allseeds.intersection(seeds) and not set(range(20261103,20261143)).intersection(seeds)
        assert all(study.prev.prior.split_for(s,study.prev.prior.TEACHER)=='test' for s in seeds)
        allseeds.update(seeds)
        identity=dict(candidate=fr['sha256'],module_sha256=fr['module_sha256'],parent=fr['parent'],parent_module_sha256=fr['parent_module_sha256'],partition='test',starts=ss)
        if (out/'starts.json').exists():assert study.read(out/'starts.json')['candidate']==fr['sha256'] and [v[1]['seed'] for v in study.read(out/'starts.json')['starts']]==seeds
        else:study.dump(out/'starts.json',identity)
        jobs.extend((name,l,st) for l,st in ss)
    if args.workers==1:
        init()
        for i,j in enumerate(jobs,1):
            pair(j)
            if i%8==0:print(i,'pairs complete',flush=True)
    else:
        init()
        with ProcessPoolExecutor(args.workers,mp_context=get_context('fork')) as pool:
            for i,_ in enumerate(pool.map(pair,jobs,chunksize=1),1):
                if i%8==0:print(i,'pairs complete',flush=True)
    summaries={};total={t:[] for t in ('parent','challenger')}
    for name in PANELS:
        groups={}
        for t in total:
            rows=[study.read(D/'mixed'/name/t/f"{s['seed']}.json") for _,s in study.starts(name)]
            groups[t]=study.stats(rows);total[t].extend(rows)
        summaries[name]=groups
    summaries['pooled']={t:study.stats(r) for t,r in total.items()}
    pairs={}
    for k in ('verified_success','first_strike','upright_first','fall'):
        fn=lambda r: r['first_strike'] and r['upright_extra_2s'] is True if k=='upright_first' else r[k]
        pairs[k]=dict(gained=sum(not fn(a) and fn(b) for a,b in zip(total['parent'],total['challenger'])),lost=sum(fn(a) and not fn(b) for a,b in zip(total['parent'],total['challenger'])))
    study.dump(D/'mixed/summary.json',dict(panels=summaries,paired=pairs,completed_utc=datetime.now(timezone.utc).isoformat()))
    print(summaries['pooled'],pairs,flush=True)
if __name__=='__main__':main()
