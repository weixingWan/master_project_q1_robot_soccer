"""Fit physically validated local motion routes and retain the 36-goal model outside trained starts."""
import importlib.util,hashlib,sys
from pathlib import Path
import numpy as np,torch
from collect_mid import D,M,old,read,dump,name,OPTIONS
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def get_module():
    src=(old/'student_policy.py').read_text().rsplit('\ndef load(',1)[0]
    target=(D/'learned.py').read_text()
    (D/'student_policy.py').write_text(src+'\n\n'+target)
    spec=importlib.util.spec_from_file_location('frozen_mid',D/'student_policy.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def flight(r):
    gx,gy,c,s=r['obs'];world=np.array([[c,-s],[s,c]])
    valid=r['cause']!='fall' and bool(r['flight']) and r['flight'][-1][0]>.8 and r['bouts']==1
    state=np.zeros(4)
    if valid:
        samples=np.asarray(r['flight'][-4:]);pos=samples[-1,1:3];v=samples[:,3:5].mean(0)
        state=np.r_[(pos-(np.array([7.,0.])-world@np.array([gx,gy])))@world,v@world]
    return [float(np.arctan2(gy,gx)),float(np.arctan2(s*gx+c*gy,c*gx-s*gy)),*state.tolist(),float(valid)]
def outcome(r):
    if not(r['bouts']==1 and r['cause']!='fall' and r['flight'] and r['flight'][-1][0]>.8):return 0.,-1.5
    z=np.array(r['flight'][-4:]);x,y=z[-1,1:3];vx,vy=z[:,3:].mean(0)
    target=y+(7.-x)*vy/max(vx,.03);p=(7.-x)/32.
    hit=bool(abs(target)<1.30 and vx>max(.14,p))
    return float(hit),float(np.clip((1.3-abs(target))/.7,-1.4,1)*.8+.2*np.clip((vx-p)/.16,-1.,1.))
def main():
    module=get_module();base=read(D/'baseline.json');ck=torch.load(old/'actor.pt',weights_only=True,map_location='cpu')
    extended=torch.load(M/'extended-v1.pt',weights_only=True,map_location='cpu');ck['motions']=extended['motions']
    mid={'contexts':ck['context_examples'],'distances':ck['context_ranges'],'regions':{}};info={}
    for group,opts in OPTIONS.items():
        original={r['seed']:r for r in base if r['layout']//2==group};n=len(original);assert n==16
        data={};native={}
        for j,(idx,gain) in enumerate(opts):
            m={}
            if gain==.85:
                for d in ('shot-fit','shot-extended-v1','field-sweep'):
                    for f in (M/d/str(idx)).glob('*.json'):
                        r=read(f)
                        if r.get('layout',-1)//2==group:m[r['seed']]=r
            now={r['seed']:r for f in sorted((D/'mid-fit'/name(idx,gain)/str(idx)).glob('*.json')) if (r:=read(f))}
            assert set(now)==set(original)
            m.update(now);data[str(j)]={s:flight(r) for s,r in m.items()}
            native[str(j)]=now
        cfgs=[dict(kind='parent')]+[dict(kind='fixed',index=i) for i in range(len(opts))]
        cfgs+=[dict(kind='local',band=b,risk=r,margin=g,floor=f) for b in [1.1,2.2,3.8] for r in [.20,.6] for g in [.015,.10] for f in [.26,.51]]
        scores=[]
        for cfg in cfgs:
            counts=[];changed=0
            for seed,r in original.items():
                xx={k:[v for s,v in rr.items() if s!=seed] for k,rr in data.items()}
                q=module.choose_from(xx,opts,r['obs'],r['id'],cfg)
                if q is None:z=r
                else:
                    changed+=q!=(r['id'],.85)
                    z=native[str(opts.index(q))][seed]
                counts.append(outcome(z))
            sums=np.array(counts).sum(0)
            scores.append(dict(cfg=cfg,first=int(sums[0]),merit=float(sums[1]),changed=int(changed)))
        # Prefer fewer modified motions when goal counts and margin agree.
        best=max(scores,key=lambda k:(k['first'],k['merit']-.05*k['changed']))
        if best['first']<=scores[0]['first'] and best['merit']<scores[0]['merit']+1.25:best=scores[0]
        mid['regions'][str(group)]=dict(distance=.8 if group==3 else 1.5,
            mean_heading=float(np.mean([np.arctan2(r['obs'][1],r['obs'][0]) for r in original.values()])),
            options=[list(z) for z in opts],library={k:list(z.values()) for k,z in data.items()},rule=best['cfg'])
        info[str(group)]=dict(baseline=scores[0],chosen=best,training=scores,starts=n,archived_and_new_records=sum(len(z) for z in data.values()))
    ck['mid_specialist']=mid;torch.save(ck,D/'candidate.pt')
    module.load(D/'candidate.pt')
    dump(D/'freeze.json',dict(sha256=sha(D/'candidate.pt'),module_sha256=sha(D/'student_policy.py'),parent=sha(old/'actor.pt'),regions=info))
    print([(g,r['baseline'],r['chosen']) for g,r in info.items()])
if __name__=='__main__':torch.set_num_threads(1);main()
