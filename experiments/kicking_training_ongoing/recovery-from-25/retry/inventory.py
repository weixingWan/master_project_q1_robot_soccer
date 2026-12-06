"""Inventory actual contact traces from the complete hash-training goal pool."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
H=Path(__file__).resolve().parent;L=H.parents[1]; repo=L.parent
def read(p):return json.loads(p.read_text())
bank={}
def add(source,npz,meta,seed,layout=None,claimed=False):
    p=npz.resolve()
    if p in bank:return
    m=read(meta)
    assert m.get('split')=='train' and m['verified_success'] and m['effective_kick'],meta
    layout=m["base_case_index"]%24 if layout is None else layout
    bank[p]=dict(source=source,seed=seed,layout=layout,path=str(p.relative_to(L)),baseline_pool=claimed)
for src,path in [('prior218',L/'kicking-fresh-70-training/bootstrap-sources.json'),('collection2692',L/'kicking-assessment-collection/goals.json'),('coverage',L/'kicking-training-audit-20261205-2216/coverage/goals.json')]:
    for r in read(path)['online']:add(src,repo/r['trajectory'],repo/r['metadata'],r['seed'],claimed=src!='coverage')
phase=L/'kicking-fresh-70-training/q1-kicking-two-stage-20261205-161327/online'
for meta in sorted(phase.glob('*.json')):
    m=read(meta)
    if meta.with_suffix('.npz').exists() and m.get('split')=='train' and m.get('verified_success') and m.get('effective_kick'): add('later_online',meta.with_suffix('.npz'),meta,m['seed'])
audit=L/'kicking-training-audit-20261205-2216'
for r in read(audit/'additional-verified-goals.json')['rows']:add('additional',audit/r['trajectory'],audit/r['metadata'],r['seed'],r['layout'])
archive=L/'kicking-full-goal-20261206'
for r in read(archive/'training-goals.json')['trajectories']:add('archived',archive/r['trajectory'],archive/r['metadata'],r['seed'],r['layout'])
fitted={r['seed'] for r in read(H/'supervised-fit.json')['source_episodes'] if r['teacher']}
listed={str((archive/r['trajectory']).resolve()) for r in read(archive/'training-goals.json')['trajectories']}
rows=[]; counts=Counter()
for file,r in bank.items():
    ckey=(r['source'],r['layout'])
    counts[ckey]+=1;criteria=[]
    with np.load(file) as d:
        ids=np.flatnonzero(d['foot_ball_contact'].any(1))
        ix=np.flatnonzero(np.diff(ids)>=25)
        if not len(ix):continue
        # Logged contact flags represent 20 ms intervals. Require a full additional
        # frame so even worst-case substep ordering leaves at least 500 ms free.
        ix=ix[np.diff(ids)[ix]>=26]
        if not len(ix):continue
        q=d['qpos'];b=q[:,29:31];v=d['qvel'][:,28:30];goal=np.flatnonzero((b[:,0]>7)&(np.abs(b[:,1])<1.3));stop=goal[0] if len(goal) else len(b)
        for i in ix:
            a,k=int(ids[i]),int(ids[i+1])
            if k>=stop:continue
            radial=np.linalg.norm(q[a:k+1,:2]-b[a:k+1],axis=1)
            sep=float(radial.max()-max(radial[0],radial[-1]))
            dv=float(np.linalg.norm(v[k:min(k+10,len(v))]-v[max(0,k-1)],axis=1).max())
            if sep>=.1 and dv>=.2:criteria.append(dict(end_bout_frame=a,next_bout_frame=k,release_s=(k-a)*.02,extra_separation_m=sep,velocity_change_m_s=dv))
    if criteria:
        rows.append(dict(**r,in_prior_fit=(r['source']=='collection2692' and r['seed'] in fitted) or str(file) in listed,retries=criteria))
def counts_by(rs):return {str(i):sum(r['layout']==i for r in rs) for i in range(24)}
summary=dict(sources=dict(Counter(r['source'] for r in bank.values())),total_episodes=len(bank),unique_seeds=len({r['seed'] for r in bank.values()}),base_pool=sum(r['baseline_pool'] for r in bank.values()),identified=len(rows),unique_identified_seeds=len({r['seed'] for r in rows}),prior_fit=sum(r['in_prior_fit'] for r in rows),training_pool_by_layout=counts_by(bank.values()),identified_by_layout=counts_by(rows),additional_by_layout=counts_by([r for r in rows if not r['in_prior_fit']]),additional_in_base_pool_by_layout=counts_by([r for r in rows if not r['in_prior_fit'] and r['baseline_pool']]),criteria='>=500ms conservatively free of logged contact, >=0.10m extra horizontal clearance and >=0.20 m/s changed horizontal ball velocity on subsequent contact before goal crossing. Stored control-frame physics traces.',rows=rows)
(H/'all-training-recoveries.json').write_text(json.dumps(summary,indent=2)+'\n')
print({k:v for k,v in summary.items() if k!='rows'})
