"""Learn a conditional full donor-gait option and correct departures from successful whole-gait traces."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from panel import D,s
from student_policy import opening_features
from learn import load_net

def curves():
    old=s.FIRST
    folders=[(D/'runs/demonstrate/original',1),(D.parent/'approach/runs/fit/original',1),(D.parent/'balance/runs/learn-close/original',1),
             (D.parent/'approach/runs/fit/starting',0),(old/'approach/runs/fit/incumbent',0),(old/'replay/goals',0),
             (D.parents[1]/'kicking-from25/contact/training-near-right',0)]
    rows=[]
    for folder,isold in folders:
        for f in sorted(folder.glob('[0-9]*.npz')):
            if not f.with_suffix('.json').exists():continue
            m=s.read(f.with_suffix('.json'));seed=m['seed'];layout=m.get('layout',m.get('base_case_index'))
            assert s.prev.prior.split_for(seed,s.prev.prior.TEACHER)=='train'
            with np.load(f) as ep:
                oo=ep['obs'] if 'obs' in ep else ep['observations']
                pad=ep['initial'] if 'initial' in ep else ep['initial_history']
                a=ep['raw_actions'] if 'raw_actions' in ep else ep['raw']
            yes=bool(isold and layout in (4,5) and m.get('first_strike') and m.get('first_touch_s',99)<2.)
            rows.append(dict(seed=seed,l=layout,o=oo[:110],a=a[:110],pad=pad,good=yes,source=isold,m=m))
    return rows
def route(rows):
    # Fit the likelihood of needing the demonstrated short blind opening from continuous kickoff observations.
    # Targets come from proven successful whole-body demonstrations and matched preservation starts.
    inds={}
    for r in rows:
        if r['good'] or r['l'] not in (4,5):inds[r['seed']]=r
    labeled=list(inds.values());x=np.stack([opening_features(r['o'][0]) for r in labeled]);y=np.array([r['good'] for r in labeled],dtype=float)
    width=np.array([.22,.22,.19]);centers=[]
    for val in (0,1):
        v=x[y==val]/width
        n=min(4 if val else 32,len(v))
        centers.extend(KMeans(n_clusters=n,n_init=4,random_state=921).fit(v).cluster_centers_*width)
    C=np.asarray(centers);phi=np.exp(-.5*(((x[:,None]-C)/width)**2).sum(-1))
    ridge=Ridge(alpha=.12,fit_intercept=False).fit(phi,y,sample_weight=np.where(y,3.,1.))
    pred=ridge.predict(phi)
    return dict(type='whole-demonstration',centers=C.tolist(),width=width.tolist(),coef=ridge.coef_.tolist(),bias=0.,threshold=.48),dict(positive=int(y.sum()),negative=int((1-y).sum()),selected_true=int(((pred>.48)&(y>0)).sum()),selected_false=int(((pred>.48)&(y==0)).sum()))
def fit():
    torch.set_num_threads(1);rows=curves();success=[r for r in rows if r['good']];net,original=load_net(s.ORIGINAL)
    assert len(success)>=6
    # Reference-conditioned full-body motor targets on histories from missed or interrupted donor trajectories.
    # Leg and arm motor corrections share the same nearest successful stance and swing phase.
    cum=[];anchors=0;res=0
    cfg=net.decoder
    import yaml
    from expert.runtime import ROOT as EXPERT
    conf=yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text());from q1_soccer.play import StudentPlayback
    # Runtime broadcasts the instructor's own joint-action scaling in actuator order.
    tmp=StudentPlayback(s.ORIGINAL,reset_mode='default').player;scale=np.broadcast_to(np.asarray(tmp.action_scale),(22,)).clip(.05)
    del tmp
    for r in rows:
        if not r['source'] and r['l'] not in (4,5,10,11):continue
        o=r['o'];ix=np.arange(0,min(len(o),92),2)
        h=torch.from_numpy(np.stack([observation_history(o,int(i),r['pad']) for i in ix])).float()
        v=net.decoder[:6](torch.cat((h[:,0],net.encoder(h.flatten(1))),1));orig=net.decoder[6](v).clamp(-1,1).numpy()
        correction=np.zeros_like(orig);weight=np.ones(len(ix))
        if r['source'] and r['l'] in (4,5) and not r['good']:
            cand=[q for q in success if q['seed']!=r['seed']]
            refidx=[];obs_orig=opening_features(o[0])
            for j,t in enumerate(ix):
                if t<9 or t>68:continue
                options=[]
                for q in cand:
                    for delta in (-2,0,2):
                        ti=t+delta
                        if ti<0 or ti>=len(q['o']):continue
                        ref=q['o'][ti]
                        error=np.linalg.norm(o[t,13:35]-ref[13:35])+.08*np.linalg.norm(o[t,35:57]-ref[35:57])+2.*np.linalg.norm(o[t,:3]-ref[:3])
                        error+=.6*np.linalg.norm(obs_orig[:2]-opening_features(q['o'][0])[:2])+.018*abs(delta)
                        options.append((error,q['seed'],ti,q))
                options.sort(key=lambda z:z[0]);near=options[:5]
                weights=np.exp(-np.array([z[0]-near[0][0] for z in near])/.16);weights/=weights.sum()
                ref=np.sum([w*z[3]['o'][z[2]] for w,z in zip(weights,near)],axis=0)
                action=np.sum([w*z[3]['a'][z[2]].clip(-1,1) for w,z in zip(weights,near)],axis=0)
                corr=(.5*(ref[13:35]-o[t,13:35])+.018/0.1*(ref[35:57]-o[t,35:57]))/scale
                correction[j]=((action-orig[j])*.43+corr*.42).clip(-.28,.28)
                weight[j]=3.;res+=1
        else:anchors+=len(ix);weight[:]=2.7 if r['good'] else .8
        cum.append((v.numpy(),correction,weight,np.full(len(ix),r['seed'])))
    F,Y,W,I=[np.concatenate(q) for q in zip(*cum)];valid=np.isin(I,sorted(set(I),key=lambda z:hashlib.sha256(f'feedback-{z}'.encode()).digest())[::5])
    mu=F[~valid].mean(0);sd=F[~valid].std(0).clip(.065);x=(F-mu)/sd
    options=[]
    for reg in (55.,280.,1200.):
        fit=Ridge(alpha=reg).fit(x[~valid],Y[~valid],sample_weight=W[~valid])
        e=fit.predict(x[valid])-Y[valid];on=np.linalg.norm(Y[valid],axis=1)>1e-5
        cost=np.mean(e[on]**2)**.5+.9*np.mean(e[~on]**2)**.5
        options.append((cost,reg,fit))
    _,reg,f=min(options,key=lambda x:x[0]);w=torch.from_numpy((f.coef_/sd).astype('f'));b=torch.from_numpy((f.intercept_-f.coef_@(mu/sd)).astype('f'))
    gate,gm=route(rows);parent=torch.load(s.BASE,map_location='cpu',weights_only=True)['actor'];source=original['actor']
    first=np.array([r['m']['first_touch_s']/.02 for r in success]);end=int(np.ceil(np.quantile(first,.9)))+50
    results={}
    for name,k in [('whole-demo',0.),('whole-center',.65),('whole-center-full',1.35)]:
        spec=dict(source);spec['decoder.6.weight']=source['decoder.6.weight']+k*w;spec['decoder.6.bias']=source['decoder.6.bias']+k*b
        out=D/(name+'.pt');torch.save(dict(format='q1_close_motor_policy_v1',parent=parent,specialist=spec,choice=gate,opening=dict(end=end,fade=22,gain=1.0,vision_range=0.)),out)
        results[name]=s.digest(out)
    s.dump(D/'graft.json',dict(parent=s.H,donor=s.digest(s.ORIGINAL),positive_seeds=[r['seed'] for r in success],native_goal_times_s=[r['m']['first_touch_s'] for r in success],trained_on_rescue_frames=res,anchors=anchors,gate=gm,regularization=reg,control_steps_before_handoff=end,sha256=results))
    print(results,gm,flush=True)
if __name__=='__main__':fit()
