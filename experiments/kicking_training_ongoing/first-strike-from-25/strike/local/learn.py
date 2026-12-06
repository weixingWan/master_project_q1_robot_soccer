"""Learn when a left-foot strike is biased to the left; distill measured corrections into course actor."""
import numpy as np,torch
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import StratifiedGroupKFold
from expert.dataset import observation_history
from panels import *
torch.set_num_threads(1);torch.manual_seed(18350600)
p=StudentPlayback(BASE,reset_mode='default').player;net=p.policy.policy;ck0=torch.load(BASE,weights_only=True,map_location='cpu')
def features(o):
    bearing=o[:,9:11]/np.linalg.norm(o[:,9:11],axis=1,keepdims=True).clip(.25)
    # Gait and pelvis orientation relative to goal. No world coordinates, initial heading or time.
    return np.c_[bearing, o[:,:6], o[:,13:25],o[:,35:47],o[:,57:69]]
X=[];last=[];C=[];Y=[];S=[];A=[];T=[];logs=[]
sources=[f for name in ['local-train','mini','other'] for f in sorted((H/'runs'/name/'parent').glob('*.npz'))]
sources+=list(sorted((H.parent/'approach/runs/fit/incumbent').glob('[0-9]*.npz')))
for f in sources:
    r=read(f.with_suffix('.json'));assert split_for(r['seed'],TEACHER)=='train'
    k=round(r['first_touch_s']/.02) if r['first_touch_s'] is not None else None
    sign=r.get('signed_error')
    if sign is None and r.get('release',{}).get('projected_y') is not None:
        pr=r['release'];sign=-np.sign(pr['projected_y'])*float(pr.get('error_deg') or 0.)
    wide=r['layout'] in (6,7) and r['terminal_cause']=='out' and sign is not None and sign< -6.
    with np.load(f) as z:
        o=z['observations'];ini=z['initial_history'];t=np.unique(np.r_[np.arange(0,min(len(o),60),3),np.linspace(0,len(o)-1,min(55,len(o)),dtype=int),np.clip(k+np.arange(-20,10),0,len(o)-1) if k is not None else np.empty(0,int)])
        for ix in np.array_split(t,max(1,int(np.ceil(len(t)/64)))):
            hist=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in ix]));inp=torch.cat([hist[:,0],net.encoder(hist.flatten(1))],1);x=net.decoder[:4](inp);h=net.decoder[4:6](x)
            u=(ix*.02-(r['first_touch_s'] or -100)+.23)/.29
            window=np.where((u>0)&(u<1),np.sin(np.clip(u,0,1)*np.pi)**2,0.)
            X.append(x.numpy());last.append(h.numpy());C.append(np.c_[features(o[ix]),features(o[np.maximum(ix-4,0)])-features(o[ix])]);Y.extend((window if wide else np.zeros(len(ix))).tolist());T.extend(window.tolist())
            S.extend([r['seed']]*len(ix));A.extend([wide]*len(ix))
    logs.append(dict(seed=r['seed'],layout=r['layout'],error=sign,wide=bool(wide),causal_source=str(f.relative_to(H.parent))))
x=np.vstack(X);hh=np.vstack(last);c=np.vstack(C);y=np.array(Y);s=np.array(S);wide=np.array(A);time=np.array(T)
positive=y>.40;neutral=(y<.04);active=positive|neutral;sw=np.where(positive,14.,np.where(time>.35,2.0,1.0))
# Group CV holds out entire starts. Use only the observable cue to learn the teacher's intervention margin.
def train(mask,reg):
    mu=c[mask].mean(0);sd=c[mask].std(0).clip(.025);z=(c-mu)/sd
    classifier=LogisticRegression(C=reg,max_iter=350).fit(z[mask],positive[mask],sample_weight=sw[mask])
    return classifier.decision_function(z).clip(-14,8)
wide_seeds=sorted(set(s[wide]));other_seeds=sorted(set(s[~wide]))
folds=[set(wide_seeds[j::4]+other_seeds[j::4]) for j in range(4)]
oof=np.empty(len(x))
for seedset in folds:
    testing=np.isin(s,list(seedset));oof[testing]=train(~testing&active,.0035)[testing]
def quality(scores):
    return dict(actual_positive_frames=int(positive.sum()),mean_peak_score=float(np.median(scores[positive])),held_peak_detection=float((scores[positive]>0).mean()),control_peak_false_rate=float((scores[(~wide)&(time>.4)]>0).mean()),all_control_false_rate=float((scores[~wide]>0).mean()))
offline=quality(oof);target=train(active,.0035)
# Convert the legality-constrained cue to the standard Actor's pre-last-layer activations.
# Use a conservative low-rank transfer if the decoder representation cannot reproduce it.
mu=x.mean(0);sd=x.std(0).clip(.055);xn=(x-mu)/sd
rw=np.where(positive,8.,np.where(time>.40,2.5,1.))
reg=Ridge(alpha=70.).fit(xn,target,sample_weight=rw)
coef=reg.coef_/sd;bias=float(reg.intercept_-coef@mu);pred=x@coef+bias
# Reuse two lowest-impact old channels. Compress their old contribution onto remaining
# hidden units, excluding dedicated launch lanes from the candidate drop set.
a=torch.tensor(hh,dtype=torch.float64);m=a.mean(0);a-=m;cov=a.T@a/len(a)
eye=torch.eye(len(m),dtype=torch.float64);inv=torch.linalg.inv(cov+.00008*eye)
protected=set(read(L/'kicking-full-goal-20261206/native_rl/routed.json')['lanes'][5]);out=net.decoder[6].weight
order=(out.norm(dim=0)/inv.diag().sqrt()).argsort().tolist();drop=[j for j in order if j not in protected and (out[:,j]!=0).sum()>1][:2];keep=[j for j in range(len(m)) if j not in drop]
proj=torch.linalg.solve(cov[keep][:,keep]+.00001*eye[:len(keep),:len(keep)],cov[keep][:,drop]).float()
inter=m[drop].float()-m[keep].float()@proj;old=out[:,drop].clone()
base=ck0['actor'];original=net.decoder[6](torch.tensor(hh))
delta=torch.zeros(22);delta[2]=-.23;delta[1]=.10;delta[5]=-.05;delta[8]=.069
scale=1.3
for name,threshold,amount in [('targeted',-.3,1.),('targeted-tight',.7,.88),('targeted-control',.7,0.)]:
    ck=torch.load(BASE,weights_only=True,map_location='cpu');state=ck['actor']
    state['decoder.6.weight'][:,keep]+=old@proj.T;state['decoder.6.bias']+=old@inter
    state['decoder.4.weight'][drop]=torch.from_numpy(coef*scale).float()
    state['decoder.4.bias'][drop]=(bias-threshold)*scale+torch.tensor([1.,-1.])
    state['decoder.6.weight'][:,drop]=amount*delta[:,None]@torch.tensor([[.5,-.5]])
    path=HLOC/(name+'.pt');torch.save(ck,path)
control_state=ck['actor'];net.load_state_dict(control_state);err=(net.decoder[4:](torch.tensor(x))-original).detach().numpy()
def stats(z):return dict(min=round(float(np.min(z)),3),median=round(float(np.median(z)),3),max=round(float(np.max(z)),3))
dump(HLOC/'gate-fit.json',dict(episodes=len(logs),wide_starts=[int(v) for v in wide_seeds],grouped_cue=offline,distilled=quality(pred),teacher_margin=stats(target[positive]),student_margin=stats(pred[positive]),compression_rms=float(np.sqrt(np.mean(err**2))),compression_max=float(abs(err).max()),reserved=drop,source=SHA,sources=logs))
print('cue',offline,'export',quality(pred),'compression',float(np.sqrt(np.mean(err**2))),flush=True)
