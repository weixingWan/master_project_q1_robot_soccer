"""Add a precision guard to the signed swing correction using actual support-hip phase."""
from panels import *
from expert.dataset import observation_history
from sklearn.linear_model import Ridge,LogisticRegression
import torch,numpy as np
torch.set_num_threads(1)
net=StudentPlayback(BASE,reset_mode='default').player.policy.policy
old=torch.load(HLOC/'targeted.pt',weights_only=True,map_location='cpu')
li=read(HLOC/'gate-fit.json')['reserved'];parent=old['actor'];regs=[]
for pn,tag in [('mini','parent'),('other','parent'),('local-train','parent'),('local-confirm','false-positive-replay')]:
 regs+=list(sorted((H/'runs'/pn/tag).glob('[0-9]*.npz')))
regs+=list(sorted((H.parent/'approach/runs/fit/incumbent').glob('[0-9]*.npz')))
X=[];phys=[];labs=[];phases=[];seed=[];records={}
for f in regs:
 r=read(f.with_suffix('.json'));assert split_for(r['seed'],TEACHER)=='train'
 k=round(r['first_touch_s']/.02) if r['first_touch_s'] is not None else None
 sg=r.get('signed_error')
 if sg is None and r.get('release',{}).get('projected_y') is not None:sg=-np.sign(r['release']['projected_y'])*float(r['release'].get('error_deg') or 0.)
 wide=int(r['layout'] in (6,7) and r['terminal_cause']=='out' and sg is not None and sg< -6. and r.get('first_side',0)==0)
 records[r['seed']]=dict(seed=r['seed'],layout=r['layout'],goal=bool(r['verified_success']),wide=wide)
 with np.load(f) as a:
    o=a['observations'];ini=a['initial_history']
    t=np.unique(np.r_[np.arange(0,min(60,len(o)),3),np.linspace(0,len(o)-1,min(42,len(o)),dtype=int),np.clip(k+np.arange(-20,12),0,len(o)-1) if k is not None else np.empty(0,int)])
    for tt in np.array_split(t,max(1,int(np.ceil(len(t)/64)))):
        h=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in tt])).float()
        x=net.decoder[:4](torch.cat([h[:,0],net.encoder(h.flatten(1))],1)).numpy();z=o[tt];before=o[np.maximum(tt-4,0)]
        # Target the support hip opening, recent swing motion, and egocentric goal line.
        # All these quantities come from joint sensors and the legal goal observation.
        q=np.c_[z[:,21],z[:,21]-before[:,21],z[:,15],z[:,15]-before[:,15],z[:,13]-z[:,19],z[:,16]-z[:,22],z[:,35]-z[:,41],z[:,10]/np.linalg.norm(z[:,9:11],axis=1).clip(.3),z[:,0],z[:,3]]
        u=(tt*.02-(r['first_touch_s'] or -100)+.23)/.29;phase=np.where((u>0)&(u<1),np.sin(np.clip(u,0,1)*np.pi)**2,0.)
        X.append(x);phys.append(q);labs.extend([wide]*len(tt));phases.extend(phase);seed.extend([r['seed']]*len(tt))
x=np.vstack(X);q=np.vstack(phys);s=np.array(seed);w=np.array(labs,dtype=bool);ph=np.array(phases)
# Reconstruct explicit sensor features in the existing decoder representation; this
# enables exact compilation of the guard while retaining case-independent runtime inputs.
xm=x.mean(0);xs=x.std(0).clip(.045);rx=(x-xm)/xs
ridge=Ridge(alpha=15.).fit(rx,q);qw=ridge.coef_/xs;qb=ridge.intercept_-qw@xm
oldw=parent['decoder.4.weight'][li[0]].numpy();oldb=float(parent['decoder.4.bias'][li[0]])-1.
Wq=np.vstack([oldw,qw]);Bq=np.r_[oldb,qb];z=x@Wq.T+Bq
pos=w&(ph>.64);near=ph>.1
incident={k:np.flatnonzero(s==k) for k in records}
def fit(mask):
    # Reweight each negative seed's hardest stride to avoid dilution by its many
    # easy pre-kick and terminal frames. Hard negatives are selected on TRAIN only.
    mu=z[mask].mean(0);sd=z[mask].std(0).clip(.04);u=(z-mu)/sd
    sw=np.where(pos,1.,np.where(w,.05,np.where(near,.16,.016)))
    for _ in range(4):
        cl=LogisticRegression(C=.13,max_iter=350).fit(u[mask],pos[mask],sample_weight=sw[mask])
        scratch=cl.decision_function(u)
        for k,ix in incident.items():
            if not mask[ix[0]] or records[k]['wide']:continue
            # Match the deployment unit (a full start), keeping a hard phase example
            # AND the largest off-phase false positive from every preserved episode.
            for g in [ix[near[ix]],ix[~near[ix]]]:
                if len(g):sw[g[np.argsort(scratch[g])[-3:]]]=1.75
    weight=cl.coef_[0]/sd;bias=float(cl.intercept_[0]-weight@mu)
    return weight,bias
wp=sorted(k for k,v in records.items() if v['wide']);cn=sorted(k for k,v in records.items() if not v['wide'])
oof=np.empty(len(z));refinements=[]
for j in range(4):
    held=np.isin(s,wp[j::4]+cn[j::4]);cw,cb=fit(~held);oof[held]=z[held]@cw+cb
cw,cb=fit(np.ones(len(z),bool))
def peaks(score):
    return {int(k):float(score[ix[ph[ix]>.2]].max()) for k,ix in incident.items() if np.any(ph[ix]>.2)}
pe=peaks(oof);neg=[v for k,v in pe.items() if not records[k]['wide']]
# Bound false triggering on all protected training starts, including prior false positives.
threshold=float(np.quantile(neg,.90,method='higher'))
def groups(p,cut):
    criteria={'wide':lambda e:e['wide'],'already_scoring_target':lambda e:e['layout'] in (6,7) and e['goal'],'near_right':lambda e:e['layout'] in (10,11),'far':lambda e:e['layout']>=12,'all_controls':lambda e:not e['wide']}
    return {name:dict(n=len(v),active=sum(a>=cut for a in v)) for name,fn in criteria.items() if (v:=[val for k,val in p.items() if fn(records[k])])}
cv=groups(pe,threshold)
# Align the full fit to the same held-out specificity; use only calibration seeds here.
full=peaks(z@cw+cb);fit_threshold=max(threshold,float(np.quantile([v for k,v in full.items() if not records[k]['wide']],.90,method='higher')))
gate=2.3;new_w=gate*cw@Wq;new_b=gate*(cw@Bq+cb-fit_threshold)-.85
sd=old['actor'];sd['decoder.4.weight'][li]=torch.from_numpy(new_w).float();sd['decoder.4.bias'][li]=float(new_b)+torch.tensor([1.,-1.])
sd['decoder.6.weight'][:,li]*=.80
eligible=cv['wide']['active']>=max(3,.35*cv['wide']['n']) and cv['already_scoring_target']['active']<=.20*cv['already_scoring_target']['n']
file=HLOC/'high-precision.pt'
if eligible:torch.save(old,file)
dump(HLOC/'precision-fit.json',dict(usable=bool(eligible),model_sha=digest(file) if eligible else None,starts=len(records),signed_wide_seeds=[int(v) for v in wp],holdout=cv,threshold_sensitivity={str(q):groups(pe,float(np.quantile(neg,q,method="higher"))) for q in (.70,.75,.80,.85,.90,.95,.98)},training=groups(full,fit_threshold),threshold=threshold,fit_threshold=fit_threshold,hip_yaw_reconstruction_error_rad=float(np.sqrt(np.mean((q[:,0]-z[:,1])**2))),motor_gain=.8,method='Whole-start four-fold cue calibration. Mine top-scoring support-stride and off-phase control frames. Threshold at 90th percentile of per-episode protected peak, throughput with 80% of matched motor gain. All holdback for native verification uses new seeds.'))
print(eligible,cv,groups(full,fit_threshold),flush=True)
