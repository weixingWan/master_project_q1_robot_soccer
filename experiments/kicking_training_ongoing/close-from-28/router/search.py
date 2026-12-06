"""Learn where an alternative opening earns upright first-kick goals on matched training starts."""
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from study import BASE,ORIGINAL,model,run_episode,stats,starts,prev,read,dump,digest
from student_policy import opening_features
names=['original','old-open','old-steady','open-blend','soft-open','full-open','vision-handoff']
def ck(n):
    return BASE if n=='parent' else ORIGINAL if n=='original' else D/(n+'.pt')
def panel(name):
    if name=='short':
        rows=starts('train-shots');return [rows[i] for i in [0,1,2,3,4,5,6,7,17,22,24,29]]
    prev.prior.PANELS['router-fit']=(22_080_000,list(range(24))*3+[4,5]*8,'train')
    prev.prior.PANELS['router-test']=(22_130_000,list(range(24))+[4,5]*5+[10,11,0,7,16,22],'train')
    return starts(name)
def rollout(group,name,part=0,parts=1):
    root=D/group/name;root.mkdir(exist_ok=True,parents=True);pairs=panel(group);p=c=None
    for l,st in pairs[part::parts]:
        f=root/(str(st['seed'])+'.json')
        if not f.exists():
            if p is None:p,c=model(ck(name))
            first=[]
            def peek(o,h,a):
                if not first:first.extend(opening_features(o).tolist())
            r=run_episode(p,c,l,st,peek);r['opening_features']=first
            dump(f,r)
    if all((root/(str(st['seed'])+'.json')).exists() for l,st in pairs):
        rr=[read(root/(str(st['seed'])+'.json')) for l,st in pairs]
        dump(root/'summary.json',{k:stats(rows) for k,rows in [('all',rr),('target',[r for r in rr if r['layout'] in (4,5)]),('other',[r for r in rr if r['layout'] not in (4,5)])]})
def choose():
    data={k:read(D/'short'/k/'summary.json') for k in names}
    top=sorted(names,key=lambda k:(data[k]['target']['upright_first'],data[k]['target']['goals'],data[k]['all']['goals'],-data[k]['all']['falls']),reverse=True)
    dump(D/'options.json',dict(primary=top[0],second=top[1],training=data))
def design(X,C,width):
    return np.exp(-.5*np.sum(((X[:,None,:]-C[None,:,:])/width)**2,axis=-1))
def utility(r):
    return .95*(r['first_strike'] and r['upright_extra_2s'])+.4*r['verified_success']+.18*r['progress']-.2*r['fall']
def fit():
    n=read(D/'options.json')['primary'];src=ck(n)
    if n=='original':
        from skills import wrap
        src=wrap('entire-donor',ORIGINAL,dict(end=4000,fade=15,gain=1.,vision_range=0.))
    package=torch.load(src,map_location='cpu',weights_only=True);rr=[]
    for l,st in panel('router-fit'):
        f=str(st['seed'])+'.json';a,b=[read(D/'router-fit'/q/f) for q in ['parent',n]]
        assert a['opening_features']==b['opening_features']
        rr.append((a,b))
    X=np.asarray([a['opening_features'] for a,b in rr]);Y=np.asarray([utility(b)-utility(a) for a,b in rr])
    central=[]
    for kind,dim,width,centers in [('bearing',2,[.24,.24],6),('position',3,[.22,.22,.22],22),('broad',3,[.32,.32,.5],18)]:
        width=np.array(width);x=X[:,:dim]
        folds=GroupKFold(5).split(X,groups=np.array([a['seed'] for a,b in rr]));cv=[]
        for tr,te in folds:
            C=KMeans(n_clusters=centers,random_state=30211,n_init=3).fit(x[tr]/width).cluster_centers_*width
            phi=design(x,C,width)
            pred=Ridge(alpha=.55,fit_intercept=False).fit(phi[tr],Y[tr]).predict(phi[te])
            cv.extend(zip(te,pred))
        pred=np.zeros(len(Y))
        for i,v in cv:pred[i]=v
        # Count losses and gains natively on held seed folds. Confident positive regularized estimates switch skills.
        ts=[.1,.24,.42];fig=[]
        for t in ts:
            use=pred>t;rr_sel=[b if yes else a for yes,(a,b) in zip(use,rr)]
            tar=stats([r for r in rr_sel if r['layout'] in (4,5)]);rest=stats([r for r in rr_sel if r['layout'] not in (4,5)])
            fig.append((tar['upright_first']/tar['n']+rest['goals']/rest['n'],rest['goals'],-int(use.sum()),t))
        t=max(fig)[-1]
        C=KMeans(n_clusters=centers,random_state=30211,n_init=5).fit(x/width).cluster_centers_*width
        phi=design(x,C,width);fit=Ridge(alpha=.55,fit_intercept=False).fit(phi,Y)
        data=dict(type='return-model',centers=C.tolist(),coef=fit.coef_.tolist(),width=width.tolist(),threshold=t,bias=0.)
        tag='selected-'+kind;path=D/(tag+'.pt');torch.save(dict(package,choice=data),path)
        central.append(dict(name=tag,sha256=digest(path),threshold=t,fold_scores=fig,switches=int((pred>t).sum())))
    dump(D/'selection-fit.json',dict(specialist=n,parent=digest(BASE),train_pairs=len(rr),candidates=central))
if __name__=='__main__':
    torch.set_num_threads(1);action=sys.argv[1]
    if action=='choose':choose()
    elif action=='fit':fit()
    else:
        group,name=sys.argv[1:3];part=int(sys.argv[3]) if len(sys.argv)>3 else 0;count=int(sys.argv[4]) if len(sys.argv)>4 else 1
        rollout(group,name,part,count)
