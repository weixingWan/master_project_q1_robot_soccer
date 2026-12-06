"""Match the challenger's failed swing-foot configurations to verified accurate first strikes."""
from collections import defaultdict
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
import mujoco
from panel import *
rng=np.random.default_rng(18335);torch.set_num_threads(1)
p=StudentPlayback(BASE,reset_mode='default').player;net=p.policy.policy;scale=p.action_scale
foot=[p.model.body(n).id for n in p.cfg['asset']['foot_names']]
feet=[[g for g,b in enumerate(p.model.geom_bodyid) if b==i and p.model.geom_contype[g]] for i in foot]
bank=defaultdict(list);refs=defaultdict(list);rel=np.arange(-14,5,2)
def keyvec(o,j):
    return np.r_[o[j,:3]*2,o[j,3:6]*.18, o[j,9:11]/max(.1,np.linalg.norm(o[j,9:11]))*2.5, o[j,13:25]*1.6,o[j,35:47]*.55]
for e in read(L/'kicking-assessment-collection/goals.json')['online']:
    m=read(L.parent/e['metadata']);assert m['split']=='train' and m['verified_success'];refs[m['base_case_index']%24].append(e)
for layout,a in refs.items():
    for j in rng.permutation(len(a))[:25]:
        e=a[j];file=L.parent/e['trajectory']
        with np.load(file) as q:
            hits=np.flatnonzero(q['foot_ball_contact'].any(1))
            if not len(hits):continue
            groups=np.split(hits,np.flatnonzero(np.diff(hits)>5)+1);k=int(hits[0]);last=int(groups[0][-1])
            pos=q['qpos'];v=q['qvel'];cross=np.flatnonzero((pos[:,29]>7)&(abs(pos[:,30])<1.3))
            if len(groups)>1 and (not len(cross) or groups[1][0]<cross[0]):continue
            j0=last+1
            if j0+2>=len(v) or k+rel[0]<0:continue
            vel=v[j0:j0+2,28:30].mean(0);g=np.array([7.,0])-pos[j0,29:31]
            angle=abs(float(np.rad2deg(np.arctan2(vel[0]*g[1]-vel[1]*g[0],vel@g))))
            if angle>9 or np.linalg.norm(vel)<3:continue
            p.data.qpos[:]=pos[k+1];mujoco.mj_forward(p.model,p.data);b=p.data.geom_xpos[p.model.geom('soccer_ball').id]
            side=int(np.argmin([min(np.linalg.norm(p.data.geom_xpos[z]-b) for z in ss) for ss in feet]))
            o=q['observations'];raw=q['raw_actions'];idx=np.minimum(k+rel,len(o)-1)
            for off,i in zip(rel,idx):
                feedback=raw[i,:12].clip(-1,1)-o[i,13:25]/scale[:12]
                bank[side,off].append((keyvec(o,i),feedback,e['seed'],angle,layout))
X=[];Y=[];ww=[];selected=[];control=0
for panel in ['mini','other']:
 for file in sorted((H/'runs'/panel/'parent').glob('*.npz')):
    r=read(file.with_suffix('.json'));side=r['first_side'];k=int((r['first_touch_s'] or 0)/.02)
    with np.load(file) as q:
        o=q['observations'];ini=q['initial_history'];raw=q['raw_actions']
        tag=None
        if side is not None and not r['verified_success']:
            tag='failed'
        ix=np.unique(np.r_[np.linspace(0,len(o)-1,min(120,len(o)),dtype=int),np.arange(0,min(len(o),45),2),np.clip(k+rel,0,len(o)-1)])
        for part in np.array_split(ix,max(1,int(np.ceil(len(ix)/64)))):
            h=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in part])).float();hh=net.decoder[:6](torch.cat([h[:,0],net.encoder(h.flatten(1))],1)).numpy()
            yy=np.zeros((len(part),22),'f');weights=np.ones(len(part),'f')*1.25
            for j,t in enumerate(part):
                off=t-k
                if tag!='failed' or off not in rel:continue
                cand=bank[side,off];v=keyvec(o,t);dist=np.array([np.linalg.norm(z[0]-v) for z in cand]);nn=dist.argsort()[:4]
                wt=1./np.maximum(dist[nn],.03)**2;wt/=wt.sum()
                target=np.einsum('i,ij->j',wt,np.array([cand[i][1] for i in nn]))
                baseline=raw[t,:12].clip(-1,1)-o[t,13:25]/scale[:12]
                delta=(target-baseline).clip(-.45,.45);w=np.sin(np.pi*(off+16)/22)**2
                # Move the swing plane and add a smaller stance-side counteraction.
                joint=np.zeros(12);joint[6*side:6*side+6]=[.8,.8,1.,.85,.55,.8];joint[6*(1-side):6*(1-side)+6]=[.25,.35,.5,.18,.2,.45]
                yy[j,:12]=w*delta*joint;weights[j]=18.;selected.append(dict(seed=r['seed'],offset=int(off),neighbors=[int(cand[i][2]) for i in nn]))
            X.append(hh);Y.append(yy);ww.extend(weights)
X=np.vstack(X);Y=np.vstack(Y);ww=np.array(ww);mu=X.mean(0);sd=X.std(0).clip(.04)
rr=Ridge(alpha=150.).fit((X-mu)/sd,Y,sample_weight=ww);coef=rr.coef_/sd;bias=rr.intercept_-coef@mu
for name,st in [('retrieved',.72),('retrieved-soft',.35)]:
    ck=torch.load(BASE,weights_only=True,map_location='cpu')
    ck['actor']['decoder.6.weight']+=torch.from_numpy(coef*st);ck['actor']['decoder.6.bias']+=torch.from_numpy(bias*st);torch.save(ck,H/(name+'.pt'))
dump(H/'retrieved-fit.json',dict(verified_first_strike_donors=len({z[2] for group in bank.values() for z in group}),paired_corrective_frames=len(selected),target_layouts=list(sorted({z[4] for group in bank.values() for z in group})),donor_links=selected))
print(len(selected),'corrections',len({z[2] for group in bank.values() for z in group}),'demonstrators')
