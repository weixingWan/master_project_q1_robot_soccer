"""Distill a registered delayed camera history into the unchanged course Actor architecture."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch
import yaml
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from fit import estimate,inverse
D=Path(__file__).resolve().parent;O=D/'temporal';O.mkdir(exist_ok=True)
sys.path.insert(0,str(D.parent))
import evaluate as ev
START,H,read,dump,digest=ev.START,ev.H,ev.read,ev.dump,ev.digest
torch.set_num_threads(1);torch.manual_seed(180818)
def policy():
    pack=torch.load(START,map_location='cpu',weights_only=True)
    net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
    net.load_state_dict(pack['actor']);return net,pack
def features():
    # Each scalar feature is a linear combination of legal inputs and can be folded into the first dense layer.
    rows=[]
    def row(*items):
        a=np.zeros(3950,dtype='f')
        for lag,chan,value in items:a[lag*79+chan]+=value
        rows.append(a)
    for t in range(0,20,2):
        for c in (6,7,8):row((t,c,1.))
        for c in (9,10,11,12):row((0,c,1.),(t+6,c,-1.))
    for lag in (0,8,22):
        for c in (0,1,3,4,5,9,10,11,12,13,16,19,22):row((lag,c,1.))
    return np.stack(rows)
def collect():
    net,_=policy();logs=D.parents[1];groups={};F=features();coords=[(np.flatnonzero(a),a[np.flatnonzero(a)]) for a in F]
    for row in read(logs/'kicking-assessment-collection/goals.json')['online']:
        m=read(logs.parent/row['metadata'])
        if m['split']=='train':groups.setdefault(m['base_case_index']%24,[]).append(row)
    chosen=[r for g in groups.values() for r in sorted(g,key=lambda x:hashlib.sha256(f"delayed-{x['seed']}".encode()).digest())[:24]]
    cc={'x':[],'a':[],'b':[],'z':[],'raw':[],'y':[],'c':[],'truth':[],'est':[],'active':[],'seed':[]}
    def part(h,active,y,truth,est,seed):
        v=torch.from_numpy(h).float();flat=v.flatten(1);a=net.encoder[:2](flat);b=net.encoder[2:4](a);z=net.encoder[4](b)
        xx=np.stack([(flat.numpy()[:,idx]*w).sum(1) for idx,w in coords],axis=1)
        data=(xx,a.numpy(),b.numpy(),z.numpy(),h[:,0],y,h[:,0,6:8],truth,est,active,np.full(len(h),seed))
        for k,u in zip(cc,data):cc[k].append(u.astype('f') if k not in ('active','seed') else u)
    for r in chosen:
        with np.load(logs.parent/r['trajectory']) as e:
            hits=np.flatnonzero(e['foot_ball_contact'].reshape(-1))
            if not len(hits):continue
            o=e['observations'];q=e['qpos'];k=int(hits[0]//10)
            ix=np.unique(np.clip(np.r_[np.linspace(0,k,22,dtype=int),np.arange(k-30,k+32,3),np.linspace(k,len(o)-1,12,dtype=int)],0,len(o)-1))
            h=np.stack([observation_history(o,int(i),e['initial_history']) for i in ix])
            truth=h[:,0,9:11]+inverse(q[ix,-7:-5]-[7.,0.],h[:,0,11:13]);cam=h[:,0,6:8];y,vis=estimate(h);active=vis&(ix<k)
            dy=np.zeros_like(cam);dy[active]=(y-cam)[active].clip(-1.2,1.2)
            part(h,active,dy,truth,y,r['seed'])
    seeds=np.unique(np.concatenate(cc['seed']));held=sorted(seeds,key=lambda i:hashlib.sha256(f'camera-split-{i}'.encode()).digest())[::6]
    # Exclude b973 missed episodes from positive supervision. Their approaches and postures are explicit preservation controls.
    for folder in ['learn/parent','prior/parent']:
        for f in sorted((D.parent/'balance'/folder).glob('[0-9]*.json')):
            m=read(f)
            if m['verified_success']:continue
            with np.load(f.with_suffix('.npz')) as e:
                o=e['obs'];ix=np.unique(np.r_[np.arange(0,min(len(o),120),4),np.linspace(0,len(o)-1,68,dtype=int)])
                h=np.stack([observation_history(o,int(i),e['initial']) for i in ix]);zero=np.zeros((len(ix),2),dtype='f')
                part(h,np.zeros(len(h),dtype=bool),zero,zero,zero,m['seed'])
    np.savez(O/'data.npz',**{k:np.concatenate(v) for k,v in cc.items()},held=held)
    print('cached',len(seeds),len(held),flush=True)
if __name__=='__main__' and sys.argv[1]=='data':collect()

def fit_temporal():
    from torch import nn
    dat=np.load(O/'data.npz');net,saved=policy();E=net.encoder;dec=net.decoder
    x,y,c,truth,reggt,raw=[torch.from_numpy(dat[k]).float() for k in ('x','y','c','truth','est','raw')]
    seed=dat['seed'];train=torch.from_numpy(~np.isin(seed,dat['held']));active=torch.from_numpy(dat['active']);ta=train&active
    va=~train&active;off=~train&~active
    # Use physically meaningful raw temporal features. Only features available to the deployed standard encoder enter the fit.
    mu=x[train].mean(0);sd=x[train].std(0).clamp_min(.035);xn=(x-mu)/sd
    mlp=nn.Sequential(nn.Linear(x.shape[1],32),nn.ELU(),nn.Linear(32,10),nn.ELU(),nn.Linear(10,2))
    opt=torch.optim.AdamW(mlp.parameters(),lr=.0025,weight_decay=.0005)
    on=ta.nonzero().flatten();hidden=(train&~active).nonzero().flatten()
    dist=lambda v: float(torch.linalg.vector_norm(v,dim=1).mean())
    best=None
    for i in range(1401):
        a=on[torch.randint(len(on),(112,))];b=hidden[torch.randint(len(hidden),(224,))];idx=torch.cat([a,b])
        pred=mlp(xn[idx])
        loss=nn.functional.smooth_l1_loss(pred,y[idx],beta=.12)
        opt.zero_grad();loss.backward();opt.step()
        if i%100==0:
            with torch.no_grad():
                pr=mlp(xn);err=dist((c+pr-truth)[va]);drift=dist(pr[off]);metric=err+.65*drift
                if best is None or metric<best[0]:
                    best=(metric,i,err,drift,{k:v.clone() for k,v in mlp.state_dict().items()})
    mlp.load_state_dict(best[4]);mlp.eval().requires_grad_(False)
    a=torch.from_numpy(dat['a']);b=torch.from_numpy(dat['b']);z=torch.from_numpy(dat['z'])
    # Factor the observed causal detector into the course's own two hidden encoder layers.
    # Fit compensation on seed-disjoint training states before overwriting a small number of channels.
    with torch.no_grad():
        new1=mlp[:2](xn);new2=mlp[2:4](new1);pred=mlp[4](new2)
        def reserve(layer,orig,new,count,fix):
            idx=train.nonzero().flatten()[::2]
            samp=orig[idx].double();mean=samp.mean(0);samp-=mean
            cov=samp.T@samp/len(samp);eye=torch.eye(len(mean),dtype=torch.float64)
            inv=torch.linalg.inv(cov+.00018*eye);order=(layer.weight.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
            drop=[v for v in order if v not in fix][:count]
            kept=[v for v in range(len(mean)) if v not in drop and v not in fix]
            # All protected feature weights keep their original values.
            regressors=torch.cat([orig[idx][:,kept],new[idx]],1).double();center=regressors.mean(0);regressors-=center
            gram=regressors.T@regressors/len(regressors);rr=regressors.T@samp[:,drop]/len(samp)
            coef=torch.linalg.solve(gram+.000065*torch.eye(len(center),dtype=gram.dtype),rr).float()
            old=layer.weight[:,drop].clone();layer.weight[:,kept]+=old@coef[:len(kept)].T
            layer.weight[:,drop]=old@coef[len(kept):].T
            layer.bias+=old@(mean[drop].float()-center.float()@coef)
            return drop
        protect0=set(torch.where((E[0].weight!=0).sum(1)<200)[0].tolist())
        protect2=set(torch.where((E[4].weight!=0).sum(0)<8)[0].tolist())|set(torch.where((E[2].weight!=0).sum(1)<200)[0].tolist())
        drop0=reserve(E[2],a,new1,32,protect0)
        first_w=mlp[0].weight/sd;E[0].weight[drop0]=first_w@torch.from_numpy(features());E[0].bias[drop0]=mlp[0].bias-first_w@mu
        a2=a.clone();a2[:,drop0]=new1
        b2=E[2:4](a2)
        # Regress the original removed mid-channel values on surviving current features.
        drop2=reserve(E[4],b2,new2,10,protect2)
        E[2].weight[drop2]=0;E[2].weight[torch.tensor(drop2)[:,None],torch.tensor(drop0)]=mlp[2].weight
        E[2].bias[drop2]=mlp[2].bias
        b2[:,drop2]=new2;z2=E[4](b2)
        base_action=dec(torch.cat([raw,z],1));comp=dec(torch.cat([raw,z2],1))
        # Fit two latent directions to reproduce the motor response that would follow corrected visible ball inputs.
        T=ta.nonzero().flatten()[::2];inputs=torch.cat([raw[T],z[T]],1)
        h0=dec[0](inputs);h1=dec[2](dec[1](h0));h2=dec[4](dec[3](h1))
        grad=lambda v: torch.exp(v.clamp(max=0))
        # Chunk Jacobians to avoid materializing a full history-by-256-by-256 buffer.
        mats=[];targets=[]
        for ix in torch.arange(len(T)).split(80):
            j=dec[6].weight[None]*grad(h2[ix])[:,None,:]
            j=(j@dec[4].weight)*grad(h1[ix])[:,None,:];j=(j@dec[2].weight)*grad(h0[ix])[:,None,:];j=j@dec[0].weight
            weight=torch.where(base_action[T[ix]].abs()<1.02,1.,.14)
            mats.append((j[:,:,79:]*weight[:,:,None]).reshape(-1,64).numpy())
            targets.append((j[:,:,6:8]*weight[:,:,None]).reshape(-1,2).numpy())
        M=np.concatenate(mats);YY=np.concatenate(targets);solver=Ridge(alpha=1.,fit_intercept=False).fit(M,YY)
        dirs=torch.tensor(solver.coef_.T).float();directions_error=float(np.mean((M@dirs.numpy()-YY)**2)/np.mean(YY**2))
        Wout=E[4].weight[:,drop2].clone();Bout=E[4].bias.clone();raw_corrected=raw.clone();raw_corrected[:,6:8]+=pred
        desired=dec(torch.cat((raw_corrected,z),1));desired_delta=desired-base_action;arms={}
        for tag,gain in [('temporal-soft',.38),('temporal-full',.82)]:
            E[4].weight[:,drop2]=Wout+gain*dirs@mlp[4].weight;E[4].bias.copy_(Bout+gain*dirs@mlp[4].bias)
            output=dec(torch.cat([raw,E[4](b2)],1))
            f=O/(tag+'.pt');torch.save({**saved,'actor':net.state_dict()},f)
            rms=lambda v:float(torch.sqrt(v.square().mean()))
            arms[tag]=dict(sha256=digest(f),active_motor_delta_rms=rms((output-base_action)[va]),held_imitation_error=rms((output-base_action-gain*desired_delta)[va]),ideal_action_change_rms=rms(gain*desired_delta[va]),held_off_action_change_rms=rms((output-base_action)[off]))
    report=dict(parent=H,train_trajectories=len(np.unique(seed[train.numpy()])),held_trajectories=len(dat['held']),held_active_frames=int(va.sum()),
                raw_error_m=dist((c-truth)[va]),registered_error_m=dist((reggt-truth)[va]),distilled_error_m=best[2],held_off_displacement_m=best[3],
                epoch=best[1],output_motor_transport_relative_mse=directions_error,compression_action_rms=rms((comp-base_action)[~train]),reserved_first=drop0,reserved_second=drop2,models=arms)
    dump(O/'fit.json',report);print(report,flush=True)
def screen(tag,panel):
    ev.D=O;ev.prior.PANELS['temporal-select']=(18_470_000,[6,8,10,11,2,13,15,18,20,17,1,22],'train')
    ev.prior.PANELS['temporal-confirm']=(18_475_000,list(range(24)),'train')
    return ev.evaluate(panel,tag,START if tag=='starting' else O/(tag+'.pt'))
if __name__=='__main__' and sys.argv[1]=='fit':fit_temporal()
if __name__=='__main__' and sys.argv[1]=='screen':
    for tag in sys.argv[3:]:screen(tag,sys.argv[2])

def history_transport(only_inputs=False):
    # The actor also consumes 50 delayed ball reports through its encoder. Learn the corresponding latent correction.
    net,saved=policy();E=net.encoder;logs=D.parents[1];groups={};data=np.load(O/'data.npz')
    original=read(O/'fit.json');drop0=original['reserved_first'];drop2=original['reserved_second']
    soft=torch.load(O/'temporal-soft.pt',weights_only=True);full=torch.load(O/'temporal-full.pt',weights_only=True)
    compiled=policy()[0];compiled.load_state_dict(soft['actor']);EC=compiled.encoder
    for row in read(logs/'kicking-assessment-collection/goals.json')['online']:
        m=read(logs.parent/row['metadata'])
        if m['split']=='train':groups.setdefault(m['base_case_index']%24,[]).append(row)
    chosen=[r for g in groups.values() for r in sorted(g,key=lambda q:hashlib.sha256(f"delayed-{q['seed']}".encode()).digest())[:24]]
    zs=[];ds=[];cursor=0
    for r in chosen:
        with np.load(logs.parent/r['trajectory']) as e:
            hit=np.flatnonzero(e['foot_ball_contact'].reshape(-1))
            if not len(hit):continue
            k=int(hit[0]//10);o=e['observations'];pad=e['initial_history'];adjusted=o.copy()
            ix=np.unique(np.clip(np.r_[np.linspace(0,k,22,dtype=int),np.arange(k-30,k+32,3),np.linspace(k,len(o)-1,12,dtype=int)],0,len(o)-1))
            for jj in range(0,k,64):
                ids=np.arange(jj,min(k,jj+64));hist=np.stack([observation_history(o,int(i),pad) for i in ids])
                pos,vis=estimate(hist);adjusted[ids[vis],6:8]+=np.clip(pos[vis]-o[ids[vis],6:8],-1.2,1.2)
            orig=data['z'][cursor:cursor+len(ix)];mask=data['active'][cursor:cursor+len(ix)];cursor+=len(ix)
            h=torch.tensor(np.stack([observation_history(adjusted,int(i),pad) for i in ix]))
            if only_inputs:
                oldh=np.stack([observation_history(o,int(i),pad) for i in ix]);dc=(h[:,:,6:8].numpy()-oldh[:,:,6:8]).reshape(len(ix),100);dc[~mask]=0.;ds.append(dc)
            else:
                dz=E(h.flatten(1)).numpy()-orig;dz[~mask]=0;zs.append(dz)
    if only_inputs:
        inp=np.zeros((len(data['seed']),100),dtype='f');dd=np.concatenate(ds);inp[:len(dd)]=dd;np.savez_compressed(O/'history-input.npz',delta=inp);return
    zs=np.concatenate(zs);target=np.zeros_like(data['z']);target[:len(zs)]=zs
    x=torch.from_numpy(data['x']);a=torch.from_numpy(data['a']);raw=torch.from_numpy(data['raw']);z=torch.from_numpy(data['z'])
    train=~np.isin(data['seed'],data['held']);active=data['active'];va=~train&active;off=~train&~active
    # Recover the compact linear feature map, then evaluate the exactly embedded nonlinear coordinates.
    maps=features().astype('d');w=(EC[0].weight[drop0].numpy().astype('d')@maps.T)@np.linalg.pinv(maps@maps.T)
    n1=torch.nn.functional.elu(x@torch.tensor(w.T.copy(),dtype=torch.float32)+EC[0].bias[drop0])
    a[:,drop0]=n1;hidden=EC[2:4](a);mid=hidden[:,drop2].numpy()
    reg=Ridge(alpha=1.).fit(mid[train],target[train],sample_weight=np.where(active[train],1.,2.2))
    # Keep the direct-ball steer; add the separately supervised history-latent steer on the same ten channels.
    meanweight=(full['actor']['encoder.4.weight'][:,drop2]-soft['actor']['encoder.4.weight'][:,drop2])/(.82-.38)
    meanbias=(full['actor']['encoder.4.bias']-soft['actor']['encoder.4.bias'])/(.82-.38)
    basew=soft['actor']['encoder.4.weight'][:,drop2]-.38*meanweight;baseb=soft['actor']['encoder.4.bias']-.38*meanbias
    xy=torch.from_numpy(data['y']);idealobs=raw.clone();idealobs[:,6:8]+=xy
    src=net.decoder(torch.cat([raw,z],1));ideal=net.decoder(torch.cat([idealobs,z+torch.from_numpy(target)],1));rms=lambda v:float(torch.as_tensor(v).square().mean().sqrt())
    allarms={}
    for name,gain in [('history-soft',.38),('history-full',.82)]:
        EC[4].weight[:,drop2]=basew+gain*(meanweight+torch.from_numpy(reg.coef_))
        EC[4].bias.copy_(baseb+gain*(meanbias+torch.from_numpy(reg.intercept_)))
        out=compiled.decoder(torch.cat([raw,EC[4](hidden)],1));f=O/(name+'.pt');torch.save({**saved,'actor':compiled.state_dict()},f)
        allarms[name]=dict(sha256=digest(f),active_action_rms=rms((out-src)[va]),off_action_rms=rms((out-src)[off]),goal_rms=rms(gain*(ideal-src)[va]),active_motor_imitation_rmse=rms((out-src-gain*(ideal-src))[va]))
    dump(O/'history-fit.json',dict(active_latent_target_rms=rms(target[va]),active_latent_error=rms(reg.predict(mid[va])-target[va]),native_correction_rms=rms((ideal-src)[va]),models=allarms));print(allarms,flush=True)
if __name__=='__main__' and sys.argv[1]=='history':history_transport()
def folded_input():
    if not (O/'history-input.npz').exists():history_transport(only_inputs=True)
    net,saved=policy();data=np.load(O/'data.npz');x=data['x'];y=np.load(O/'history-input.npz')['delta'];seed=data['seed'];A=data['active']
    train=~np.isin(seed,data['held']);on=~train&A;off=~train&~A
    mu=x[train].mean(0);sd=x[train].std(0).clip(.04);z=(x-mu)/sd
    model=Ridge(alpha=150).fit(z[train],y[train],sample_weight=np.where(A[train],1.,2.))
    co=model.coef_/sd[None,:];bias=model.intercept_-co@mu;fullmap=torch.from_numpy(co@features());b=torch.from_numpy(bias)
    camcols=np.array([79*j+k for j in range(50) for k in (6,7)])
    W=net.encoder[0].weight;out={}
    report=dict(held_active_y_rms=float(np.sqrt(np.mean(y[on]**2))),
                held_input_approx_rmse=float(np.sqrt(np.mean((model.predict(z[on])-y[on])**2))),
                held_active_current_error_m=float(np.linalg.norm(data['c'][on]+model.predict(z[on])[:,:2]-data['truth'][on],axis=1).mean()),
                withheld_gate_drift_m=float(np.linalg.norm(model.predict(z[off])[:,:2],axis=1).mean()))
    for name,gain in [('folded-soft',.26),('folded-full',.62)]:
        weights={k:v.clone() for k,v in saved['actor'].items()}
        weights['encoder.0.weight']+=gain*(W[:,camcols]@fullmap);weights['encoder.0.bias']+=gain*(W[:,camcols]@b)
        # The current-frame ball remains available to the original action decoder independently.
        f=O/(name+'.pt');torch.save({**saved,'actor':weights},f);out[name]=digest(f)
    report['models']=out;dump(O/'folded-fit.json',report);print(report,flush=True)
if __name__=='__main__' and sys.argv[1]=='fold':folded_input()

def verify_embedded():
    # Reconstruct the 2D readout from the installed rank-two transport and verify using real sensor histories.
    net,_=policy();E=net.encoder;dec=net.decoder;d=np.load(O/'data.npz');train=~np.isin(d['seed'],d['held'])
    T=np.flatnonzero(train&d['active'])[::2];z=torch.from_numpy(d['z'][T]);r=torch.from_numpy(d['raw'][T]);x=torch.cat([r,z],1)
    p=dec[0](x);q=dec[2](dec[1](p));s=dec[4](dec[3](q));out=dec[6](dec[5](s));M=[];Y=[]
    for ii in torch.arange(len(T)).split(80):
        der=lambda a:torch.exp(a.clamp(max=0))
        J=dec[6].weight[None]*der(s[ii])[:,None,:];J=J@dec[4].weight*der(q[ii])[:,None,:];J=J@dec[2].weight*der(p[ii])[:,None,:];J=J@dec[0].weight
        w=torch.where(out[ii].abs()<1.02,1.,.14);M.append((J[:,:,79:]*w[:,:,None]).reshape(-1,64).numpy());Y.append((J[:,:,6:8]*w[:,:,None]).reshape(-1,2).numpy())
    U=Ridge(alpha=1.,fit_intercept=False).fit(np.concatenate(M),np.concatenate(Y)).coef_.T
    raw1=torch.load(O/'temporal-soft.pt',weights_only=True)['actor'];raw2=torch.load(O/'temporal-full.pt',weights_only=True)['actor']
    drop=read(O/'fit.json')['reserved_second']
    read_w=np.linalg.pinv(U.astype('d'))@((raw2['encoder.4.weight'][:,drop]-raw1['encoder.4.weight'][:,drop]).numpy()/.44)
    read_b=np.linalg.pinv(U.astype('d'))@((raw2['encoder.4.bias']-raw1['encoder.4.bias']).numpy()/.44)
    chosen=set(map(int,d['held']));net.load_state_dict(torch.load(O/'history-soft.pt',weights_only=True)['actor'])
    logs=D.parents[1];results=[]
    for row in read(logs/'kicking-assessment-collection/goals.json')['online']:
        seed=row['seed']
        if seed not in chosen:continue
        with np.load(logs.parent/row['trajectory']) as ep:
            o=ep['observations'];idx=np.flatnonzero(ep['foot_ball_contact'].reshape(-1));k=idx[0]//10
            times=np.unique(np.clip(np.r_[np.linspace(0,k,22,dtype=int),np.arange(k-30,k+32,3),np.linspace(k,len(o)-1,12,dtype=int)],0,len(o)-1))
            h=np.stack([observation_history(o,int(i),ep['initial_history']) for i in times]);x=torch.from_numpy(h)
            ch=net.encoder[:4](x.flatten(1))[:,drop].numpy()
            pred=ch@read_w.T+read_b;mask=(d['seed']==seed);A=d['active'][mask]
            results.append((pred,A,d['c'][mask],d['truth'][mask],d['est'][mask]))
    pred,active,c,truth,est=[np.concatenate(t) for t in zip(*results)]
    stat=lambda v:float(np.linalg.norm(v,axis=1).mean())
    audit=dict(held_trajectories=len(results),active_frames=int(active.sum()),raw=stat((c-truth)[active]),registered=stat((est-truth)[active]),standard_hidden_readout=stat((c+pred-truth)[active]),held_off_displacement=stat(pred[~active]),transport_rank=int(np.linalg.matrix_rank(U)))
    dump(O/'encoded-readout.json',audit);print(audit)
if __name__=='__main__' and sys.argv[1]=='verify':verify_embedded()

def report():
    raw=read(O/'encoded-readout.json');fit=read(O/'fit.json')
    r=O/'runs';p=r/'temporal-confirm';child=p/'history-soft';parent=p/'starting';out=[]
    for f in sorted(child.glob('[0-9]*.json')):
        a,b=read(parent/f.name),read(f)
        out.append(dict(seed=b['seed'],layout=b['layout'],parent=a['terminal_cause'],candidate=b['terminal_cause'],parent_first=a['first_strike'],candidate_first=b['first_strike'],parent_release=a['release'],candidate_release=b['release']))
    counts=dict(rescues=sum(v['parent']!='goal' and v['candidate']=='goal' for v in out),losses=sum(v['parent']=='goal' and v['candidate']!='goal' for v in out),episodes=out)
    dump(O/'paired.json',counts);a,b=read(parent/'summary.json'),read(child/'summary.json')
    lines=['# Registered temporal ball estimate','',f'The standard history-soft Actor scored {b["all"]["goals"]}/24 goals, including {b["all"]["first"]} first-strike goals, on the independent all-layout training draw. The starting Actor scored {a["all"]["goals"]}/24 with {a["all"]["first"]} first-strike goals. The candidate rescued {counts["rescues"]} previous misses and lost {counts["losses"]} previous goals. Falls changed from {a["all"]["falls"]} to {b["all"]["falls"]}.','',
'| Standard Actor | Selection goals / 12 | First-strike / 12 | Falls / 12 |','|---|---:|---:|---:|']
    for fp in sorted((r/'temporal-select').glob('*/summary.json')):
        c=read(fp)['all'];lines.append(f'| {fp.parent.name} | {c["goals"]} | {c["first"]} | {c["falls"]} |')
    lines.extend(['',f'The source was the b973 kicking checkpoint. Training used {fit["train_trajectories"]} trajectories, including unsuccessful b973 approaches with the original action as the preservation target. A disjoint set of {raw["held_trajectories"]} trajectories provided {raw["active_frames"]} eligible, visible pre-strike frames for position checks. Mean planar error was {raw["raw"]:.3f} m in the raw sensor, {raw["registered"]:.3f} m in the analytic multi-frame estimate, and {raw["standard_hidden_readout"]:.3f} m measured from the deployed Actor’s embedded temporal features. On held inactive frames, the mean position shift was {raw["held_off_displacement"]:.3f} m.','',
'The estimator uses local ball observations and visibility, past and current goal coordinates and heading, and measured motion across the student’s 50-frame history. It learns the registered location using the normal encoder’s first two layers. The history-soft Actor also approximates the action-relevant latent change produced by correcting earlier visible frames. Post-contact and hidden examples retain the original motor target during fitting. Inference uses the strict-load standard Actor and the unmodified course playback.','',
f'The nominated screening checkpoint is history-soft.pt. SHA-256 is {digest(O/"history-soft.pt")}. Full matched results are in paired.json. The encoded-readout audit and fitting metrics are in encoded-readout.json, history-fit.json and fit.json.'])
    (O/'results.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__' and sys.argv[1]=='report':report()
