"""Transfer a learned camera-search branch without overwriting independently learned launch timing."""
import argparse
from pathlib import Path
import numpy as np
import torch
import yaml
from expert.dataset import observation_history
from expert.runtime import ROOT as EXPERT
from q1_soccer.models import VisionPolicy
from review import BASE,ROOT,SHA,digest,dump,read

def main():
    args=argparse.ArgumentParser()
    args.add_argument('search',type=Path);args.add_argument('out',type=Path)
    opts=args.parse_args()
    torch.set_num_threads(1);torch.manual_seed(3480);g=np.random.default_rng(3480)
    old=ROOT.parent/'kicking-from25'
    source=old/'candidate/actor.pt'
    assert digest(BASE)==SHA
    assert digest(source)=='979239e59b85c5a6a4739f02f26ffbe315b739c2ed067347b0557b25a985f25d'
    parent=torch.load(BASE,weights_only=True,map_location='cpu')['actor']
    gaze=torch.load(opts.search,weights_only=True,map_location='cpu')['actor']
    package=torch.load(source,weights_only=True,map_location='cpu')
    net=VisionPolicy(yaml.safe_load((EXPERT/'configs/Q1.yaml').read_text())).eval().requires_grad_(False)
    net.load_state_dict(package['actor']);E=net.encoder
    def changed_rows(A,B):
        return torch.where((A!=B).any(1))[0].tolist()
    def branches(state):
        rows=changed_rows(state['encoder.0.weight'],parent['encoder.0.weight'])
        b=state['encoder.2.weight'];mids=torch.where(((b!=0).sum(1)<100)&(b!=parent['encoder.2.weight']).any(1))[0].tolist()
        return rows,mids
    A,B=branches(gaze);keep0,keep1=branches(package['actor'])
    study=ROOT.parent/'kicking-full-goal-20261206';clock=read(study/'native_rl/routed.json')['lanes']
    if not A:B=changed_rows(gaze['encoder.2.weight'],parent['encoder.2.weight'])
    assert B and len(B)<=20 and keep0 and keep1 and all(torch.equal(v,parent[k]) for k,v in gaze.items() if k.startswith('decoder'))
    assert not A or all(set(torch.where(gaze['encoder.2.weight'][i]!=0)[0].tolist())<=set(A+clock[0]) for i in B)
    refs={}
    for row in read(study/'training-goals.json')['trajectories']:refs.setdefault(int(row['seed']),study/row['trajectory'])
    for sub in ['training','training-near-right']:
        dr=old/'contact'/sub
        for seed,_ in read(dr/'manifest.json')['goals']:refs[seed]=dr/(str(seed)+'.npz')
    h0=[];h1=[];obs=[];old_port=[];seeds=[]
    for seed,path in sorted(refs.items()):
        with np.load(path) as q:
            o=q['observations'];ini=q['initial_history']
            t=np.unique(np.r_[np.arange(min(len(o),64),step=3),g.integers(len(o),size=35)])
            h=torch.from_numpy(np.stack([observation_history(o,int(i),ini) for i in t]))
        old_port.append(torch.nn.functional.elu(torch.nn.functional.linear(h.flatten(1),parent['encoder.0.weight'][keep0],parent['encoder.0.bias'][keep0])))
        x=E[:2](h.flatten(1));h0.append(x);h1.append(E[2:4](x));obs.append(h[:,0]);seeds.extend([seed]*len(t))
    h0,h1,obs=map(torch.cat,(h0,h1,obs));staged=np.isin(seeds,sorted(refs)[::6]);tr=torch.from_numpy(~staged)
    z=E[4](h1);action=net.decoder(torch.cat((obs,z),1))
    def reserve(v,layer,n,protect):
        v=v[tr].double();m=v.mean(0);v-=m;cov=v.T@v/len(v);eye=torch.eye(len(m),dtype=v.dtype)
        inv=torch.linalg.inv(cov+.0005*eye);order=(layer.weight.norm(dim=0)/inv.diag().sqrt()).argsort().tolist()
        drop=[i for i in order if i not in protect][:n];ret=[i for i in range(len(m)) if i not in drop and i not in protect]
        rho=torch.linalg.solve(cov[ret][:,ret]+.00008*eye[:len(ret),:len(ret)],cov[ret][:,drop]).float()
        w=layer.weight[:,drop].clone();layer.weight[:,ret]+=w@rho.T;layer.bias+=w@(m[drop].float()-m[ret].float()@rho);layer.weight[:,drop]=0.
        return drop
    U=reserve(h0,E[2],len(A),set(keep0+clock[0])) if A else []
    V=reserve(h1,E[4],len(B),set(keep1+[clock[1]]))
    # With ports still disconnected, estimate compression alone on held-back train seeds.
    compressed=net.decoder(torch.cat((obs[~tr],E[4](E[2:4](h0[~tr]))),1))
    err=float((compressed-action[~tr]).square().mean().sqrt())
    if A:
        E[0].weight[U]=gaze['encoder.0.weight'][A];E[0].bias[U]=gaze['encoder.0.bias'][A]
    else:
        # These two source gates use the existing 1024-unit features. The previous
        # launch learner reused 20 of them. Reconstruct their original contribution
        # from ordinary, unchanged sensors in seed-grouped training.
        ret=[j for j in range(h0.shape[1]) if j not in keep0+clock[0]]
        X=h0[tr][:,ret].double();y=torch.cat(old_port)[tr].double()@gaze['encoder.2.weight'][B][:,keep0].T.double()
        mx=X.mean(0);my=y.mean(0);X-=mx;y-=my
        cw=torch.linalg.solve(X.T@X+.08*torch.eye(len(ret)),X.T@y).float();cb=my.float()-mx.float()@cw
    E[2].weight[V]=0.
    for dst,src in zip(V,B):
        if A:
            E[2].weight[dst,U]=gaze['encoder.2.weight'][src,A];E[2].weight[dst,clock[0]]=gaze['encoder.2.weight'][src,clock[0]]
            E[2].bias[dst]=gaze['encoder.2.bias'][src]
        else:
            col=B.index(src);E[2].weight[dst]=gaze['encoder.2.weight'][src];E[2].weight[dst,keep0]=0
            E[2].weight[dst,ret]+=cw[:,col];E[2].bias[dst]=gaze['encoder.2.bias'][src]+cb[col]
    E[4].weight[:,V]=gaze['encoder.4.weight'][:,B]
    opts.out.parent.mkdir(exist_ok=True,parents=True);assert not opts.out.exists()
    torch.save(dict(package,actor=net.state_dict()),opts.out)
    dump(opts.out.with_suffix('.json'),dict(parent=SHA,projected_launch=digest(source),search_actor=digest(opts.search),search_source=str(opts.search),training_seeds=len(refs),held_out_frames=int((~tr).sum()),isolated_compression_action_rms=err,search_ports=[A,B],new_ports=[U,V],sha256=digest(opts.out)))
if __name__=='__main__':main()
