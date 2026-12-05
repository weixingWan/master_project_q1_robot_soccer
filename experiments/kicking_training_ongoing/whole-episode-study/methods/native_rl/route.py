"""Route a causal reset clock through surplus units of the standard teacher Actor.

Each clock sample reads projected gravity from a different history frame. A repeated
upright reset gives exactly zero tilt, whereas support dynamics break that equality as
soon as simulation starts. The course Actor has no time input. Mature state windows
therefore hand control back to the same compacted gait.
"""
import json, random
from pathlib import Path
import torch, yaml, numpy as np
from mechanisms import ROOT,HERE,EXPERT,VisionPolicy,TEACHER_SHA256
from expert.dataset import observation_history
torch.set_num_threads(1)
torch.manual_seed(338)
D=HERE/"native_rl"
cfg=yaml.safe_load((EXPERT/"configs/Q1.yaml").read_text())
teacher=VisionPolicy(cfg,ROOT/"shared/supermimic/expert/checkpoints/model_17800.pth").eval().requires_grad_(False)
rows=json.loads((ROOT/"logs/kicking-assessment-collection/goals.json").read_text())["online"]
archives=[ROOT/r["trajectory"] for r in random.Random(8881).sample(rows,50)]
settles=sorted((HERE/"native/launchdata/settle").glob("*.npz"))
files=archives+settles
manifest=D/"route-fit-sources.json"
if manifest.exists():
    files=[ROOT/name for name in json.loads(manifest.read_text())]
    settles=files[len(archives):]
else:
    manifest.write_text(json.dumps([str(f.relative_to(ROOT)) for f in files],indent=2))
seeds=np.random.default_rng(127)
E=teacher.encoder;A=teacher.decoder
parts=[]
lags=np.array([4,8,12,16,20,24,28])
for i,f in enumerate(files):
    with np.load(f) as data: o,initial=data["observations"],data["initial_history"]
    times=np.unique(np.r_[np.arange(0,42,2),seeds.choice(np.arange(42,len(o)),min(40,len(o)-42),False)])
    h=torch.tensor(np.stack([observation_history(o,int(t),initial) for t in times])).float()
    a=E[:2](h.flatten(1));b=E[2:4](a);z=E[4](b)
    d0=A[:2](torch.cat((h[:,0],z),1));d1=A[2:4](d0);pre=A[4](d1);d2=A[5](pre)
    clk=torch.nn.functional.elu(-(2**20)*(1+h[:,lags,2]))
    parts.append((a,b,z,d0,d1,d2,clk,A[6](d2),h[:,0].clone(),torch.tensor(times),torch.full((len(times),),i%7!=3),torch.full((len(times),),i>=len(archives))))
a,b,z,d0,d1,d2,clk,y,o,t,fit,settled=[torch.cat(x) for x in zip(*parts)]
del parts
pol=VisionPolicy(cfg).eval().requires_grad_(False);pol.load_state_dict(teacher.state_dict())
ep,de=pol.encoder,pol.decoder
# Fit the removed neurons' original activations using the remaining ones before reassigning them.
def free_neurons(X,W,bias,count):
    xx=X[fit].double()
    m=xx.mean(0);xx-=m
    cov=xx.T@xx/len(xx)
    p=torch.linalg.inv(cov+torch.eye(len(m))*.002)
    rank=(W.norm(dim=0)/p.diag().sqrt()).argsort()
    freed=rank[:count].tolist()
    stay=sorted(rank[count:].tolist())
    coef=torch.linalg.solve(cov[stay][:,stay]+torch.eye(len(stay))*.002,cov[stay][:,freed]).float()
    intercept=m[freed].float()-m[stay].float()@coef
    old=W[:,freed].clone()
    W[:,stay]+=old@coef.T
    bias.add_(old@intercept)
    W[:,freed]=0.
    return freed
ca=free_neurons(a,ep[2].weight,ep[2].bias,len(lags))
cb=free_neurons(b,ep[4].weight,ep[4].bias,1)[0]
cz=free_neurons(z,de[0].weight[:,79:],de[0].bias,1)[0]
c0=free_neurons(d0,de[2].weight,de[2].bias,1)[0]
c1=free_neurons(d1,de[4].weight,de[4].bias,1)[0]
c2=free_neurons(d2,de[6].weight,de[6].bias,2)
def wire(layer,row,ins,vals,bias=0.):
    layer.weight[row]=0.;layer.weight[row,ins]=vals;layer.bias[row]=bias
for cut,lag in zip(ca,lags): wire(ep[0],cut,int(lag)*79+2,-float(2**20),-float(2**20))
wire(ep[2],cb,ca,1/len(ca),1.)
wire(ep[4],cz,cb,1.)
wire(de[0],c0,79+cz,1.)
wire(de[2],c1,c0,1.)
wire(de[4],c2[0],c1,1.)
# Use a second nonlinear gate only for the mean action as thresholds approach saturation.
wire(de[4],c2[1],c1,-4.)
MOD=[i for i in range(128) if i not in c2]
a[:,ca]=clk
now_b=ep[2:4](a);now_z=ep[4](now_b)
now_d0=de[:2](torch.cat((o,now_z),1));now_d1=de[2:4](now_d0)
pre=de[4](now_d1)
g=now_d1[:,c1:c1+1]
target=y*((t-5)/25).clamp(0,1)[:,None]
w=de[6].weight[:,MOD]; bias=de[6].bias
oldscale=de[4].weight[MOD,c1].clone()
idx=fit.nonzero().flatten()
weights=(torch.where(settled,4.,1.)*torch.where(t<40,1.,.15))[fit]
# Fit only the suppression associated with clock (no changes to original behavior at clock=0).
slopes=torch.nn.Parameter(-4*torch.ones(len(MOD)))
correction=torch.nn.Parameter(torch.zeros(22,2))
opt=torch.optim.Adam([slopes,correction],lr=.025)
def act(i):
    activ=torch.nn.functional.elu(pre[i][:,MOD]+g[i]*slopes)
    return activ@w.T+bias+pre[i][:,c2[:1]]@correction[:,:1].T+torch.nn.functional.elu(pre[i][:,c2[1:]])@correction[:,1:].T
for step in range(1701):
    ix=idx[torch.multinomial(weights,160,replacement=True)]
    pred=act(ix)
    loss=(pred-target[ix]).square().mean()
    opt.zero_grad();loss.backward();opt.step()
def save(name):
    with torch.no_grad():
        pred=act(torch.arange(len(a))); early=(t<30)&(~fit);late=(t>50)&(~fit)
        out=dict(name=name,source_episodes=len(files),settled=len(settles),lanes=[ca,cb,cz,c0,c1,c2],clock_mae=float((g[:,0]-(1-((t-5)/25).clamp(0,1))).abs().mean()),early_teacher_rmse=float((y[early]-target[early]).square().mean().sqrt()),early_candidate_rmse=float((pred[early]-target[early]).square().mean().sqrt()),late_action_rmse=float((pred[late]-y[late]).square().mean().sqrt()),early_first5_error=float((pred[(t<=5)&(~fit)]).square().mean().sqrt()))
        de[4].weight[MOD,c1]=oldscale+slopes
        de[6].weight[:,c2]=correction
        print(out,flush=True)
        torch.save(dict(format="primebot_supermimic_soccer_v1",actor=pol.state_dict(),teacher_sha256=TEACHER_SHA256),D/f"{name}.pt")
        (D/f"{name}.json").write_text(json.dumps(out,indent=2))
save("routed")
