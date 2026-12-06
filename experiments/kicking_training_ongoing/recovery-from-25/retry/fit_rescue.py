"""Fit a portable action head from causally matched online corrections."""
import json
import numpy as np
import torch
from sklearn.linear_model import Ridge
from expert.dataset import observation_history
from q1_soccer.play import StudentPlayback
from panel import HERE,INCUMBENT,dump,digest,HASH

p=StudentPlayback(INCUMBENT,reset_mode="default").player.policy.policy
p.requires_grad_(False)
native=HERE/"retry-fit/parent";actors=[];z=[];labels=[];weights=[];keys=[];rows=[]
rng=np.random.default_rng(235)
def save(n,weight,bias,strength):
    ck=torch.load(INCUMBENT,map_location="cpu",weights_only=True)
    ck["actor"]["decoder.6.weight"]+=strength*torch.as_tensor(weight).float()
    ck["actor"]["decoder.6.bias"]+=strength*torch.as_tensor(bias).float()
    dest=HERE/(n+".pt");torch.save(ck,dest);return digest(dest)
def add(seed,zpath,inds,target,weight):
    with np.load(zpath) as q:
        o,ini,act=q["observations"],q["initial_history"],q["raw_actions"]
        for chunk in np.array_split(inds,max(1,int(np.ceil(len(inds)/64)))):
            if not len(chunk):continue
            hist=torch.tensor(np.stack([observation_history(o,int(i),ini) for i in chunk])).float()
            h=p.decoder[:6](torch.cat([hist[:,0],p.encoder(hist.flatten(1))],1))
            base=p.decoder[6](h)
            y=(torch.tensor(act[chunk]).clamp(-1,1)-base.clamp(-1,1)).clamp(-.85,.85) if target else torch.zeros_like(base)
            # Preserve unclamped output outside the physical action envelope.
            if target:
                y=torch.where(y.abs()>.00001,(y+base.clamp(-1,1)-base).clamp(-1.5,1.5),y)
            z.append(h.numpy());labels.append(y.numpy());weights.extend([weight]*len(h));keys.extend([seed]*len(h))
rescued=sorted((HERE/"matched").glob("*/rescued.npz"))+sorted((HERE/"causal").glob("*/rescued.npz"))
if not rescued:
    dump(HERE/"online-fit.json",dict(verified_training_rescues=0))
    print("No paired training rescues available.")
    raise SystemExit
for file in rescued:
    root=file.parent;seed=int(root.name)
    r=next(v for v in (json.loads(q.read_text()) for q in root.glob("*.json")) if v["success"])
    if "intervention" not in r:
        r["intervention"]="learned-after-contact"
        r["start_time_s"]=r["first_switch_s"]
    start=int(np.ceil(r["start_time_s"]/.02))
    with np.load(file) as a:n=len(a["observations"])
    duration={"search":400,"chase":800,"learned-after-contact":n}.get(r["intervention"],35)
    active=np.arange(start,min(start+duration,n))
    if len(active)>400:active=np.sort(rng.choice(active,400,replace=False))
    add(seed,file,active,True,6.); rows.append(dict(seed=seed,start=start,end=int(active[-1]),mode=r["intervention"],bouts=r["bouts_before_goal_line"]))
    after=np.arange(min(n,start+duration+1),n,6);add(seed,file,after,False,.4)
for file in sorted(native.glob("*.npz")):
    seed=int(file.stem)
    with np.load(file) as a:n=len(a['observations'])
    r=json.loads(file.with_suffix(".json").read_text())
    if r["first_touch_s"] is None:selected=np.arange(n)
    else:
        # Match posture, approach and post-strike gait states from parent behavior.
        tt=int(r["first_touch_s"]/.02);selected=np.r_[np.arange(0,max(0,tt-10)),np.arange(min(tt+55,n),n)]
    if not len(selected):continue
    add(seed,file,rng.choice(selected,min(260,len(selected)),replace=False),False,.6)
z=np.concatenate(z);y=np.concatenate(labels);w=np.asarray(weights)
ridge=Ridge(alpha=40).fit(z,y,sample_weight=w)
m=np.asarray(w)>1
def rms(x):return float((x**2).mean()**.5)
hashes={n:save(n,ridge.coef_,ridge.intercept_,s) for n,s in (("retry-matched",1.),("retry-matched-soft",.5))}
dump(HERE/"online-fit.json",dict(parent=HASH,models=hashes,verified_training_rescues=len(rows),unique_rescued_starts=len({r["seed"] for r in rows}),rescues=rows,native_control_frames=int(sum(~m)),correction_frames=int(sum(m)),parent_train_error=rms(y[m]),corrected_train_error=rms((y-ridge.predict(z))[m]),control_rms=rms(ridge.predict(z)[~m])))
print(len(rows),"verified paired rescues",hashes,flush=True)
