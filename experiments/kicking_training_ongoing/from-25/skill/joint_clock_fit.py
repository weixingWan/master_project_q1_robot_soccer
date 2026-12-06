"""Fit and qualify a joint gravity/previous-command reset clock using training folds."""
import json
import numpy as np
from panels import HERE,STUDY,atomic
index=json.loads((STUDY/"native_rl/strike-data.json").read_text())
policy=json.loads((HERE/"action-clock-audit.json").read_text())
u=np.array(policy["direction"]); old=[8,16,24,28];new=[12,25,37,43]
stats={};traindelay=[];held=[];low=1.e9;high=-1.e9
for r in index:
    with np.load(HERE.parents[2]/r["trajectory"]) as z:o=z["observations"]
    act=o[:,57:]@u;g=-(2**20)*(1+o[:,2]); assert abs(act[0])<1e-12
    y=np.exp(np.minimum(0.,g)); j=next((idx for idx,prob in enumerate(y[:16]) if prob<.5),16)
    if not r["offline_holdout"]:traindelay.append(j);continue
    held.append((act,g));low=min(low,np.min(act[1:]));high=max(high,np.max(act[1:]))
shift=int(np.median(traindelay))-1
offset=max(0,min(shift,5)); strength=40.
for key in ("gravity","joint"):
    reset=[];soft=[];padded=regular=active=hits=0;mature=first_hits=0
    for act,g in held:
        t=np.arange(len(g));ref=(t==0)
        # At a pre-motion reset the previous command is exactly zero.
        sg=np.exp(np.minimum(0.,g-(strength*act if key=="joint" else 0)))
        padded+=int(ref.sum());hits+=int((sg[ref]>.5).sum())
        regular+=len(t)-1;first_hits+=int((sg[~ref]>.5).sum())
        mature+=int((t>=50).sum());active+=int((sg[t>=50]>.01).sum())
        def pulse(lags):
            ix=np.maximum(t[:,None]-np.array(lags),0)
            past=np.maximum(ix-offset,0)
            gate=g[ix]-(strength*act[past] if key=="joint" else 0.)
            return np.exp(np.minimum(gate,0.)).mean(1)
        late=(pulse(new)-pulse(old))[50:];soft.append(late)
    a=np.concatenate(soft)
    stats[key]=dict(reset_frames=padded,detected_real_resets=hits,actual_nonreset_frames=regular,
      nonreset_frames_classified_reset=first_hits,mature_frames=mature,mature_classified_reset=active,
      mature_timing_reactivation_frames=int((abs(a)>.01).sum()),mature_timing_reactivation_max=float(np.max(abs(a))))
atomic(HERE/"joint-clock-audit.json",dict(holdout_episodes=len(held),train_median_gravity_decay_frames=float(np.median(traindelay)),
        previous_command_lag_offset=offset,previous_command_strength=strength,signed_command_min=float(low),signed_command_max=float(high),confusion=stats))
print(stats)
