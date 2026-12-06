"""Mix two fixed encoders on the same student history, with their identical decoder."""
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from q1_soccer.play import StudentPlayback
from evaluate_q1 import fixed_cases
from panel import D,RECOVERY,review,B,C
from sensor import features,class_features
spec=importlib.util.spec_from_file_location('recovery_review',RECOVERY/'review.py')
observed=importlib.util.module_from_spec(spec);spec.loader.exec_module(observed)

class RangeRoute(nn.Module):
    def __init__(self,base,challenger,tag):
        super().__init__()
        assert all(torch.equal(w,challenger.decoder.state_dict()[k]) for k,w in base.decoder.state_dict().items())
        self.base=base.encoder;self.challenger=challenger.encoder;self.decode=base.decoder;self.tag=tag
        with np.load(D/'fit.npz') as data:self.fit=dict(data)
        self.reset()
    def reset(self):
        self.age=0;self.best=0.;self.first=None;self.previous=None;self.records=[]
    def forward(self,obs,h):
        f=self.fit;x,n=features(h.detach().numpy());n=int(n[0]);age=x[0,5]
        live=float(np.clip(((x-f['rmean'])/f['rstd'])@f['rw']+f['rb'],.10,5.).item())
        logits=(((class_features(x)-f['cmean'])/f['cstd'])@f['cw'].T+f['cb'])[0]/f['temp']
        probs=np.exp(logits-logits.max());probs/=probs.sum()
        initial=float(probs[[1,3]].sum())
        band=0 if not n else 1 if n==1 else 2 if n<5 else 3
        sd=f['sigma'][band]
        def cdf(v):return .5*(1+math.erf((v-live)/(math.sqrt(2)*sd)))
        current=cdf(1.12)-cdf(.56)+1-cdf(2.10)
        direction=math.atan2(float(obs[0,10]),float(obs[0,9]))
        prior=.93 if direction<-.25 else .08
        credibility=(1-math.exp(-n/2.25))*math.exp(-age/.8)
        if self.tag=='range-hold':
            # Freeze a confident early range category inferred only from received observations.
            certainty=abs(2*initial-1)*credibility
            if self.age<80 and certainty>max(.28,self.best):
                self.first=initial;self.best=certainty
            target=prior*(1-credibility)+initial*credibility if self.age<80 else prior*(1-credibility)+current*credibility
            if self.first is not None:
                trust=min(1.,self.best/.66)
                target=(1-trust)*target+trust*self.first
        else:
            early=max(0.,1.-max(0.,x[0,7]-.7)/.3)
            learned=early*initial+(1-early)*current
            target=prior*(1-credibility)+learned*credibility
        weight=float(np.clip((target-.24)/.52,0.,1.))
        weight=weight*weight*(3.-2*weight)
        if self.tag=='range-hold' and self.previous is not None:
            weight=.72*self.previous+.28*weight
            if weight<.005:weight=0.
            if weight>.995:weight=1.
        self.previous=weight;self.age+=1
        if self.age<=150:
            self.records.append((weight,n,live,initial,credibility))
        encoded=h.flatten(1)
        if weight==0:z=self.base(encoded)
        elif weight==1:z=self.challenger(encoded)
        else:z=torch.lerp(self.base(encoded),self.challenger(encoded),weight)
        return self.decode(torch.cat((obs,z),1))
def evaluate(tag):
    assert tag in ['range-hold','range-window']
    od=D/'review/training'/tag;od.mkdir(exist_ok=True,parents=True)
    starts=review.starts('training');cases=fixed_cases()
    receipt=dict(tag=tag,protected=review.digest(B),challenger=review.digest(C),fit=review.digest(D/'fit.npz'),starts=starts,source=review.digest(Path(__file__)))
    if (od/'identity.json').exists():assert json.loads((od/'identity.json').read_text())==json.loads(json.dumps(receipt))
    else:review.dump(od/'identity.json',receipt)
    player=StudentPlayback(B,reset_mode='default').player
    challenger=StudentPlayback(C,reset_mode='default').player.policy.policy
    router=RangeRoute(player.policy.policy,challenger,tag).eval();player.policy=router
    rows=[]
    for layout,st in starts:
        dest=od/(str(st['seed'])+'.json')
        if not dest.exists():
            router.reset()
            out=observed.observed_episode(player,cases[layout],st)
            rec=np.asarray(router.records)
            review.dump(dest,dict(layout=layout,**out,search_weight_first_second=float(rec[:50,0].mean()),
                search_weight_second_second=float(rec[50:100,0].mean()) if len(rec)>50 else None,
                initial_confidence=router.best,first_strike_goal=bool(out['verified_success'] and not out['retry_before_crossing'])))
        rows.append(json.loads(dest.read_text()))
    summary=review.counts(rows)
    summary['first_strike_goals']=sum(r['first_strike_goal'] for r in rows)
    summary['by_distance']={str(z):review.counts([r for r in rows if r['initial_conditions']['base_case']['distance']==z]) for z in [.4,.8,1.5,3.]}
    review.dump(od/'summary.json',summary);print(tag,summary,flush=True)
