"""Paired full native 36 versus frozen specialist, including protected guard geometries."""
from pathlib import Path
import importlib.util,time,sys,json
import numpy as np,torch
from collect_mid import D,old,read,dump,starts
from collect_mid import M
from fit import sha
from baseline import frozen
from physical import model,BASE,run_episode,stats
from panels import Bridge
def main():
    torch.set_num_threads(1)
    pack=D/'candidate.pt';rec=read(D/'freeze.json');assert sha(pack)==rec['sha256'] and sha(D/'student_policy.py')==rec['module_sha256']
    spec=importlib.util.spec_from_file_location('verified_mid',D/'student_policy.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    cs=[frozen(),mod.load(pack)];ps=[model(BASE)[0] for _ in cs]
    for p,c in zip(ps,cs):p.policy=Bridge(c)
    out=D/'fresh';out.mkdir(exist_ok=True)
    ss=starts('mid-final');dump(out/'starts.json',ss)
    for tag in ('parent','mid'):(out/tag).mkdir(exist_ok=True)
    pairs=[]
    for layout,st in ss:
        rr=[]
        for tag,p,c in zip(('parent','mid'),ps,cs):
            f=out/tag/f"{st['seed']}.json"
            if not f.is_file():
                r=run_episode(p,c,layout,st)
                dump(f,dict(**r,chosen=c.selected_id,feedback_gain=c.gain,changed=getattr(c,'changed',False)))
            rr.append(read(f))
        a,b=rr;assert a['seed']==b['seed'] and a['initial_conditions']==b['initial_conditions']
        if not b['changed']:assert a==b
        pairs.append(rr)
    summary={}
    for name,ss in [('all',pairs),('targets',[r for r in pairs if r[0]['layout'] in (6,7,14,15)]),('08_minus',[r for r in pairs if r[0]['layout'] in (6,7)]),('15_straight',[r for r in pairs if r[0]['layout'] in (14,15)]),('guards',[r for r in pairs if r[0]['layout'] not in (6,7,14,15)])]:
        a,b=zip(*ss);delta={}
        for k,passed in [('goal',lambda r:r['verified_success']),('upright_first',lambda r:r['first_strike'] and r['upright_extra_2s'])]:
            delta[k]=dict(gained=sum(bool(passed(y)) and not passed(x) for x,y in ss),lost=sum(bool(passed(x)) and not passed(y) for x,y in ss))
        summary[name]=dict(parent=stats(a),specialist=stats(b),paired=delta,changed=sum(y['changed'] for y in b))
    dump(D/'results.json',summary);print({k:(r['parent']['goals'],r['specialist']['goals'],r['parent']['upright_first'],r['specialist']['upright_first']) for k,r in summary.items()})
if __name__=='__main__':main()
