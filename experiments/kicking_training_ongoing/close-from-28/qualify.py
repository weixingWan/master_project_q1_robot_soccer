"""Validate a conditional opening; reuse proven identical inactive parent episodes on this development panel only."""
from pathlib import Path
import sys,torch
import study
from evaluate_q1 import fixed_cases,place_case
from study import D,BASE,H,read,dump,digest,starts,model,run_episode
def run(tag,ck,panel="qualify"):
    assert panel in ("qualify","confirm")
    ck=Path(ck);parent=D/'runs'/panel/'parent';out=D/'runs'/panel/tag;out.mkdir(parents=True,exist_ok=True)
    pairs=starts(panel);sha=digest(ck);s0=read(parent/'identity.json')
    assert s0['sha256']==H==digest(BASE) and s0['seeds']==[s['seed'] for _,s in pairs]
    ident=dict(sha256=sha,seeds=s0['seeds'])
    if (out/'identity.json').exists():assert read(out/'identity.json')==ident
    else:dump(out/'identity.json',ident)
    package=torch.load(ck,weights_only=True,map_location='cpu')
    if package.get('format')!='q1_close_motor_policy_v1':return study.evaluate(panel,tag,ck)
    expected=torch.load(BASE,map_location='cpu',weights_only=True)['actor']
    assert package['parent'].keys()==expected.keys() and all(torch.equal(value,expected[k]) for k,value in package['parent'].items())
    del package,expected
    p,ctrl=model(ck)
    reused=[];verified_control=False
    for l,st in pairs:
        f=out/f"{st['seed']}.json"
        place_case(p,dict(fixed_cases()[l],**st));obs=p.observation();enabled=ctrl.choose(obs)
        if not enabled:
            reused.append(st['seed'])
            cached=read(parent/f.name)
            if not verified_control:
                actual=run_episode(p,ctrl,l,st)
                import json
                assert json.loads(json.dumps(actual))==cached
                verified_control=True
            if not f.is_file():dump(f,cached)
        elif not f.is_file():dump(f,run_episode(p,ctrl,l,st))
    dump(out/'reuse.json',dict(inactive_parent_seeds=reused,one_inactive_replayed=verified_control,policy_sha256=sha))
    return study.evaluate(panel,tag,ck)
if __name__=='__main__':
    torch.set_num_threads(1)
    args=sys.argv[1:]
    panel=args.pop(0) if args and args[0] in ('confirm','qualify') else 'qualify'
    for s in args:
        tag,p=s.split('=',1);run(tag,p,panel)
