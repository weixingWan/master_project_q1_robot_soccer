"""Measure two extra seconds of balance after scoring, separate from course assessment."""
import argparse
import json
import torch
from course_evaluation.runner import _kicking_episode
from evaluate_q1 import fixed_cases
from q1_soccer.play import StudentPlayback
from evaluate import D,START,read,dump,digest,starts

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('tag',choices=['starting','challenger'])
    arg.add_argument('--part',type=int,default=0);arg.add_argument('--parts',type=int,default=1)
    arg.add_argument('--summarize',action='store_true')
    a=arg.parse_args();assert 0<=a.part<a.parts
    chosen=read(D/'candidate/selection.json')
    actor=START if a.tag=='starting' else D/'candidate/actor.pt'
    sha=digest(actor);assert sha==(chosen['parent'] if a.tag=='starting' else chosen['sha256'])
    out=D/'follow-through';cache=out/a.tag;cache.mkdir(parents=True,exist_ok=True)
    cases=[]
    for panel in ['mixed-a','mixed-b']:
        root=D/'runs'/panel/a.tag;assert (root/'summary.json').is_file()
        assert read(root/'identity.json')['sha256']==sha
        for l,st in starts(panel):
            expected=read(root/(str(st['seed'])+'.json'))
            if expected['verified_success']:cases.append((panel,l,st,expected))
    torch.set_num_threads(1);p=None
    if not a.summarize:
        for panel,l,st,expected in cases[a.part::a.parts]:
            f=cache/(str(st['seed'])+'.json')
            if f.exists():
                assert read(f)['sha256']==sha
                continue
            if p is None:p=StudentPlayback(actor,reset_mode='default').player
            r=_kicking_episode(p,fixed_cases()[l],st,duration_s=60.)
            differences=[k for k,v in json.loads(json.dumps(r)).items() if v!=expected[k]]
            assert not differences,(st['seed'],differences)
            original=p._q1_episode_end
            # Falls take precedence in the course routine. Only resume past the scored terminal.
            p._q1_episode_end=lambda:'fall' if original()=='fall' else None
            n=int(round(2./p.model.opt.timestep));k0=p.physics_steps
            try:
                while p.physics_steps-k0<n and not p.step(auto_reset=False):pass
                fell=(p.physics_steps-k0<n or p._q1_episode_end()=='fall')
            finally:p._q1_episode_end=original
            dump(f,dict(sha256=sha,seed=st['seed'],panel=panel,layout=l,first=expected['first_strike'],upright=not fell,duration_s=(p.physics_steps-k0)*p.model.opt.timestep))
    if a.summarize or a.parts==1:
        rows=[read(cache/(str(st['seed'])+'.json')) for _,_,st,_ in cases]
        assert all(x['sha256']==sha for x in rows)
        dump(out/(a.tag+'.json'),dict(sha256=sha,post_goal_s=2.,goals=len(rows),upright=sum(r['upright'] for r in rows),first_kick_goals=sum(r['first'] for r in rows),upright_first=sum(r['first'] and r['upright'] for r in rows),episodes=rows))
if __name__=='__main__':main()
