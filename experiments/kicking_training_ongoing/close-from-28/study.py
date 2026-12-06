"""Paired physical episodes under the teacher's rules, plus first-bout and extra balance checks."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import torch
from q1_soccer.play import StudentPlayback
D=Path(__file__).resolve().parent
FIRST=D.parent/'kicking-first-strike-from25'
if not FIRST.exists():FIRST=D.parent/'first-strike-from-25'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
prev=module('previous_strike_review',FIRST/'evaluate.py')
read,dump,digest=prev.read,prev.dump,prev.digest
H='81ea414008e075fc1f38de693defa4a3b351a7ff21e39bfae313288bc77d6c4f'
BASE=D/'protected/actor.pt'
ORIGINAL=FIRST/'protected/original-actor.pt'
COURSE=[i%24 for i in range(40)]
prev.prior.PANELS.update({
 'train-shots':(22_010_000,[4,5]*8+[0,1,2,3,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23],'train'),
 'qualify':(22_300_000,list(range(24))+[4,5]*5+[10,11,0,6,17,23],'validation'),
 'confirm':(22_330_000,COURSE+[4,5]*4,'validation'),
 'mixed-a':(22_410_000,COURSE,'test'),'mixed-b':(22_450_000,COURSE,'test'),
 'near-test':(22_490_000,[4,5]*10+[10,11]*4,'test'),
})
starts=prev.starts
def model(ck):
    package=torch.load(ck,map_location='cpu',weights_only=True)
    if package.get('format')=='q1_close_motor_policy_v1':
        import student_policy
        p=StudentPlayback(BASE,reset_mode='default').player
        controller=student_policy.load(ck,'cpu')
        class Native(torch.nn.Module):
            def forward(self,obs,h):
                y=controller.action(obs[0],h[0])
                return y.unsqueeze(0)
        p.policy=Native()
        return p,controller
    return StudentPlayback(ck,reset_mode='default').player,None
def follow(p):
    normal=p._q1_episode_end;n=int(round(2/p.model.opt.timestep));k=p.physics_steps
    p._q1_episode_end=lambda:'fall' if normal()=='fall' else None
    try:
        while p.physics_steps-k<n and not p.step(auto_reset=False):pass
        return bool(p.physics_steps-k==n and p._q1_episode_end()!='fall')
    finally:p._q1_episode_end=normal
def run_episode(player,ctrl,layout,st,extra=None):
    if ctrl is not None:ctrl.reset(st['seed'])
    r=prev.episode(player,layout,st,extra_control=extra)
    r['upright_extra_2s']=follow(player) if r['verified_success'] else None
    return r
def stats(rows):
    s=prev.counts(rows)
    s['upright_goals']=sum(x['upright_extra_2s'] is True for x in rows)
    s['upright_first']=sum(x['first_strike'] and x['upright_extra_2s'] is True for x in rows)
    return s
def evaluate(panel,name,ck):
    ck=Path(ck).resolve();sha=digest(ck);assert digest(BASE)==H
    if panel in ['mixed-a','mixed-b','near-test'] and name!='parent':
        assert read(D/'candidate/selection.json')['sha256']==sha
    root=D/'runs'/panel/name;root.mkdir(exist_ok=True,parents=True)
    ss=starts(panel);ident=dict(sha256=sha,seeds=[st['seed'] for _,st in ss])
    if (root/'identity.json').exists():assert read(root/'identity.json')==ident
    else:dump(root/'identity.json',ident)
    p=c=None;rows=[]
    for l,st in ss:
        f=root/f"{st['seed']}.json"
        if not f.exists():
            if p is None:p,c=model(ck)
            dump(f,run_episode(p,c,l,st))
        rows.append(read(f))
    groups={k:stats(z) for k,cond in [('all',lambda r:True),('target',lambda r:r['layout'] in (4,5)),('other',lambda r:r['layout'] not in (4,5)),('next',lambda r:r['layout'] in (10,11))] if (z:=[r for r in rows if cond(r)])}
    dump(root/'summary.json',groups);print(panel,name,groups['all']['goals'],groups['all']['upright_first'],groups['target']['upright_first'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('panel');ap.add_argument('tag');ap.add_argument('actor',type=Path);args=ap.parse_args()
    torch.set_num_threads(1);evaluate(args.panel,args.tag,args.actor)
