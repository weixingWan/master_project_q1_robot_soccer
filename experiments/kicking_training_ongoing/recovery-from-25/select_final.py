"""Freeze one independently qualified candidate and retain the original separately."""
import sys
from pathlib import Path
import json
import os
import shutil
from datetime import datetime,timezone
from review import ROOT,BASE,SHA,digest,dump,read

assert digest(BASE)==SHA
registered=read(ROOT/'qualification/finalists.json');assert 1<=len(registered)<=3
scores=[]
for tag,actor in registered.items():
    path=ROOT/actor;sha=digest(path)
    def panel(name):
        folder=ROOT/'review'/name/tag
        assert read(folder/'identity.json')['sha256']==sha
        s=read(folder/'summary.json')
        return s['all']['goals'],s['close_right']['goals'],s['all']['postcontact_falls']
    v1,v2=panel('common'),panel('confirm')
    scores.append(dict(tag=tag,actor=actor,sha256=sha,common=v1,confirm=v2,
                       rank=[v1[0]+v2[0],v1[1]+v2[1],-v1[2]-v2[2]]))
scores.sort(key=lambda s:(s['rank'],s['tag']),reverse=True);best=scores[0]
folder=ROOT/'candidate';folder.mkdir(exist_ok=True)
if (folder/'selection.json').exists():
    prior=read(folder/'selection.json')
    assert prior['scores']==scores and digest(folder/'actor.pt')==best['sha256']
else:
    assert all(not list((ROOT/'review'/p).glob('challenger/[0-9]*.json')) for p in ('mixed','close'))
    with (ROOT/best['actor']).open('rb') as src,(folder/'actor.pt').open('xb') as out:shutil.copyfileobj(src,out)
    (folder/'actor.pt').chmod(0o444);assert digest(folder/'actor.pt')==best['sha256']
    dump(folder/'selection.json',dict(utc=datetime.now(timezone.utc).isoformat(),parent=SHA,
                                       winner=best['tag'],winner_sha256=best['sha256'],scores=scores))
print(best)
