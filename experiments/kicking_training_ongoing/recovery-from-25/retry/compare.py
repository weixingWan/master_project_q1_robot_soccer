from concurrent.futures import ProcessPoolExecutor
import json
from panel import HERE, INCUMBENT, run, dump
from pathlib import Path
names=["retry-linear-soft","retry-linear","retry-phase-soft","retry-phase"]
def one(task):
    panel,n=task
    run(panel,n,INCUMBENT if n=="parent" else HERE/(n+".pt"))
    return json.loads((HERE/panel/n/"summary.json").read_text())
def rank(s):
    return (s['weak_first_repeat_goals'],s['goals'],-s['falls'])
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        base=json.loads((HERE/"retry-fit/parent/summary.json").read_text())
        rs=list(pool.map(one,[("retry-fit",n) for n in names]))
        eligible=[(s,n) for s,n in zip(rs,names) if s["goals"]>=base["goals"] and s["repeat_verified_goals"]>=base["repeat_verified_goals"] and s["falls"]<=base["falls"]+2]
        if not eligible:eligible=list(zip(rs,names))
        winner=max(eligible,key=lambda q:rank(q[0]))[1]
        dump(HERE/"training-selection.json",dict(fit=dict(zip(names,rs)),base=base,winner=winner))
        print("checking",winner,flush=True)
        a,b=pool.map(one,[("retry-check","parent"),("retry-check",winner)])
        dump(HERE/"paired-dev.json",dict(winner=winner,parent=a,candidate=b))
