"""Test an independently qualified, already frozen runner-up on entirely new starts if needed."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import shutil
import subprocess
import sys
from pathlib import Path
from review import HASH,INCUMBENT,PANELS,counts,digest,dump,evaluate
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
first=read(D/"decision.json")
selection=read(D/"finalist.json")
if first["submitted_to_official_assessment"] or "runner_up" not in selection:sys.exit(0)
runner=selection["runner_up"]
dest=D/"followup";dest.mkdir(exist_ok=True)
source=D/runner["checkpoint"];copied=dest/"actor.pt"
assert digest(source)==runner["sha256"] and digest(INCUMBENT)==HASH
if not copied.exists():shutil.copy2(source,copied)
assert digest(copied)==runner["sha256"]
PANELS["followup-focus"]=(14620000,list(range(6,12))*4,"test")
PANELS["followup-mix"]=(14630000,[i%24 for i in range(40)],"test")
def run(job):
    panel,who=job
    return evaluate(panel,who,INCUMBENT if who=="frozen" else copied)
if __name__=="__main__":
    jobs=[(p,n) for p in ("followup-focus","followup-mix") for n in ("frozen",runner["name"])]
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context("fork")) as pool:
        rows=dict(zip(jobs,pool.map(run,jobs)))
    pair={}
    for panel,_ in jobs[::2]:
        path=D/"review"/panel
        a={r['seed']:r for f in (path/"frozen").glob('[0-9]*.json') if (r:=read(f))}
        b={r['seed']:r for f in (path/runner['name']).glob('[0-9]*.json') if (r:=read(f))}
        assert a.keys()==b.keys() and all(a[k]['initial_conditions']==b[k]['initial_conditions'] for k in a)
        pair[panel]=dict(parent=rows[panel,"frozen"],candidate=rows[panel,runner["name"]],rescued=[k for k in a if b[k]["success"] and not a[k]["success"]],lost=[k for k in a if a[k]["success"] and not b[k]["success"]])
    f=pair["followup-focus"];m=pair["followup-mix"]
    ok=f["candidate"]["goals"]>f["parent"]["goals"] and m["candidate"]["goals"]>=m["parent"]["goals"] and m["candidate"]["falls"]<=m["parent"]["falls"]+2
    record=dict(frozen=runner,paired=pair,submitted_to_official_assessment=ok)
    if ok:
        output=dest/"official/kicking.json";output.parent.mkdir(exist_ok=True)
        subprocess.run([sys.executable,str(D.parent/"kicking-fresh-70-training/pinned-source-2c4fe63/shared/supermimic/q1_soccer/adaptive_milestone.py"),
                        "--grader",str(D.parents[2]/"kicking-course-grader"),"--checkpoint",str(copied),"--output",str(output)],check=True)
        grade=read(output)
        assert grade["checkpoint"]["checkpoint_sha256"]==runner["sha256"]
        record.update(official_goals=grade["overall"]["successes"],official_score=grade["task_score_out_of_15"])
    dump(dest/"results.json",record)
    print(record)
