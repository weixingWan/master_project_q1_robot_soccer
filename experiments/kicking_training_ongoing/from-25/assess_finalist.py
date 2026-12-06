"""Assess one frozen finalist, conditional on its two reserved measurements."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from review import HASH,INCUMBENT,digest,dump
D=Path(__file__).resolve().parent
s=json.loads((D/"outcomes.json").read_text())
c=s["checkpoint"]
path=D/"candidate/actor.pt";source=D/c["checkpoint"]
path.parent.mkdir(exist_ok=True)
assert digest(INCUMBENT)==HASH and digest(source)==c["sha256"]
if not path.exists():shutil.copy2(source,path)
assert digest(path)==c["sha256"]
f=s["paired"]["focus"]["all"];b=s["paired"]["course-mix"]["all"]
focus=f["candidate"]["goals"]>f["parent"]["goals"]
broad=b["candidate"]["goals"]>=b["parent"]["goals"]
balance=b["candidate"]["falls"]<=b["parent"]["falls"]+2
ok=focus and broad and balance
root=D.parents[2]
record=dict(finalist=c["name"],submitted_to_official_assessment=ok,focus_gain=focus,broad_goals_retained=broad,broad_fall_guard=balance)
if ok:
    grade=root/"kicking-course-grader"
    script=D.parent/"kicking-fresh-70-training/pinned-source-2c4fe63/shared/supermimic/q1_soccer/adaptive_milestone.py"
    output=D/"official/kicking.json";output.parent.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(script),"--grader",str(grade),"--checkpoint",str(path),"--output",str(output)],check=True)
    report=json.loads(output.read_text());n=report["overall"]["successes"]
    assert report["checkpoint"]["checkpoint_sha256"]==c["sha256"] and len(report["episodes"])==40
    record["official_goals"]=n;record["official_score"]=report["task_score_out_of_15"]
    if n>25:
        record["conclusion"]=f"The finalist passed both private checks and scored {n}/40 on the instructor assessment. The previous 25-goal Actor is preserved alongside it."
    else:
        record["conclusion"]=f"The finalist passed the private checks and scored {n}/40 on the instructor assessment. The 25-goal checkpoint remains the submission choice."
else:
    record["conclusion"]="The 25-goal checkpoint remains the submission choice. The private results did not meet the conditions for another official assessment."
assert digest(INCUMBENT)==HASH
dump(D/"decision.json",record)
print(record)
