"""Report the instructor score of a frozen private goal improver even when its fall count regresses."""
import json
from pathlib import Path
import subprocess
import sys
from review import INCUMBENT,HASH,digest,dump
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
state=read(D/"decision.json");sel=read(D/"finalist.json");a=D/"candidate/actor.pt"
assert digest(a)==sel["sha256"] and digest(INCUMBENT)==HASH
if state["submitted_to_official_assessment"] or not(state["focus_gain"] and state["broad_goals_retained"]):sys.exit(0)
out=D/"official/kicking.json";out.parent.mkdir(exist_ok=True)
script=D.parent/"kicking-fresh-70-training/pinned-source-2c4fe63/shared/supermimic/q1_soccer/adaptive_milestone.py"
subprocess.run([sys.executable,str(script),"--grader",str(D.parents[2]/"kicking-course-grader"),"--checkpoint",str(a),"--output",str(out)],check=True)
r=read(out)
assert r["checkpoint"]["checkpoint_sha256"]==sel["sha256"] and len(r["episodes"])==40
n=r["overall"]["successes"];score=r["task_score_out_of_15"]
state.update(submitted_to_official_assessment=True,predeclared_promotion_guard_passed=False,purpose="One supplementary reporting-only instructor assessment after the frozen finalist improved goals on both private panels but exceeded the fall limit.",official_goals=n,official_score=score)
if n>25: state["conclusion"]=f"The finalist scored {n}/40 and {score:.5f}/15 on the instructor assessment. It leads on official goals and exceeded the private fall limit. Both Actors are preserved."
else: state["conclusion"]=f"The finalist scored {n}/40 and {score:.5f}/15 in the instructor assessment. It improved both private goal counts and exceeded the mixed-distance fall limit. The protected 25/40 checkpoint remains available."
dump(D/"decision.json",state)
