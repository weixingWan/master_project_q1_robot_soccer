"""Choose one fixed standard checkpoint on private data, then run the reporting-only 40."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
PRIVATE=HERE/"exact-native/9333600-24"
NAMES=("native_rl-routed","steering-affine","steering-forward","steering-visibility",
       "steering-routed-affine","steering-routed-memory","steering-routed-mixed")
OUT=HERE/"course-submission"
OUT.mkdir(exist_ok=True)
p=argparse.ArgumentParser()
p.add_argument("--assess",action="store_true")
args=p.parse_args()

def read(path):
    return json.loads(path.read_text())

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def write_once(path,content):
    if path.exists():
        assert read(path)==content, path
        return
    tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(content,indent=2)+"\n")
    tmp.replace(path)

write_once(OUT/"selection-rule.json",dict(candidates=list(NAMES),cohort="independent exact episode, 9333600 to 9333623",
            rank=["verified goals","fewer falls","more effective kicks","more foot contacts","lexicographic name"],
            eligible="strictly more verified goals than the teacher on matching starts",course="one frozen finalist, reporting only"))
if not args.assess:
    raise SystemExit
teacher=read(PRIVATE/"teacher/summary.json")
results={name:read(PRIVATE/name/"summary.json") for name in NAMES}
assert teacher["n"]==24 and all(r["n"]==24 for r in results.values())
eligible=[n for n,r in results.items() if r["goals"]>teacher["goals"]]
if not eligible:
    raise ValueError("No improvement over the instructor on the independent panel.")
name=sorted(eligible,key=lambda n:(-results[n]["goals"],results[n]["falls"],-results[n]["effective"],-results[n]["contacts"],n))[0]
identity=read(PRIVATE/name/"identity.json")
src=Path(identity["checkpoint"])
assert digest(src)==identity["sha256"]
snap=OUT/"actor.pt"
if not snap.exists():
    shutil.copyfile(src,OUT/"actor.partial")
    (OUT/"actor.partial").replace(snap)
assert digest(snap)==identity["sha256"]
write_once(OUT/"selection.json",dict(winner=name,sha256=identity["sha256"],teacher=teacher,candidates=results))
from q1_soccer.adaptive_milestone import evaluate_milestone
res=evaluate_milestone(HERE.parents[2]/"kicking-course-grader",snap,OUT/"kicking.json")
print(name,res["overall"]["successes"],res["task_score_out_of_15"],res["overall"]["event_counts"],flush=True)
