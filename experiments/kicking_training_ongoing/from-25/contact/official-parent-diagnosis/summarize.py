"""Readable breakdown of the already verified protected-checkpoint official diagnosis."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

D=Path(__file__).resolve().parent
path=D/"summary.json"
data=json.loads(path.read_text())
rows=data["episodes"]
misses=[r for r in rows if not r["goal"]]
def groups(rows):
    return {"n":len(rows),"goals":sum(r["goal"] for r in rows),"contacts":sum(r["foot"] for r in rows),
        "terminal_causes":dict(Counter(r["terminal"] for r in rows)),"missing_contact":sum(not r["foot"] for r in rows),
        "no_contact_and_never_physically_in_view":sum(not r["foot"] and r["camera"]["in_cone_frames"]==0 for r in rows),
        "all_initial_release_classes":dict(Counter(r["first_release_class"] for r in rows)),
        "weak_including_weak_and_wide":sum(r["weak"] for r in rows),"wide_including_weak_and_wide":sum(r["wide"] for r in rows),
        "weak_and_wide":sum(r["weak"] and r["wide"] for r in rows),
        "first_release_speeds_m_s":[round(r["first_release"]["speed_m_s"],4) for r in rows if r["foot"]]}
data["all"]=groups(rows);data["misses"]=groups(misses)
data["heading"]={str(int(h)):{"all":groups([r for r in rows if r["heading"]==h]),
                              "misses":groups([r for r in misses if r["heading"]==h])} for h in (-60,0,60)}
path.write_text(json.dumps(data,indent=2)+"\n")
def count(v):
    return ", ".join(f"{n} {k.replace('evaluation_horizon','time limit')}" for k,n in v.items())
def num(x, precision=2):return "—" if x is None else f"{x:.{precision}f}"
field_counts={r["n_grader_fields"] for r in rows}
assert len(field_counts)==1
out=["# Why the protected Actor scored 3/12 at 0.8 m","",
f"All 12 replays matched every one of the {field_counts.pop()} archived episode fields. This includes each recorded perturbation, first contact, completion time, progress, and terminal state. The confirmed episode score was three goals. These reporting-only traces use the original 25/40 checkpoint and were excluded from all training and candidate selection.","",
"| Initial heading | Goals | Foot contacts | Miss outcomes | First release on the misses |","|---|---:|---:|---|---|"]
for h in (-60,0,60):
    a=data["heading"][str(h)]["all"];m=data["heading"][str(h)]["misses"]
    out.append(f"| {h:+d}° | {a['goals']}/{a['n']} | {a['contacts']}/{a['n']} | {count(m['terminal_causes']) or '—'} | {count(m['all_initial_release_classes']) or '—'} |")
nofoot=[r for r in misses if not r["foot"]]; weak=[r for r in misses if r["weak"]]
wide=[r for r in misses if r["wide"] and not r["weak"]]
blind=[r for r in nofoot if r["camera"]["in_cone_frames"]==0]
inside=[r for r in misses if r["first_release_class"]=="inside"]
out+=["","Across the nine misses, "+str(len(nofoot))+" episodes had no foot contact. "+
    f"In {len(blind)} of these the physical camera never contained the ball. "+
    ("The delivered sensor reported it in "+", ".join(f"{100*r['vision_fraction']:.1f}%" for r in nofoot)+" of frames, respectively." if nofoot else ""),
    "",f"Of the misses with a foot contact, {len(weak)} had a first horizontal release below 1 m/s"+
    (" ("+", ".join(f"{r['first_release']['speed_m_s']:.2f}" for r in weak)+" m/s)" if weak else "")+
    f". Another {len(wide)} released at or above 1 m/s on a line outside the posts"+
    (" ("+", ".join(f"{r['first_release']['speed_m_s']:.2f}" for r in wide)+" m/s)" if wide else "")+
    f". {len(inside)} initially released at or above 1 m/s inside the posts and subsequently missed. The episode table includes speed and direction separately.","",
    "| Official episode | Heading | Final outcome | First touch (s) | First release (m/s) | Projected goal-line y (m) | Ball physically in view until touch/end |","|---:|---:|---|---:|---:|---:|---:|"]
for r in rows:
    shot=r["first_release"] or {}
    out.append(f"| {r['episode']} | {int(r['heading']):+d}° | {r['terminal'].replace('evaluation_horizon','time limit')} | {num(r['first_touch_s'],3)} | {num(shot.get('speed_m_s'))} | {num(shot.get('projected_goal_y_m'))} | {100*r['camera']['precontact_cone_fraction']:.1f}% |")
out+=["","Episode 6 initially projected 1.27 m from center and crossed at +1.77 m, outside the 1.30 m post. Episode 30 crossed at −0.13 m, then the robot fell about 0.20 s later. The course requires 50 consecutive control checks in the goal, about one second. Episode 9 scored on its second contact bout after a weak first release. Episode 34 made a scoring contact despite zero physical in-cone frames before touching the ball.","","The first release uses horizontal velocity sampled about 40 ms after the initial foot-contact bout. An initial straight-line projection counts as wide when it crosses beyond ±1.30 m at the goal. Weak denotes less than 1 m/s solely for this analysis. Ground friction, spin, later robot contact and falls can change the final result.",
      "","[Machine-readable measurements and frame definitions](summary.json) · [Original grading report](../../../kicking-full-goal-20261206/course-submission/kicking.json)"]
(D/"brief.md").write_text("\n".join(out)+"\n")
