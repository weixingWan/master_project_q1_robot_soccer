"""Write a results note from fully verified paired episodes."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
def read(path):return json.loads((D/path).read_text())
d=read("outcomes.json")
c=d["checkpoint"];tag=c["name"];p=d["paired"]
old_report=json.loads((D.parent/"kicking-full-goal-20261206/course-submission/kicking.json").read_text())
assert old_report["overall"]["successes"]==25 and old_report["checkpoint"]["checkpoint_sha256"]==c["parent_sha256"]
mix=p["course-mix"]["all"];focused=p["focus"]["all"]
tables=[]
for panel,label in [("qualify","Qualification across all distances"),("focus","Reserved 0.8 m"),("course-mix","Reserved course mix")]:
    v=p[panel]["all"];a=v["parent"];b=v["candidate"]
    tables.append(f'| {label} | {a["goals"]}/{a["n"]} | {b["goals"]}/{b["n"]} | {len(v["rescued"])} / {len(v["lost"])} | {a["falls"]} / {b["falls"]} | {a["score"]:.4f} / {b["score"]:.4f} |')
dec=read("decision.json")
if (D/"followup/results.json").exists():
    alt=read("followup/results.json")
    if alt.get("official_goals",0)>25:
        dec["conclusion"]=f'The separately frozen runner-up, {alt["frozen"]["name"]}, subsequently scored {alt["official_goals"]}/40 on the instructor assessment.'
out=[f"""# Kicking from the 25-goal checkpoint

The protected student previously scored **25/40 goals and 10.40625/15** on the instructor assessment, including **3/12 at 0.8 m**. Its SHA-256 is `{c["parent_sha256"]}`. The finalist for this study was `{tag}` (`{c["sha256"]}`). {dec["conclusion"]}

## Matched private checks

| Starts | Protected Actor | Finalist | Previously missed goals recovered / previous goals lost | Falls, protected / finalist | Score out of 15, protected / finalist |
|---|---:|---:|---:|---:|---:|
""".rstrip(),*tables,"""
Every pair had identical actual reset positions, yaw perturbation and sensor seed. All 64 reserved starts used new test seeds. The 40-start course mix repeats the instructor's layout order and applies up to 5 cm positional and 5° yaw perturbation. Student playback, robot dynamics, 60-second horizon and goal verification came from the instructor's `q1-course-evaluation-v3` runner. The protected Actor's private score may differ from its official 25/40 because the perturbations differ. The paired outcomes record every seed gained and lost. [Outcomes](outcomes.json) · [Per-episode records](per-episode.jsonl.gz)

### Reserved 40 by distance

| Initial distance | Protected goals | Finalist goals | Protected falls | Finalist falls |
|---|---:|---:|---:|---:|"""]
for group,v in p["course-mix"].items():
    if group=="all":continue
    a,b=v["parent"],v["candidate"]
    out.append(f'| {group} m | {a["goals"]}/{a["n"]} | {b["goals"]}/{b["n"]} | {a["falls"]} | {b["falls"]} |')
near=p["focus"]
def comparison(key):
    v=near[key];return f'{v["parent"]["goals"]}/{v["parent"]["n"]} to {v["candidate"]["goals"]}/{v["candidate"]["n"]}'
out+=["",f'On the 24 dedicated 0.8 m starts, scores went from {comparison("heading--60.0")} at −60°, {comparison("heading-0.0")} straight ahead, and {comparison("heading-60.0")} at +60°. The range estimate helped most when the camera reliably saw the ball.']
out+=["""
## What caused the 0.8 m misses

Each heading accounted for one goal and three misses in the original instructor 3/12. At +60°, all three misses timed out without foot contact while the ball stayed outside the camera's physical cone. Starting straight, the three misses released the ball at only 0.19, 0.51 and 0.08 m/s on their first strikes. The straight-ahead goal also started weakly, so follow-through mattered. At −60°, one miss shot wide, another initially aimed just inside the post and crossed outside at +1.77 m. The third actually crossed between the posts at −0.13 m, but the robot fell about 0.20 seconds later, before the instructor's one-second goal confirmation. All 23 graded fields matched the original report on all 12 replays. [Original-seed diagnosis](contact/official-parent-diagnosis/brief.md)

On 36 new, balanced 0.8 m starts, the protected Actor made 27 foot contacts and 26 effective kicks. Only one scored. Nine misses never made foot contact, 15 went out after a touch, six timed out after contact and five ended in a fall after contact. Only four first releases projected through the posts.

- **−60°**. All 12 starts made contact. The median first release was fast at 4.92 m/s and pointed 23.7° to one side of the goal. At one ball site a knee hit the ball before the foot on five of six starts.
- **0°**. All 12 made contact and none scored. At one ball site the median release was only 0.16 m/s despite the robot seeing the ball on 78% of control frames.
- **+60°**. Only three of 12 reached the ball. In all four detailed optical replays the ball stayed below the camera's vertical field until contact or termination.

In a paired physical check, moving the robot from 0.8 to 1.5 m with the same 12 perturbations increased goals from 1 to 7 with ten foot contacts at both distances. Median first touch moved from 1.905 to 3.045 s, and median absolute release-angle error dropped from 14.2° to 7.3°. This identifies the combined effect of starting distance and run-up. The measured sight and impact changes help explain how it happened. [First-strike figure](contact/first-strikes.png) · [Physics traces](contact/report.md) · [Optical replay](contact/camera-audit.json)

## Training evidence

- A launch controller trained on paired episode outcomes adjusted the time the robot gave itself to settle using the sensed direction to goal. It scored 9/18 on independent 0.8 m starts versus 3/18 for the protected Actor with 14 contacts each. The finalist in that comparison fell once versus three times. A separate 24-layout check favored the protected Actor, 15/24 to 11/24. In three traced recoveries the kicking foot stayed the same and its first strike sent the ball much closer to the center of goal. [Timing fits and traces](skill/training-recovered-flights.json)
- A physical waist-steering reference corrected the close-range camera blind spot. On ten matched +60° starts it raised ball contact from 1/10 to 10/10 and scored 7/10 versus 0/10. On a separate balanced panel it scored 15/24 versus 12/24. Those figures used a research controller. Student checkpoints fitted to imitate its actions were assessed separately through standard playback. [Reference and deployment results](contact/report.md)
- Training also searched visible-ball aim points, calibrated launch strength, fitted camera corrections and tested foot placement, foot-face yaw and short action corrections around first contact. On 30 difficult training starts a simulator search converted eight previously missed shots into verified goals. Imitating these eight corrections alone scored at most 1/12 in a separate training screen. Changing impact actions generally improved contact counts more readily than goals. [Motor experiments](native-optimization/summary.json) · [Corrected action fit](counterfactual/fit-30/fit.json)
- Eight full corrective trajectories from five distinct recovered training starts were preserved, including actions, observations and physics traces. These are separate from the eight counterfactual rescues above. [Trajectory manifest](skill/recovered-training/manifest.json)

A second launch controller estimated how far ahead the ball lay by projecting delayed ball sightings along the sensed direction to goal. It scored 8/18 versus 4/18 at 0.8 m on a new set of starts and 16/30 versus 13/30 on the common mixed qualification panel, with one versus three falls. It changed the existing launch timing only when several sightings supported the range estimate. [Training fit](skill/goal-projected-fit.json) · [Independent 0.8 m check](skill/projection-screen.json)

The common 30-start qualification panel contained 12 starts at 0.8 m and 18 at other distances. A single standard student checkpoint was frozen by hash before opening the two reserved candidate panels. Model selection used verified goals, whole-panel goal count and falls. [Selection rule](selection-protocol.md) · [Frozen finalist](finalist.json)
"""]
out+=["## Replaying the checks","","Use the instructor Linux environment and its football-kicking import paths at course revision `a16664cc2ff785dac42943b9ce3b55958f51cd3d`. The scripts use the standard MuJoCo CPU playback. The published copy stores the selected network at `candidate/actor.pt`. Its weight tensors load strictly into the instructor student network. From this study folder, run","","```bash","python review.py focus independent-replay candidate/actor.pt","python review.py course-mix independent-replay candidate/actor.pt","```","","[Additional per-episode training and diagnosis records](related-episodes.jsonl.gz) are also available. The enclosed archives contain the actual goal demonstrations and the failed attempts used for the contact-correction fit. The files in each archive use the same directory names as the fitting scripts. The methods reference the previous study as `../kicking-full-goal-20261206` under the Linux training logs. [Full corrective trajectories](archives/verified-timing-trajectories.tar.gz) · [Waist-steering demonstrations](archives/camera-steering-training.tar.gz) · [Contact-correction training](archives/contact-correction-training.tar.gz)"]
diagnosis=D/"contact/official-parent-diagnosis"
if diagnosis.exists():
    for name in ("README.md","report.md","brief.md"):
        if (diagnosis/name).is_file():
            out.append(f"The original 0.8 m course episodes were also replayed for diagnosis using the protected checkpoint. [Original-seed replay](contact/official-parent-diagnosis/{name})")
            break
if dec.get("purpose"):
    out.append("The mixed-distance fall count exceeded the predeclared limit. Because verified goal counts improved on both private panels, the frozen Actor also received a supplementary instructor assessment for reporting. Its weights stayed fixed.")
if (D/"official/kicking.json").exists():
    o=read("official/kicking.json")
    aa=old_report["episodes"];bb=o["episodes"]
    assert all((a["seed"],a["initial_conditions"])==(b["seed"],b["initial_conditions"]) for a,b in zip(aa,bb))
    out.append("")
    out.append("### Instructor assessment by starting distance")
    out.extend(["","| Distance | Protected goals | Finalist goals | Protected falls | Finalist falls |","|---|---:|---:|---:|---:|"])
    for dist in (.4,.8,1.5,3.):
        pairs=[(a,b) for a,b in zip(aa,bb) if a["initial_conditions"]["base_case"]["distance"]==dist]
        out.append(f'| {dist:g} m | {sum(a["success"] for a,b in pairs)}/{len(pairs)} | {sum(b["success"] for a,b in pairs)}/{len(pairs)} | {sum(a["fall"] for a,b in pairs)} | {sum(b["fall"] for a,b in pairs)} |')
    out.append("")
    out.append(f'The frozen finalist also ran the original instructor assessment, scoring **{o["overall"]["successes"]}/40 and {o["task_score_out_of_15"]:.5f}/15**. [Official JSON](official/kicking.json) · [Official CSV](official/kicking.csv)')
if (D/"followup/results.json").exists():
    alt=read("followup/results.json");bf=alt["paired"]["followup-focus"];bm=alt["paired"]["followup-mix"]
    out+=["## Separate runner-up check",f'The independently qualified runner-up, `{alt["frozen"]["name"]}`, was frozen at the same time as the first finalist. On new 0.8 m starts it scored {bf["candidate"]["goals"]}/24 versus {bf["parent"]["goals"]}/24. Across new mixed starts it scored {bm["candidate"]["goals"]}/40 versus {bm["parent"]["goals"]}/40, with {bm["candidate"]["falls"]} versus {bm["parent"]["falls"]} falls. [Runner-up results](followup/results.json)']
    if "official_goals" in alt:
        out.append(f'Its official result was {alt["official_goals"]}/40 and {alt["official_score"]:.5f}/15. [Instructor JSON](followup/official/kicking.json) · [Instructor CSV](followup/official/kicking.csv)')
(D/"README.md").write_text("\n".join(out)+"\n")
