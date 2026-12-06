"""Replay possible second-strike goals at physics frequency against the declared diagnostic."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from review import BASE,read,dump
from trace_attempts import replay
from q1_soccer.play import StudentPlayback
import torch
torch.set_num_threads(1)
report={}
for tag in ("parent","retry-linear","retry-phase-soft"):
    root=HERE/"retry-check"/tag
    if not (root/"summary.json").exists():continue
    results=[]
    player=None
    for f in sorted(root.glob("[0-9]*.json")):
        r=read(f)
        if not r["success"] or r["bouts_before_goal_line"]<2:continue
        if max(b[0]-a[0] for a,b in zip(r["bouts"],r["bouts"][1:]))<.50:continue
        if player is None:player=StudentPlayback(BASE if tag=="parent" else HERE/(tag+".pt"),reset_mode="default").player
        ic=r["initial_conditions"]
        st=dict(seed=r["seed"],case_id=r["case_id"],position_offset_xy_m=ic["position_offset_xy_m"],yaw_offset_deg=ic["yaw_offset_deg"])
        row=replay(player,r["layout"],st,dict(**r,weak_first=r["early_goalward_travel_m"]<.2))
        results.append(row)
    report[tag]=dict(verified_retry_goals=sum(bool(r["attempts"]) for r in results),weak_first_retry_goals=sum(bool(r["attempts"]) and r["weak_first"] for r in results),individual_replays=results)
dump(HERE/"strict-check.json",report);print(report)
