"""Freeze the qualifier, run its two private checks, then apply the predeclared assessment decision."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
D=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
def invoke(script,*args):
    subprocess.run([sys.executable,str(D/script),*map(str,args)],cwd=D,check=True)
if __name__=="__main__":
    for tag in ("clock-only-strong","joint-clock"):
        while not (D/"review/qualify"/tag/"summary.json").exists():time.sleep(3)
    files=sorted((D/"review/qualify").glob("*/summary.json"))
    rows={f.parent.name:read(f) for f in files}
    b=rows["frozen"]
    fg=lambda r:r["by_distance"]["0.8"]["goals"]
    eligible=[name for name,r in rows.items() if fg(r)>fg(b) and r["goals"]>=b["goals"] and r["falls"]<=b["falls"]+2]
    assert eligible
    name=min(eligible,key=lambda n:(-rows[n]["goals"],rows[n]["falls"],-fg(rows[n]),n))
    markers={"clock-only-strong":"clock-only/strong.pt","joint-clock":"skill/joint-clock.pt","goal-projected":"skill/goal-projected.pt","adaptive-release":"skill/adaptive-release.pt","foot-learned-1":"placement/foot-learned-1.pt"}
    source=D/markers[name]
    invoke("freeze_finalist.py",name,source)
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(invoke,"review.py","course-mix",name,source);b=pool.submit(invoke,"review.py","focus",name,source)
        a.result();b.result()
    invoke("results.py")
    invoke("assess_finalist.py")
    invoke("followup.py")
    if (D/"followup/results.json").exists():invoke("results.py")
    if not (D/"followup/results.json").exists():invoke("report_course.py")
    invoke("export_related.py");invoke("make_report.py")
