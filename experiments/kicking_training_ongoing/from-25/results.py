"""Verify matched resets, count wins and losses, and preserve every completed review episode."""
from pathlib import Path
import json,gzip
from collections import Counter
from review import HASH,INCUMBENT,PANELS,counts,digest,dump

D=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text())
def rows_of(d):
    return [read(f) for f in sorted(d.glob("[0-9]*.json"))]

choice=read(D/"finalist.json")
assert digest(INCUMBENT)==HASH and digest(D/choice["checkpoint"])==choice["sha256"]
tag=choice["name"]
paired={}
for panel in ("qualify","focus","course-mix"):
    d=D/"review"/panel
    a=rows_of(d/"frozen");b=rows_of(d/tag)
    assert len(a)==len(b)==len(PANELS[panel][1])
    assert read(d/tag/"identity.json")["sha256"]==choice["sha256"]
    assert read(d/"frozen/identity.json")["sha256"]==HASH
    assert all((p["seed"],p["initial_conditions"],p["layout"])==(q["seed"],q["initial_conditions"],q["layout"]) for p,q in zip(a,b))
    assert all(x["verified_success"]==x["success"] for x in a+b)
    rows={}
    for group in ["all"]+sorted({x["initial_conditions"]["base_case"]["distance"] for x in a}):
        pairs=[(p,q) for p,q in zip(a,b) if group=="all" or p["initial_conditions"]["base_case"]["distance"]==group]
        aa,bb=zip(*pairs)
        rows[str(group)]=dict(parent=counts(aa),candidate=counts(bb),
            rescued=[p["seed"] for p,q in pairs if not p["success"] and q["success"]],
            lost=[p["seed"] for p,q in pairs if p["success"] and not q["success"]])
    if panel=="focus":
        for heading in (-60.,0.,60.):
            ab=[(x,y) for x,y in zip(a,b) if x["initial_conditions"]["base_case"]["heading_degrees"]==heading]
            aa,bb=zip(*ab)
            rows["heading-"+str(heading)]=dict(parent=counts(aa),candidate=counts(bb),
                rescued=[x["seed"] for x,y in ab if not x["success"] and y["success"]],
                lost=[x["seed"] for x,y in ab if x["success"] and not y["success"]])
    paired[panel]=rows
allpanels={d.name:{f.parent.name:read(f) for f in sorted(d.glob("*/summary.json"))} for d in sorted((D/"review").iterdir()) if d.is_dir()}
dump(D/"outcomes.json",dict(checkpoint=choice,paired=paired,central_panels=allpanels))
with gzip.open(D/"per-episode.jsonl.gz","wt",encoding="utf-8") as stream:
    for panel,candidates in allpanels.items():
        for arm in candidates:
            folder=D/"review"/panel/arm
            receipt=read(folder/"identity.json")
            rows=rows_of(folder)
            assert len(rows)==len(receipt["starts"])==candidates[arm]["n"]
            for row in rows:
                stream.write(json.dumps(dict(panel=panel,arm=arm,sha256=receipt["sha256"],episode=row),separators=(",",":"))+"\n")
for panel,r in paired.items():
    z=r["all"]
    print(panel,z["parent"]["goals"],z["candidate"]["goals"],len(z["rescued"]),len(z["lost"]),z["parent"]["falls"],z["candidate"]["falls"])
