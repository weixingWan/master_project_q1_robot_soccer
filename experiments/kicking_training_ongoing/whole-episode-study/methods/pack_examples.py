"""Pack one complete corrected training trajectory for each of the 24 layouts."""
import json
import tarfile
from pathlib import Path

home=Path(__file__).resolve().parent
pool=json.loads((home/"training-goals.json").read_text())["trajectories"]
selected=[]
for layout in range(24):
    item=min((r for r in pool if r["layout"]==layout),key=lambda r:(r["actor"]=="teacher",r["steps"],r["bytes"]))
    selected.append(item)
index=home/"training-examples-index.json"
index.write_text(json.dumps(selected,indent=2)+"\n")
pack=home/"training-examples-24.tar.gz"
with tarfile.open(pack.with_suffix(".tmp"),"w:gz",compresslevel=1) as tar:
    tar.add(index,arcname=index.name)
    for r in selected:
        for key in ("trajectory","metadata"):
            tar.add(home/r[key],arcname=r[key])
pack.with_suffix(".tmp").replace(pack)
with tarfile.open(pack) as tar:
    assert len(tar.getmembers())==49
    for r in selected:
        assert tar.getmember(r["trajectory"]).size==r["bytes"]
print(pack.name,pack.stat().st_size)
