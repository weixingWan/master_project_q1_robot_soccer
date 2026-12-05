"""Save per-episode evidence with cohort and controller identities for the report."""
import gzip
import json
from pathlib import Path

root=Path(__file__).resolve().parent
folders=["native","native_rl/screen","native_rl/confirm","approach/screen","approach/transfer",
         "approach/source-replay-check","portable/native","exact-native","native_rl/strike-focus","shot-search"]
out=root/"per-episode-results.jsonl.gz"
count=0
with gzip.open(out,"wt",encoding="utf-8") as f:
    for group in folders:
        for p in sorted((root/group).rglob("*.json")):
            r=json.loads(p.read_text())
            if not isinstance(r,dict) or "seed" not in r or not ("termination" in r or "terminal_cause" in r):continue
            f.write(json.dumps({"source":str(p.relative_to(root)),**r},separators=(",",":"))+"\n")
            count+=1
print(count,out.stat().st_size)
