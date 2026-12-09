"""Compare paired held-out starts and emit the frozen evaluation decision."""
import json
from collections import defaultdict
from pathlib import Path

def compare(path):
    paired = defaultdict(dict)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        paired[row["case"], row["seed"]][row["mode"]] = row
    for trials in paired.values():
        assert trials["fitted"]["obs"] == trials["trained"]["obs"]
    result = {}
    for mode in ("fitted","trained"):
        rows = [trials[mode] for trials in paired.values()]
        result[mode] = dict(
            episodes=len(rows),
            goals=sum(r["goal"] for r in rows),
            touches=sum(r["touch"] is not None for r in rows),
            before_touch_falls=sum(r["fall"] and r["touch"] is None for r in rows),
            falls=sum(r["fall"] for r in rows),
            score=sum(10*r["goal"]+5*r["progress"] for r in rows)/len(rows))
    return result

if __name__ == "__main__":
    print(json.dumps(compare("independent.jsonl"),indent=2))
