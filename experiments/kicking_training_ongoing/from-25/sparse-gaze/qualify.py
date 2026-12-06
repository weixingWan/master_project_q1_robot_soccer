"""Select one amplitude on private training starts; qualify once on paired validation starts."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from review import counts, dump, evaluate

def rows(panel, tag):
    folder = HERE.parent / "review" / panel / tag
    items = [json.loads(p.read_text()) for p in sorted(folder.glob("[0-9]*.json"))]
    assert len(items) == json.loads((folder / "summary.json").read_text())["n"]
    return items

def paired(panel, tag):
    orig, trials = rows(panel, "frozen"), rows(panel, tag)
    assert [r["initial_conditions"] for r in orig] == [r["initial_conditions"] for r in trials]
    def paired_counts(pairs):
        return dict(incumbent=counts([a for a, _ in pairs]), candidate=counts([b for _, b in pairs]),
                    gained=[a["seed"] for a, b in pairs if not a["success"] and b["success"]],
                    lost=[a["seed"] for a, b in pairs if a["success"] and not b["success"]])
    pairs = list(zip(orig, trials))
    return dict(all=paired_counts(pairs),
                near=paired_counts([(a, b) for a, b in pairs if a["layout"] in range(6, 12)]),
                near_right=paired_counts([(a, b) for a, b in pairs if a["layout"] in (10, 11)]))

screen = {m: paired("aim-train", "sparse-gaze-" + m) for m in ("soft", "full")}
candidates = {m: trial["all"]["candidate"] for m, trial in screen.items()}
baseline = screen["full"]["all"]["incumbent"]
eligible = [m for m, c in candidates.items() if c["goals"] > baseline["goals"] and c["score"] > baseline["score"]]
best = max(eligible, key=lambda m: (candidates[m]["goals"], candidates[m]["score"])) if eligible else None
report = dict(training=screen, selected=best, qualification=None)
dump(HERE / "results.json", report)
print("Finalist", best, flush=True)
if best is not None:
    evaluate("qualify", "sparse-gaze-" + best, HERE / (best + ".pt"))
    report["qualification"] = paired("qualify", "sparse-gaze-" + best)
    dump(HERE / "results.json", report)
