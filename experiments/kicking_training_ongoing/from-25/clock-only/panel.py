"""Train or qualify launch timing with the unmodified course playback and score."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import review

TAGS = ("weak", "strong", "stretch-weak", "stretch-strong")
if __name__ == "__main__":
    if sys.argv[1] == "train":
        review.ROOT = HERE
        review.PANELS["train"] = (13_330_000, list(range(24)), "train")
        for tag in sys.argv[2:]:
            assert tag == "frozen" or tag in TAGS
            checkpoint = review.INCUMBENT if tag == "frozen" else HERE / (tag + ".pt")
            review.evaluate("train", tag, checkpoint)
    else:
        assert sys.argv[1:] == ["select"]
        summaries = {tag: json.loads((HERE / "review/train" / tag / "summary.json").read_text())
                     for tag in ("frozen", *TAGS)}
        base = summaries["frozen"]
        eligible = [tag for tag in TAGS if summaries[tag]["goals"] >= base["goals"]
                    and summaries[tag]["falls"] <= base["falls"] + 2
                    and summaries[tag]["by_distance"]["0.8"]["goals"] > base["by_distance"]["0.8"]["goals"]]
        rank = lambda t: (summaries[t]["goals"], -summaries[t]["falls"], summaries[t]["by_distance"]["0.8"]["goals"],
                          summaries[t]["score"])
        best = max(eligible, key=rank) if eligible else None
        result = dict(training=summaries, eligible=eligible, selected=best)
        review.dump(HERE / "decision.json", result)
        print("Selected", best, flush=True)
        if best:
            result["qualification"] = review.evaluate("qualify", "clock-only-" + best, HERE / (best + ".pt"))
            result["qualification_baseline"] = json.loads((HERE.parent / "review/qualify/frozen/summary.json").read_text())
            review.dump(HERE / "decision.json", result)
