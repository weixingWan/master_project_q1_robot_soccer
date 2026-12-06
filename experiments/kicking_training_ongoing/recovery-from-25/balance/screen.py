"""Hash-train episode controls for the balance proposals."""
import argparse
import sys
import time
from pathlib import Path
if __name__ == "__main__" and "guarded" in sys.argv:
    previous = Path(__file__).resolve().parent / "review/screen/tilt-anticipate-small"
    while previous.exists() and not (previous/"summary.json").exists():
        time.sleep(2)

from collections import Counter
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

HERE=Path(__file__).resolve().parent
ORIG=HERE.parents[1]/"kicking-from25"
sys.path.insert(0,str(ORIG))
import review
review.ROOT=HERE
review.PANELS={
    "screen":(16_000_000,list(range(6,12))+[1,3,4,12,14,16,18,20,23,7,8,11],"train"),
    "balanced":(16_010_000,list(range(24)),"train"),
    "stepcheck":(16_020_000,list(range(24)),"train")
}
def evaluate(job):
    tag,panel=job
    path=HERE/(tag+".pt") if tag!="frozen" else review.INCUMBENT
    return review.evaluate(panel,tag,path)
if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("panel",choices=review.PANELS)
    args.add_argument("tags",nargs="+")
    ns=args.parse_args()
    if len(ns.tags)==1:
        evaluate((ns.tags[0],ns.panel))
    else:
        with ProcessPoolExecutor(2,mp_context=get_context("fork")) as pool:
            list(pool.map(evaluate,[(n,ns.panel) for n in ns.tags]))
