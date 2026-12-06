"""Check the conservatively distilled online correction against the parent on unused starts."""
import json
from panel import HERE,INCUMBENT,run
from pathlib import Path
def check():
    info=json.loads((HERE/'online-fit.json').read_text())
    if not info.get('models'):return
    # With few independently rescued starts, limit correction size before seeing this draw.
    n="retry-matched-soft" if info["unique_rescued_starts"]<5 else "retry-matched"
    run("retry-more",n,HERE/(n+".pt"))
    run("retry-more","parent",INCUMBENT)
if __name__=="__main__":check()
