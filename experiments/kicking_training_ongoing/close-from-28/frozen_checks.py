"""Replay the fixed candidate on every previously reserved test start."""
from pathlib import Path
import sys
import torch
import study

if __name__=='__main__':
    torch.set_num_threads(1)
    receipt=study.read(study.D/'candidate/selection.json')
    assert study.digest(study.D/'student_policy.py')==receipt['module_sha256']==study.digest(study.D/'candidate/student_policy.py')
    for group in sys.argv[1:]:
        study.evaluate(group,'challenger',study.D/'candidate/actor.pt')
