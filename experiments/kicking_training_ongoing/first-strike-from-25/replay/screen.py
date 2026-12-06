"""Compare supervised rescue fits on fresh, matched training seeds before common validation."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from evaluate import START,prior,evaluate
prior.PANELS['replay-check']=(18_360_000,list(range(24))+[4,6,10,11,16,23],'train')
for tag in sys.argv[1:]:
    evaluate('replay-check',tag,START if tag=='starting' else D/(tag+'.pt'))
