"""Evaluate native latent routes and references on independently drawn training starts."""
import json
from pathlib import Path
import sys
import torch
D=Path(__file__).resolve().parent
RECOVERY=D.parents[1]
OLD=RECOVERY.parent/'kicking-from25'
sys.path.insert(0,str(OLD))
import review
review.ROOT=D
B=RECOVERY/'protected/actor.pt'
C=RECOVERY/'combined/causal-recovery.pt'
review.PANELS['training']=(17100000,list(range(24))+[4,6,10,11,16,22],'train')
review.PANELS['development']=(17112000,list(range(24))+[5,7,10,11,17,23],'validation')
if __name__=='__main__':
    torch.set_num_threads(1)
    for tag in sys.argv[1:]:
        if tag in ['parent','causal-recovery']:
            review.evaluate('training',tag,B if tag=='parent' else C)
        else:
            from router import evaluate
            evaluate(tag)
