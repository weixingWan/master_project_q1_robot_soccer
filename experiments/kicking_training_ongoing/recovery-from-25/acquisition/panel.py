"""Matched whole-episode training and development evaluation using instructor playback."""
from pathlib import Path
import json
import sys
import torch
D=Path(__file__).resolve().parent
OLD=D.parents[1]/'kicking-from25'
sys.path.insert(0,str(OLD))
import review
review.ROOT=D
# Six hard close starts and six positive-heading balance controls, plus ordinary starts.
review.PANELS['screen']=(16100000,[10,11,22,23,16,17,10,11,4,5,6,8,10,11,12,18],'train')
review.PANELS['confirm']=(16106000,[10,11,22,23]*3+list(range(24)),'train')
if __name__=='__main__':
    torch.set_num_threads(1); panel=sys.argv[1]
    for name in sys.argv[2:]:
        ck=review.INCUMBENT if name=='frozen' else D/(name+'.pt')
        review.evaluate(panel,name,ck)
