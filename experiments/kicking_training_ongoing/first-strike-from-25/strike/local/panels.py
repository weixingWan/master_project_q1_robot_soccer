from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from panel import *
HLOC=Path(__file__).resolve().parent
PANELS.update({'local-train':(18350000,[6,10,7,20,6,14,7,11,6,19,7,13,6,10,7,22,6,16,7,8,6,3,7,4,6,21,7,18,6,11,7,15],'train'),'local-confirm':(18360000,[7,11,6,22,7,13,6,10,7,12,6,19,7,21,6,9,7,16,6,4,7,18,6,11,7,17,6,10],'train')})
def evaluate(p,n,ck,record=False,seq=None):return run(p,n,ck,record,seq)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('panel');a.add_argument('name');a.add_argument('path',type=Path);a.add_argument('--save',action='store_true');opts=a.parse_args()
    evaluate(opts.panel,opts.name,opts.path,opts.save)
