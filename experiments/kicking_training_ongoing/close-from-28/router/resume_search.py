"""Run native training rollouts with a bounded shared-memory worker pool."""
import itertools
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from search import names,rollout,choose,fit,read,torch
def task(args):
    group,name,i,n=args
    rollout(group,name,i,n)
    return (group,name,i)
def main():
    torch.set_num_threads(1)
    group=sys.argv[1];work=int(sys.argv[2]);models=sys.argv[3:]
    if group=='short':models=names
    tasks=[(group,n,0,1) for n in models] if group=='short' else [(group,n,i,work) for i in range(work) for n in models]
    with ProcessPoolExecutor(work,mp_context=multiprocessing.get_context('fork')) as pool:
        for t in pool.map(task,tasks):print(t,flush=True)
    if group=='short':choose()
if __name__=='__main__':main()
