"""Collect the frozen 36's own selected primitive on every physical training start."""
import os,sys,shutil,importlib.util
from pathlib import Path
import numpy as np,torch
from collect_mid import D,M,old,read,dump,shots,fast_shot,starts,name
def frozen():
    spec=importlib.util.spec_from_file_location('saved36_mid',old/'student_policy.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.load(old/'actor.pt')
def main():
    torch.set_num_threads(1);os.environ['Q1_MOTION_BANK']='extended-v1';shots.init();parent=frozen()
    rows=[]
    for l,st in starts('mid-fit'):
        seed=st['seed']
        record=next((D/'mid-fit').glob(f'*/*/{seed}.json'));o=np.zeros(79,dtype='f');o[9:13]=read(record)['obs']
        parent.reset(0);parent.select(o);idx=parent.selected_id
        assert idx is not None
        src=D/'mid-fit'/name(idx,.85)/str(idx)/f'{seed}.json'
        dest=D/'baseline'/str(idx);dest.mkdir(exist_ok=True,parents=True)
        if src.exists():shutil.copyfile(src,dest/src.name)
        else:
            shots.c.gain=parent.gain
            fast_shot.evaluate((str(D/'baseline'),l,st,idx))
        rows.append(read(dest/f'{seed}.json'))
    dump(D/'baseline.json',rows);print([(group,sum(bool(r['bouts']==1 and r['projected_y'] is not None and abs(r['projected_y'])<1.3 and r['cause']!='fall') for r in rows if r['layout']//2==group)) for group in (3,7)])
if __name__=='__main__':main()
