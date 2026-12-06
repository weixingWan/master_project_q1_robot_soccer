"""Resolve first-shot sensitivity to relative heading on training-only positions and camera streams."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
import numpy as np
from shots import D,init,shot,prev,starts,read,dump
def main():
    init();groups=defaultdict(list)
    for f in sorted((D/'shot-fit').glob('*/*.json')):
        r=read(f)
        if r['layout'] in (4,5):groups[r['id']].append(r)
    assert all(len(r)==24 for r in groups.values())
    def merit(r):
        y=r.get('projected_y');speed=r.get('speed')
        if y is None or r['cause']=='fall' or r['bouts']!=1:return -1.
        return np.clip(1.-abs(y)/1.3,-1.,1.)+.12*np.clip(speed,0,1)
    rank=sorted(groups,key=lambda k:np.mean([merit(x) for x in groups[k]]),reverse=True)
    keep=set(rank[:7])
    for lo in np.arange(-66,-55,2.):
        def local(k):
            rr=[merit(r) for r in groups[k] if lo<=np.rad2deg(np.arctan2(r['obs'][1],r['obs'][0]))<lo+2]
            return np.mean(rr) if rr else -2
        keep.add(max(groups,key=local))
    reg='shot-dense';angles=np.linspace(-5,5,51)
    layouts=[4,5]*len(angles)
    prev.prior.PANELS[reg]=(26_650_000,layouts,'train')
    jobs=[]
    for j,(l,st) in enumerate(starts(reg)):
        st=dict(st,yaw_offset_deg=float(angles[j//2]))
        for i in sorted(keep):
            root=D/reg/str(i);root.mkdir(parents=True,exist_ok=True)
            if not (root/(str(st['seed'])+'.json')).exists():jobs.append((reg,l,st,i))
    dump(D/'dense-design.json',dict(jitter_degrees=angles.tolist(),selected=sorted(keep),training_mean={str(i):float(np.mean([merit(r) for r in rows])) for i,rows in groups.items()}))
    workers=int(sys.argv[1])
    if workers==1:
        for i,job in enumerate(jobs,1):
            shot(job)
            if i%75==0:print(i,len(jobs),flush=True)
    else:
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as pool:
            for i,_ in enumerate(pool.map(shot,jobs,chunksize=7),1):
                if i%75==0:print(i,len(jobs),flush=True)
if __name__=='__main__':main()
