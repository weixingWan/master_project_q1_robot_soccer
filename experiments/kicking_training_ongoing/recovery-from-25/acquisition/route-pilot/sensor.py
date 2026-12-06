"""Sensor features with no field-site coordinates, reference IDs or absolute heading."""
import numpy as np

DISTANCES=np.array([.4,.8,1.5,3.0])
def features(h):
    h=np.asarray(h)
    obs=h[:,::2]
    xy=obs[:,:,6:8];seen=obs[:,:,8]>.5
    count=seen.sum(1);den=count.clip(1)
    r=np.linalg.norm(xy,axis=-1)
    weights=np.exp(-np.arange(25)/8.)[None,:]*seen
    mass=weights.sum(1).clip(.001)
    d=(r*weights).sum(1)/mass
    vec=np.linalg.norm((xy*weights[:,:,None]).sum(1),axis=-1)/mass
    age=np.where(count>0,seen.argmax(1)*.04,1.)
    newest=r[np.arange(len(r)),seen.argmax(1)]
    oldmass=weights[:,8:].sum(1)
    older=np.divide((r[:,8:]*weights[:,8:]).sum(1),oldmass,out=d.copy(),where=oldmass>.01)
    spread=np.sqrt(((r-d[:,None])**2*weights).sum(1)/mass)
    clk=(np.max(np.abs(obs[:,:,57:79]),axis=2)>.003).mean(1)
    # Gravity x/y and waist motion explain camera pitch and action-induced displacement.
    tilt=obs[:,:5,0].mean(1);roll=obs[:,:5,1].mean(1)
    waist=obs[:,:5,26].mean(1)
    source=np.column_stack([d,vec,newest,d-older,spread,age,count/25,clk,tilt,roll,waist])
    return source,count
def class_features(x):
    bumps=np.exp(-.5*((x[:,0,None]-DISTANCES)/np.array([.20,.25,.36,.65]))**2)
    return np.column_stack((x,bumps,x[:,0]*x[:,7],x[:,0]*x[:,8],x[:,3]*x[:,7]))
