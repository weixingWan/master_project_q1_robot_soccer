"""Estimate the response to a hip/ankle correction on identical failing entry states."""
from panels import *
from q1_soccer.play import StudentPlayback
torch.set_num_threads(1)
p=StudentPlayback(BASE,reset_mode='default').player;original=p.policy
class Pulse:
 def __init__(self,base):self.base=base
 def __call__(self,o,h):
    a=self.base(o,h);u=(p.control_steps*.02-self.t+.23)/.29
    if 0<u<1:a=a+np.sin(np.pi*u)**2*self.delta
    return a
ctrl=Pulse(original);p.policy=ctrl
configs={'right':(-.23,-.10),'left':(.23,.10),'right-ankle':(-.23,.10),'left-ankle':(.23,-.10)}
if __name__=='__main__':
 seq=starts('local-train')
 for layout,st in seq:
    if layout not in (6,7):continue
    src=H/'runs/local-train/parent'/f"{st['seed']}.json"
    if not src.exists():continue
    base=read(src);m=base['signed_error']
    if base['verified_success'] or m is None or abs(m)<6 or base['terminal_cause']!='out':continue
    dr=HLOC/'paired'/str(st['seed']);dr.mkdir(exist_ok=True,parents=True)
    for mode,(yaw,roll) in configs.items():
        path=dr/(mode+'.json')
        if path.exists():continue
        d=torch.zeros(22);side=base['first_side'];j=6*side;k=6-j
        d[j+2]=yaw;d[k+2]=-.3*yaw;d[j+1]=roll;d[j+5]=-.5*roll
        ctrl.t=base['first_touch_s'];ctrl.delta=d
        r,data=measured(p,layout,st,True)
        with np.load(src.with_suffix('.npz')) as q:
            prefix=int(np.ceil((ctrl.t-.23)/.02))+1
            assert np.array_equal(q['observations'][:prefix],data['observations'][:prefix])
        dump(path,dict(**r,mode=mode,original_error=m,identical_prefix=prefix))
        if r['verified_success']:np.savez_compressed(path.with_suffix('.npz'),**data)
        print(st['seed'],m,mode,r['verified_success'],r['signed_error'],flush=True)
