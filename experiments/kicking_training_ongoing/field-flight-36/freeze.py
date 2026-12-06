"""Freeze the single trained rolling-shot actor before any untouched or official evaluation."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,importlib.util,sys
import numpy as np
import torch
D=Path(__file__).resolve().parent
F=D.parent/'kicking-field-gaits/motion'
sys.path.insert(0,str(F))
from precise_policy import PrecisePolicy
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    torch.set_num_threads(1)
    ck=F/'precise-all.pt';p=torch.load(ck,weights_only=True,map_location='cpu')
    pack=dict(p,flight={i:[r[:8] for r in v] for i,v in p['flight'].items()})
    dest=D/'candidate';actor=dest/'actor.pt';source=dest/'student_policy.py'
    if (dest/'selection.json').exists():raise FileExistsError('Already frozen')
    torch.save(pack,actor)
    base=(F/'motion_policy.py').read_text().rsplit('\ndef load(',1)[0]
    mid=(F/'flight_policy.py').read_text()
    mid=mid[mid.index('def body_rotation('):mid.rindex('\ndef load(')]
    end=(F/'precise_policy.py').read_text()
    end=end[end.index('def predictions('):].replace('def predictions(o,rows,cfg,skip=None):','def predictions(o,rows,cfg):').replace('np.ones(len(rows),dtype=bool) if skip is None else rows[:,8]!=skip','np.ones(len(rows),dtype=bool)')
    source.write_text(base+'\n\n'+mid+'\n\n'+end)
    ref=PrecisePolicy(p)
    spec=importlib.util.spec_from_file_location('frozen_flight',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    test=m.load(actor)
    count=0
    from expert.dataset import observation_history
    points=read(F/'broad-fit.json')['sources']
    for path in points[::22]:
        with np.load(path) as z:
            o=z['observations'] if 'observations' in z else z['obs']
            h=z['initial_history'] if 'initial_history' in z else np.repeat(o[0:1],50,axis=0)
            ref.reset(0);test.reset(123)
            for k in range(min(130,len(o))):
                v=torch.from_numpy(o[k]).float();h1=torch.from_numpy(observation_history(o,k,h)).float()
                assert torch.equal(ref.action(v,h1),test.action(v,h1)) and ref.selected_id==test.selected_id
                count+=1
    entry=dict(winner='precise-all',sha256=sha(actor),module_sha256=sha(source),
         frozen_utc=datetime.now(timezone.utc).isoformat(),training_checkpoint_sha256=sha(ck),
         parent='a55a344291037b52835aa6e6c05b8b2be9cedaa555797bd2cacc9d770fffe446',
         underlying_feedback_sha256='81ea414008e075fc1f38de693defa4a3b351a7ff21e39bfae313288bc77d6c4f',
         training=read(F/'precise-all-fit.json'),training_to_deployment_exact_frames=count)
    (dest/'selection.json').write_text(json.dumps(entry,indent=2)+'\n')
    for f in [source,actor,dest/'selection.json']:f.chmod(0o444)
    print(entry['sha256'],entry['module_sha256'],count,flush=True)
if __name__=='__main__':main()
