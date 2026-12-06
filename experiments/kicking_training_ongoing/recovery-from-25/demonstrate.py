"""Show the same fresh +60-degree approach for the two evaluated, frozen Actors."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
import torch
import mujoco
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
from q1_soccer.play import StudentPlayback
from evaluate_q1 import fixed_cases
from course_evaluation.runner import _kicking_episode
from review import ROOT,BASE,starts,read,digest,dump

def run():
    torch.set_num_threads(1);pairs=dict((s['seed'],(p,l,s)) for p in ['mixed','close'] for l,s in starts(p))
    choose=[]
    for seed,(panel,layout,st) in pairs.items():
        if layout not in (10,11):continue
        a,b=[read(ROOT/'review'/panel/tag/(str(seed)+'.json')) for tag in ['frozen','challenger']]
        value=(int(b['verified_success'])-int(a['verified_success']),int(b['first_touch_s'] is not None)-int(a['first_touch_s'] is not None),b['post_touch_progress_m']-a['post_touch_progress_m'])
        choose.append((value,seed,a,b))
    _,seed,a,b=max(choose,key=lambda c:(c[0],-c[1]));panel,l,st=pairs[seed]
    checkpoints=[BASE,ROOT/'candidate/actor.pt'];players=[];clips=[]
    for ck,row in zip(checkpoints,[a,b]):
        p=StudentPlayback(ck,reset_mode='default').player;seq=[];original=p.step
        def sample(*args,**k):
            before=p.physics_steps
            if before==0 and not seq:seq.append(p.data.qpos.copy())
            ret=original(*args,**k)
            if p.physics_steps>before and p.physics_steps%25==0 and len(seq)<=160:seq.append(p.data.qpos.copy())
            return ret
        p.step=sample
        try:r=_kicking_episode(p,fixed_cases()[l],st,duration_s=60.)
        finally:p.step=original
        assert all(r[k]==row[k] for k in ('seed','success','first_touch_s','steps','terminal_cause','post_touch_progress_m'))
        players.append(p);clips.append(seq)
    m=players[0].model;m.vis.global_.offwidth=512;m.vis.global_.offheight=340;m.vis.quality.offsamples=0
    data=mujoco.MjData(m);cam=mujoco.MjvCamera();cam.azimuth=84;cam.elevation=-24
    ff=imageio_ffmpeg.get_ffmpeg_exe();out=ROOT/'candidate';fps=20
    font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
    title,body=font(23),font(17);frames=max(len(x) for x in clips);ck=(ROOT/'candidate/actor.pt')
    with TemporaryDirectory(dir=out) as stage:
        f=Path(stage)/'example.mp4';cmd=[ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1024x450','-r','20','-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','21','-preset','veryfast','-threads','2','-movflags','+faststart',str(f)]
        with mujoco.Renderer(m,height=340,width=512) as rend,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            try:
                for i in range(frames+20):
                    img=Image.new('RGB',(1024,450),'#152129');w=ImageDraw.Draw(img)
                    w.text((16,8),f'Same perturbed start  ·  0.8 m, +60°  ·  Seed {seed}',font=title,fill='white')
                    for j,(trajectory,row,name) in enumerate(zip(clips,[a,b],['Protected 25-goal actor','Trained challenger'])):
                        k=min(i,len(trajectory)-1);p=players[j];data.qpos[:]=trajectory[k];mujoco.mj_forward(m,data)
                        robot=data.qpos[p.root_addr:p.root_addr+2];ball=data.qpos[p.ball_addr:p.ball_addr+2]
                        cam.lookat[:]=[*((.65*robot)+(.35*ball)),.43];cam.distance=min(13.,2.9+1.4*np.linalg.norm(ball-robot))
                        rend.update_scene(data,camera=cam);rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                        img.paste(Image.fromarray(rend.render()),(j*512,73))
                        w.text((j*512+16,45),name,font=body,fill='#d4e5e4')
                        cause={'evaluation_horizon':'time limit','out':'out of bounds'}.get(row['terminal_cause'],row['terminal_cause'])
                        touch=row['first_touch_s'];text='no touch' if touch is None else f'first touch {touch:.2f} s'
                        w.text((j*512+16,420),f'{k/fps:.2f} s   ·   {text}   ·   Full run: {cause}',font=body,fill='white')
                    proc.stdin.write(img.tobytes())
            finally:proc.stdin.close()
            assert proc.wait()==0
        subprocess.run([ff,'-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
        binary=f.read_bytes();assert 0<binary.index(b'moov')<binary.index(b'mdat');f.replace(out/'paired-approach.mp4')
    dump(out/'paired-approach.json',dict(panel=panel,seed=seed,layout=l,perturbation=st,parent=digest(BASE),candidate=digest(ck),frames=frames+20,clip_seconds=(frames+20)/20,terminal=[a['terminal_cause'],b['terminal_cause']],max_segment_s=8.,selection='most improved close-right held-out example by goal, then contact, then goalward travel',codec='H.264 yuv420p',full_decode_verified=True))
if __name__=='__main__':run()
