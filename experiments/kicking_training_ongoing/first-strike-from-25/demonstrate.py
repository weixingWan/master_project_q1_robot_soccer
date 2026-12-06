"""Film and decode a matched instructor replay of the frozen Actor's first-strike rescue."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,json,statistics,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from q1_soccer.play import StudentPlayback
from evaluate import episode,starts,dump
from plot_results import ROOT,FONTS,load_results,checksum

def capture(ck,layout,st,expected):
    p=StudentPlayback(ck,reset_mode='default').player;step=p.step;states=[];clock=[]
    def sample(*args,**kwargs):
        before=p.physics_steps
        if not states:states.append(p.data.qpos.copy());clock.append(0.)
        result=step(*args,**kwargs)
        if p.physics_steps>before and p.physics_steps%25==0:
            states.append(p.data.qpos.copy());clock.append(p.physics_steps*p.model.opt.timestep)
        return result
    p.step=sample
    try:r=episode(p,layout,st)
    finally:p.step=step
    assert json.loads(json.dumps(r))==expected,('replay mismatch',st['seed'],ck)
    if clock[-1]+1e-8<p.physics_steps*p.model.opt.timestep:
        states.append(p.data.qpos.copy());clock.append(p.physics_steps*p.model.opt.timestep)
    return p,states,clock

def run(official,out):
    torch.set_num_threads(1);paths,_,draws=load_results(official)
    cases=[]
    for panel in ('mixed-a','mixed-b'):
        seq=starts(panel);a,b=draws[panel][1:]
        for (layout,st),old,new in zip(seq,a,b):
            assert st['seed']==old['seed']==new['seed']
            if not old['verified_success'] and new['first_strike'] and not new['fall']:
                cases.append((panel,layout,st,old,new))
    if not cases:
        raise SystemExit('The frozen candidate has no first-strike goal that rescues a missed parent goal on these 80 paired starts.')
    subset=[q for q in cases if q[3]['post_contact_fall']] or cases
    med=statistics.median(q[4]['completion_time_s'] for q in subset)
    panel,layout,st,old,new=min(subset,key=lambda q:(abs(q[4]['completion_time_s']-med),q[2]['seed']))
    data=[capture(ck,layout,st,row) for ck,row in zip(paths[1:],(old,new))]
    model=data[0][0].model;w,h=576,352;model.vis.global_.offwidth=w;model.vis.global_.offheight=h;model.vis.quality.offsamples=0
    md=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.azimuth=84;cam.elevation=-24
    names=['Starting Actor','Frozen challenger'];colors=['#a3d8fb','#a3eacb']
    regular=ImageFont.truetype(str(FONTS/'DejaVuSans.ttf'),18);title=ImageFont.truetype(str(FONTS/'DejaVuSans-Bold.ttf'),23)
    ff=imageio_ffmpeg.get_ffmpeg_exe();fps=20;frames=max(len(z[1]) for z in data);size=(2*w,h+137)
    def status(row,t,ended):
        if ended:
            return {'fall':'Fell','out':'Out of bounds','evaluation_horizon':'Time limit','goal':'Verified first-strike goal'}.get(row['terminal_cause'],row['terminal_cause'])
        return 'After first contact' if row['first_touch_s'] is not None and t>=row['first_touch_s'] else 'Approaching'
    groups=new['initial_conditions']['base_case']
    with TemporaryDirectory(dir=out.parent) as tmp:
        path=Path(tmp)/'first-strike.mp4'
        # H.264 yuv420p requires even dimensions.
        width,height=size;height+=height%2
        cmd=[ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-crf','21','-preset','veryfast','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
        with mujoco.Renderer(model,height=h,width=w) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            try:
                for n in range(frames+fps):
                    im=Image.new('RGB',(width,height),'#15232d');g=ImageDraw.Draw(im)
                    g.text((18,10),f"Matched first-strike replay   ·   {groups['distance']:g} m   ·   {groups['heading_degrees']:+g}°   ·   Seed {st['seed']}",font=title,fill='white')
                    for i,((p,states,clock),row) in enumerate(zip(data,(old,new))):
                        k=min(n,len(states)-1);md.qpos[:]=states[k];mujoco.mj_forward(model,md)
                        robot=md.qpos[p.root_addr:p.root_addr+2];ball=md.qpos[p.ball_addr:p.ball_addr+2]
                        cam.lookat[:]=[*((robot*.57)+(ball*.43)),.42];cam.distance=min(14.,3.2+1.37*np.linalg.norm(ball-robot))
                        renderer.update_scene(md,camera=cam);renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                        im.paste(Image.fromarray(renderer.render()),(i*w,75))
                        g.text((i*w+18,47),names[i],font=regular,fill=colors[i]);s=clock[k]
                        g.text((i*w+18,h+87),f'{s:5.2f} s   ·   {status(row,s,k==len(states)-1)}',font=regular,fill='white')
                    proc.stdin.write(im.tobytes())
            finally:proc.stdin.close()
            assert proc.wait()==0
        subprocess.run([ff,'-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
        binary=path.read_bytes();assert 0<binary.index(b'moov')<binary.index(b'mdat');path.replace(out)
    dump(out.with_suffix('.json'),dict(seed=st['seed'],panel=panel,layout=layout,perturbation=st,checkpoints=[checksum(c) for c in paths[1:]],terminal=[old['terminal_cause'],new['terminal_cause']],instructor_first_strike=new['first_strike'],source_episodes=[old,new],matching_cases=len(cases),chosen_from=len(subset),selection='Median candidate completion time among post-contact parent falls rescued by an upright first-strike goal; all matching misses if no such falls.',fps=fps,frames=frames+fps,codec='H.264 yuv420p',full_decode_verified=True,replay_matches_all_recorded_fields=True))
    print(out,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--official',type=Path);ap.add_argument('--out',type=Path,default=ROOT/'candidate/paired-first-strike.mp4');arg=ap.parse_args();run(arg.official,arg.out)
