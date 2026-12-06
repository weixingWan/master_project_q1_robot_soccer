"""Film a held-out first-kick rescue using both frozen course entry points."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import json,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import imageio_ffmpeg,mujoco,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parents[1];OUT=D/'report';P=D.parent/'kicking-flight-study'
sys.path.insert(0,str(D.parent/'kicking-close-from28'))
import study
from study import run_episode
shared_player=None
def player(tag):
    global shared_player
    folder=(P if tag=='parent' else D)/'candidate'
    c=study.module('film_'+tag,folder/'student_policy.py').load(folder/'actor.pt','cpu')
    if shared_player is None:shared_player,_=study.model(study.BASE)
    p=shared_player
    def bridge(o,h):
        args={'observation':o[0].numpy().copy(),'history':h[0].numpy().copy()}
        return torch.as_tensor(c.act(args),dtype=torch.float32).unsqueeze(0)
    p.policy=bridge
    return p,c
def capture(tag,layout,st,expected):
    p,controller=player(tag)
    step=p.step;clock=[];states=[]
    def save():
        states.append(p.data.qpos.copy());clock.append(p.physics_steps*p.model.opt.timestep)
    def record(*args,**kwargs):
        if not states:save()
        before=p.physics_steps
        result=step(*args,**kwargs)
        if before!=p.physics_steps and p.physics_steps%25==0:save()
        return result
    p.step=record
    try:r=run_episode(p,controller,layout,st)
    finally:p.step=step
    actual=json.loads(json.dumps(r))
    assert all(actual[k]==expected[k] for k in actual),(st['seed'],tag,[k for k in actual if actual[k]!=expected[k]])
    if not np.isclose(clock[-1],p.physics_steps*p.model.opt.timestep):save()
    return p,np.array(states),np.array(clock)

def phase(row,t,duration):
    if row['verified_success'] and t>=row['completion_time_s']:
        if row['upright_extra_2s'] and t+.001>=duration:return 'Upright 2 s after scoring'
        return ('First-kick goal' if row['first_strike'] else 'Goal scored')+'  ·  Checking balance'
    if t+.001>=duration:
        return {'out':'Out of bounds','fall':'Fell','evaluation_horizon':'Time limit'}.get(row['terminal_cause'],row['terminal_cause'])
    if row['first_touch_s'] is not None and t>=row['first_touch_s']:return 'Ball contacted'
    return 'Approaching ball'

def render(path,old,new,data):
    width,height=512,340;fps=20
    canvas_w,canvas_h=2*width,height+136
    m=data[0][0].model;m.vis.global_.offwidth=width;m.vis.global_.offheight=height;m.vis.quality.offsamples=0
    md=mujoco.MjData(m);cam=mujoco.MjvCamera();cam.azimuth=80;cam.elevation=-23
    font_dir=Path('/usr/share/fonts/truetype/dejavu')
    def font(file,px):return ImageFont.truetype(str(font_dir/file),px)
    regular=font('DejaVuSans.ttf',17);bold=font('DejaVuSans-Bold.ttf',21)
    # The panels share physical time. A missed parent's full 60 s result is recorded separately.
    end=float(data[1][2][-1]) if new['verified_success'] else float(min(max(p[2][-1] for p in data),12.))
    frames=int(np.ceil(end*fps))+1;ff=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{canvas_w}x{canvas_h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-crf','21','-preset','veryfast','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with mujoco.Renderer(m,height=height,width=width) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for j in range(frames+fps):
                t=min(j/fps,end)
                im=Image.new('RGB',(canvas_w,canvas_h),'#14222a');draw=ImageDraw.Draw(im)
                draw.text((15,8),f"Matched start  ·  {new['initial_conditions']['base_case']['distance']:.1f} m at {new['initial_conditions']['base_case']['heading_degrees']:+.0f}°  ·  Seed {new['seed']}",fill='white',font=bold)
                for k,((p,states,clock),row) in enumerate(zip(data,[old,new])):
                    pos=min(np.searchsorted(clock,t+.000001,side='right')-1,len(clock)-1)
                    md.qpos[:]=states[pos];mujoco.mj_forward(m,md)
                    robot=md.qpos[p.root_addr:p.root_addr+2];ball=md.qpos[p.ball_addr:p.ball_addr+2];gap=np.linalg.norm(ball-robot)
                    cam.lookat[:]=[*(.62*robot+.38*ball),.44];cam.distance=min(12.,2.75+1.25*gap)
                    renderer.update_scene(md,camera=cam);renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(renderer.render()),(k*width,71))
                    name=('Protected 36-goal actor','Mid-range strike specialist')[k]
                    draw.text((k*width+15,41),name,font=regular,fill=('#c2ddf4','#9ee8cc')[k])
                    tm=min(t,clock[-1]);draw.text((k*width+15,417),f"{tm:.2f} s   ·   {phase(row,tm,clock[-1])}",font=regular,fill='white')
                    outcome={'goal':'verified goal','evaluation_horizon':'time limit','fall':'fall','out':'out of bounds'}.get(row['terminal_cause'],row['terminal_cause'])
                    if outcome=='verified goal' and not row['verified_success']:outcome='unverified crossing'
                    draw.text((k*width+15,443),f"Full episode ended with {outcome}",font=regular,fill='#b8c9ce')
                proc.stdin.write(im.tobytes())
        finally:proc.stdin.close()
        assert proc.wait()==0
    subprocess.run([ff,'-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
    buf=path.read_bytes();assert 0<buf.index(b'moov')<buf.index(b'mdat')
    return dict(fps=fps,frames=frames+fps,playback_seconds=(frames+fps)/fps,simulated_seconds=end,
                codec='H.264 yuv420p',faststart=True,full_decode_verified=True)

def main():
    from statistics import median
    torch.set_num_threads(2)
    eligible=[]
    for f in sorted((D/'grading/challenger/replay').glob('*.json')):
        b=study.read(f);a=study.read(P/'grading/challenger/replay'/f.name)
        if b['first_strike'] and b['upright_extra_2s'] is True and not a['verified_success']:
            eligible.append((a,b))
    panel='official 40'
    if not eligible:
        torch.set_num_threads(1)
        panel='fresh mixed'
        for f in sorted((D/'mixed').glob('mid-mixed-*/challenger/[0-9]*.json')):
            b=study.read(f);a=study.read(f.parent.parent/'parent'/f.name)
            if b['first_strike'] and b['upright_extra_2s'] is True and not a['verified_success']:eligible.append((a,b))
    assert eligible
    mid=[v for v in eligible if v[1]['layout'] in (6,7,14,15)] or eligible
    middle=median(b['completion_time_s'] for a,b in mid)
    old,new=min(mid,key=lambda z:(abs(z[1]['completion_time_s']-middle),z[1]['seed']))
    init=new['initial_conditions'];layout=new['layout']
    st=dict(seed=new['seed'],case_id=new['case_id'],position_offset_xy_m=init['position_offset_xy_m'],yaw_offset_deg=init['yaw_offset_deg'])
    data=[capture(tag,layout,st,r) for tag,r in [('parent',old),('challenger',new)]]
    out=OUT/'paired-mid-strike.mp4'
    with TemporaryDirectory(dir=OUT) as td:
        temp=Path(td)/'clip.mp4';meta=render(temp,old,new,data);temp.replace(out)
    meta.update(seed=new['seed'],panel=panel,layout=layout,eligible_rescues=len(eligible),
      selection='Median-time upright first-kick rescue in a trained mid-range region; prefer the official 40.',
      parent_checkpoint=study.read(P/'candidate/selection.json')['sha256'],
      challenger_checkpoint=study.read(D/'candidate/selection.json')['sha256'],parent=old,challenger=new)
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(out,new['seed'],panel,meta['playback_seconds'],flush=True)
if __name__=='__main__':main()
