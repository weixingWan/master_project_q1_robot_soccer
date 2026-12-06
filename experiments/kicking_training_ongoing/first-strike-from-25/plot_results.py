"""Plot the frozen kicking comparison after the instructor and both fresh panels finish."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
NAMES=('Original 25-goal Actor','Starting Actor','Frozen challenger')
COLORS=('#536978','#2b729f','#068068')
def read(p):return json.loads(p.read_text())
def checksum(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def load_results(official=None):
    candidate=ROOT/'candidate/actor.pt'
    paths=(ROOT/'protected/original-actor.pt',ROOT/'protected/starting-actor.pt',candidate)
    ids=[checksum(p) for p in paths]
    assert ids[2]==read(ROOT/'candidate/selection.json')['sha256']
    files=(ROOT.parent/'kicking-full-goal-20261206/course-submission/kicking.json',ROOT.parent/'kicking-recovery-from25/official/kicking.json',official or ROOT/'official/kicking.json')
    if not files[0].is_file():
        files=(ROOT.parent/'whole-episode-study/course-submission/kicking.json',ROOT.parent/'recovery-from-25/official/kicking.json',files[2])
    reports=[read(p) for p in files]
    assert [r['checkpoint']['checkpoint_sha256'] for r in reports]==ids
    draws={'official':[r['episodes'] for r in reports]}
    for panel in ('mixed-a','mixed-b'):
        actors=[]
        for sha in ids:
            root=ROOT/'runs'/panel
            choices=[p.parent for p in root.glob('*/identity.json') if read(p)['sha256']==sha and (p.parent/'summary.json').is_file()]
            if not choices and (ROOT/'per-episode.jsonl.gz').exists():
                with gzip.open(ROOT/'per-episode.jsonl.gz','rt') as stream:
                    saved=[json.loads(line) for line in stream]
                rows=[{k:v for k,v in r.items() if k not in ('panel','actor','actor_sha256')} for r in saved if r['panel']==panel and r['actor_sha256']==sha]
                assert len(rows)==40
                actors.append(rows);continue
            assert choices,(panel,sha,'waiting for completed paired evaluation')
            dr=choices[0];identity=read(dr/'identity.json')
            rows=[read(dr/f'{s}.json') for s in identity['seeds']]
            assert len(rows)==40 and sum(r['verified_success'] for r in rows)==read(dr/'summary.json')['all']['goals']
            actors.append(rows)
        draws[panel]=actors
    for group in draws.values():
        starts=[[(row['seed'],row['initial_conditions']) for row in rows] for rows in group]
        assert len(group)==3 and all(len(x)==40 and x==starts[0] for x in starts)
    assert set(r['seed'] for r in draws['mixed-a'][0]).isdisjoint(r['seed'] for r in draws['mixed-b'][0])
    return paths,reports,draws
FONTS=Path('/usr/share/fonts/truetype/dejavu')
def render(reports,draws):
    im=Image.new('RGB',(1440,890),'#ffffff');g=ImageDraw.Draw(im);ink='#1b303d';muted='#4a5e6a'
    def text(x,y,msg,size,color=ink,bold=False):
        face='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        g.text((x,y),msg,font=ImageFont.truetype(str(FONTS/face),size),fill=color,anchor='lt')
    text(54,34,'First-strike kicking evaluation',42,bold=True)
    text(55,98,'Course scores and verified goals on identical perturbed starts for each Actor.',23,muted)
    for j,(name,c) in enumerate(zip(NAMES,COLORS)):
        x=55+j*450;g.rounded_rectangle((x,157,x+29,175),radius=3,fill=c);text(x+43,152,name,23,c,True)
    g.line((55,205,1386,205),fill='#d9e1e5',width=2)
    def block(x,y,title,value,total,fmt):
        text(x,y,title,22,bold=True)
        for j,(v,c) in enumerate(zip(value,COLORS)):
            sy=y+49+j*37;g.rounded_rectangle((x,sy,x+280,sy+15),radius=3,fill='#e7edf0')
            if v>0:g.rounded_rectangle((x,sy,x+round(280*v/total),sy+15),radius=3,fill=c)
            text(x+297,sy-6,fmt(v),21,c,True)
    block(55,238,'Official score',[r['task_score_out_of_15'] for r in reports],15,lambda v:f'{v:.2f}/15')
    block(515,238,'Official verified goals',[sum(r['verified_success'] for r in z) for z in draws['official']],40,lambda v:f'{v}/40')
    text(974,239,'Official scoring',22,bold=True)
    text(974,291,'The instructor combines',20,muted);text(974,324,'verified goals and partial',20,muted);text(974,357,'progress across 40 runs.',20,muted)
    g.line((55,424,1386,424),fill='#d9e1e5',width=2)
    for x,p,lab in [(55,'mixed-a','Fresh panel A · verified goals'),(515,'mixed-b','Fresh panel B · verified goals')]:
        block(x,456,lab,[sum(r['verified_success'] for r in rows) for rows in draws[p]],40,lambda v:f'{v}/40')
    z=[draws['mixed-a'][i]+draws['mixed-b'][i] for i in range(3)]
    block(974,456,'Pooled first-strike goals',[sum(r['first_strike'] for r in rows) for rows in z],80,lambda v:f'{v}/80')
    g.line((55,641,1386,641),fill='#d9e1e5',width=2)
    block(55,675,'Pooled falls after contact',[sum(r['post_contact_fall'] for r in rows) for rows in z],80,lambda v:f'{v}/80')
    text(515,679,'How to read the pooled counts',22,bold=True)
    text(515,732,'A first-strike goal crosses after a single foot-contact bout.',21,muted)
    text(515,769,'A second bout requires at least 0.10 s without contact.',21,muted)
    text(515,806,'Both counts use all 80 fresh starts across panels A and B.',21,muted)
    return im
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--official',type=Path);a.add_argument('--out',type=Path,default=ROOT/'first-strike-results.png');arg=a.parse_args()
    _,reports,panels=load_results(arg.official);im=render(reports,panels);tmp=arg.out.with_suffix('.tmp');im.save(tmp,format='PNG',optimize=True)
    with Image.open(tmp) as check:assert check.size==(1440,890);check.verify()
    tmp.replace(arg.out);print(arg.out)
