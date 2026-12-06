from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from evaluate import START,prior,evaluate,dump
prior.PANELS['arm-fit']=(18_470_000,[0,2,4,6,8,10,11,12,14,16,18,20,22,23,7,15],'train')
stats={}
for name in ('starting','posture-soft','counter-swing-full','posture-full','counter-swing-soft'):
    group=evaluate('arm-fit',name,START if name=='starting' else D/(name+'.pt'))
    stats[name]=group
winner=max([n for n in stats if n!='starting'],key=lambda n:(stats[n]['all']['first'],stats[n]['all']['goals'],-stats[n]['all']['post_falls'],stats[n]['close_right']['contact']))
dump(D/'selection.json',dict(winner=winner,screen=stats))
evaluate('screen',winner,D/(winner+'.pt'))
