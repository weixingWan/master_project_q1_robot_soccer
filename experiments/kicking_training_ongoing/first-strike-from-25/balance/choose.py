from panel import D,ev
from collect import read,dump
import subprocess,sys
family=['pre-reused','pre-release-damp']
scores={t:read(D/'runs/select'/t/'summary.json')['all'] for t in family}
rank=lambda a:(a['goals']+a['first'],a['first'],-a['post_falls'])
best=max(family,key=lambda t:rank(scores[t]));dump(D/'early-choice.json',dict(best=best,scores=scores))
ev.evaluate('all-layout',best,D/(best+'.pt'))
subprocess.run([sys.executable,str(D/'demo_verify.py')],check=True)
subprocess.run([sys.executable,str(D/'audit.py')],check=True)
subprocess.run([sys.executable,str(D/'report.py')],check=True)
