"""Freeze one portable student using matched validation starts only."""
import argparse
import shutil
from datetime import datetime,timezone
from pathlib import Path
from evaluate import D, START, H, read, dump, digest, starts

def rank(row):
    return row['goals'],row['first'],-row['post_falls']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['nominate','freeze'])
    p.add_argument('entries',nargs='*')
    a=p.parse_args()
    roster=D/'runs/finalists.json'
    if a.step=='nominate':
        assert not roster.exists()
        rows={}
        for entry in a.entries:
            tag,source=entry.split('=',1)
            root=D/'runs/qualify'/tag
            receipt=read(root/'identity.json')
            assert receipt['sha256']==digest(D/source) and receipt['seeds']==[s['seed'] for _,s in starts('qualify')]
            rows[tag]=dict(source=source,sha256=receipt['sha256'],qualify=read(root/'summary.json')['all'])
        finalists=sorted(rows,key=lambda k:rank(rows[k]['qualify']),reverse=True)[:3]
        dump(roster,dict(validation=rows,finalists=finalists,utc=datetime.now(timezone.utc).isoformat()))
        return
    candidates=read(roster);result={}
    for tag in candidates['finalists']:
        row=candidates['validation'][tag];root=D/'runs/confirm'/tag
        receipt=read(root/'identity.json')
        assert receipt['sha256']==row['sha256']==digest(D/row['source']) and receipt['seeds']==[s['seed'] for _,s in starts('confirm')]
        z=read(root/'summary.json')['all']
        combined={k:row['qualify'][k]+z[k] for k in ('n','goals','first','post_falls')}
        result[tag]=dict(**row,confirm=z,combined=combined)
    winner=max(result,key=lambda k:rank(result[k]['combined']))
    src=result[winner];c=D/'candidate';c.mkdir(exist_ok=True)
    assert not (c/'selection.json').exists() and not (c/'actor.pt').exists()
    assert all(not (D/'runs'/panel/'challenger').exists() for panel in ['mixed-a','mixed-b'])
    shutil.copy2(D/src['source'],c/'actor.pt');(c/'actor.pt').chmod(0o444)
    assert digest(c/'actor.pt')==src['sha256'] and digest(START)==H
    dump(c/'selection.json',dict(winner=winner,sha256=src['sha256'],parent=H,utc=datetime.now(timezone.utc).isoformat(),validation=result,rule='maximize pooled validation goals, then first-strike goals, then minimize falls after contact'))
if __name__=='__main__':main()
