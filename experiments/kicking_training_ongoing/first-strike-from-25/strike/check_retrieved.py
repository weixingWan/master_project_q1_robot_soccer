from optimize import *
if __name__=='__main__':
    scores={}
    for n in ('retrieved','retrieved-soft'):
        run('train',n,H/(n+'.pt'),seq=screen)
        scores[n]=rank(rows(n,screen))
    choice=max(scores,key=scores.get)
    info=dict(screen=scores,parent=rank(baseline(screen)),design='Joint feedback from accurately aimed, fast, stable verified first strikes. Matched on swing-side, strike phase, goal direction, lean, posture and joint velocity.')
    if scores[choice]>info['parent']:
        run('train',choice,H/(choice+'.pt'),seq=both)
        info['full']=rank(rows(choice,both));info['full_parent']=rank(baseline(both))
        if info['full']>info['full_parent']:
            run('confirmation',choice,H/(choice+'.pt'))
            info['checked']=choice
    dump(H/'retrieved-native.json',info)
