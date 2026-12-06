"""Native goal-driven search over strike direction, swing extension and support-foot counter-rotation."""
from panel import *
from scipy.stats import rankdata
W=np.load(H/'phase-head.npz');phase=W['coef'];offset=W['inter']
# Coefficients are normalized motor targets, multiplied by learned causal swing-foot phase.
arms={
    'aim-forward':(.26,.00,.70,.32),
    'opposite-aim':(.20,.00,-.68,.28),
    'inside':(.10,-.32,0.,.40),
    'outside':(.10,.32,0.,.40),
    'drive':(.36,0.,0.,0.),
    'soft-inside':(.04,-.16,.35,.22),
    'aim-only':(.00,0.,.70,.32),
}
def export(n,design):
    extension,inward,bearing,roll=design
    mat=np.zeros((22,6),'f')
    for side in (0,1):
        i=6*side;j=6-i;op=1 if side==0 else -1
        mat[i,side]+=extension;mat[i+3,side]-=1.65*extension;mat[i+4,side]+=.325*extension
        for channel,yaw in [(side,inward*op),(side+2,bearing)]:
            mat[i+2,channel]+=yaw;mat[j+2,channel]-=.30*yaw
            mat[i+1,channel]+=roll*yaw;mat[i+5,channel]-=.50*roll*yaw
    ck=torch.load(BASE,weights_only=True,map_location='cpu');sd=ck['actor']
    sd['decoder.6.weight']+=torch.from_numpy(mat@phase);sd['decoder.6.bias']+=torch.from_numpy(mat@offset)
    file=H/(n+'.pt');torch.save(ck,file);return file
both=starts('mini')+starts('other')
fast={18300001,18300100,18300700,18310300,18310400,18310800,18310900,18300600,18300300}
screen=[pair for pair in both if pair[1]['seed'] in fast]
def rows(n,seq):return [read(H/'runs/train'/n/f"{s['seed']}.json") for l,s in seq]
def baseline(seq):return [read(H/'runs'/('mini' if s['seed']<18310000 else 'other')/'parent'/f"{s['seed']}.json") for l,s in seq]
def rank(z):
    goals=sum(r['verified_success'] for r in z);first=sum(r['first_bout_goal'] for r in z);falls=sum(r['fall'] for r in z)
    forward=[max(0,(r['release_speed'] or 0)*np.cos(np.deg2rad(r['abs_error'] or 90.))) for r in z]
    return [goals,first,-falls,round(np.mean(np.minimum(forward,7)),4)]
if __name__=='__main__':
    dump(H/'search-protocol.json',dict(start=SHA,screen=screen,full=both,confirm=starts('confirmation'),designs=arms,rank='verified whole-episode goals, then first-bout goals, fewer falls, capped release speed toward goal'))
    scores={};files={}
    for n,arm in arms.items():
        file=export(n,arm);files[n]=file
        run('train',n,file,seq=screen);scores[n]=rank(rows(n,screen))
        dump(H/'screen-progress.json',dict(parent=rank(baseline(screen)),scores=scores))
    shortlisted=sorted(scores,key=scores.get,reverse=True)[:2];full={}
    for n in shortlisted:
        run('train',n,files[n],seq=both);full[n]=rank(rows(n,both))
    winner=max(full,key=full.get)
    dump(H/'nomination.json',dict(winner=winner,sha=digest(files[winner]),stage1=scores,stage2=full,baseline=rank(baseline(both))))
    run('confirmation',winner,files[winner])
    run('confirmation','parent',BASE)
