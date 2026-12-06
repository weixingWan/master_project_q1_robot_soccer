from panels import *
import statistics
def stats(seq,tag):
    rr=[read(H/'runs/local-train'/tag/f"{s['seed']}.json") for l,s in seq]
    target=[r for r in rr if r['layout'] in [6,7]];control=[r for r in rr if r not in target]
    return dict(n=len(rr),goals=sum(r['verified_success'] for r in rr),first=sum(r['first_bout_goal'] for r in rr),falls=sum(r['fall'] for r in rr),target=sum(r['verified_success'] for r in target),target_out=sum(r['terminal_cause']=='out' for r in target),target_error=statistics.median(r['signed_error'] for r in target if r['signed_error'] is not None),control=sum(r['verified_success'] for r in control))
if __name__=='__main__':
    seq=starts('local-train');short=seq[:16]
    results={}
    for tag in ['targeted','targeted-tight']:
        evaluate('local-train',tag,HLOC/(tag+'.pt'),seq=short);results[tag]=stats(short,tag)
        dump(HLOC/'progress.json',dict(short_parent=stats(short,'parent'),short=results))
    # Preserve controls explicitly in the ranking. Independently check the best fixed model.
    rank=lambda r:(r['goals'],r['target'],-r['target_out'],-r['falls'],r['first'])
    choice=max(results,key=lambda k:rank(results[k]))
    dump(HLOC/'choice.json',dict(winner=choice,sha256=digest(HLOC/(choice+'.pt')),screen=results,short_parent=stats(short,'parent')))
    evaluate('local-train',choice,HLOC/(choice+'.pt'))
    print('final training',choice,stats(seq,choice),stats(seq,'parent'),flush=True)
    evaluate('local-confirm',choice,HLOC/(choice+'.pt'))
