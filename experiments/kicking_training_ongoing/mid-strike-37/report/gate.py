"""Check independent target and mixed results before exposing the frozen policy to teacher seeds."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def main():
    group=read(D/'mixed/summary.json')['panels']['pooled']
    targeted=read(D/'results.json')['targets']
    target=[targeted[t] for t in ('parent','specialist')]
    wide=[group[t] for t in ('parent','challenger')]
    assert [r['n'] for r in target]==[48,48] and [r['n'] for r in wide]==[80,80]
    fr=read(D/'candidate/selection.json')
    for k,path in [('sha256','actor.pt'),('module_sha256','student_policy.py')]:
        with (D/'candidate'/path).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==fr[k]
    passed=(target[1]['goals']>target[0]['goals'] and wide[1]['goals']>=wide[0]['goals'])
    out=D/'grading';out.mkdir(exist_ok=True)
    record=dict(admitted=passed,utc=datetime.now(timezone.utc).isoformat(),
                candidate_sha256=fr['sha256'],module_sha256=fr['module_sha256'],
                targeted_goals=[r['goals'] for r in target],mixed_goals=[r['goals'] for r in wide])
    p=out/'admission.json'
    if p.exists():assert read(p)['admitted']==passed
    else:p.write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)
    return 0 if passed else 2
if __name__=='__main__':raise SystemExit(main())
