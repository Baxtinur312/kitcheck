import csv,hashlib,json
from pathlib import Path
import verify_previous
root=Path(__file__).resolve().parent
d=root/'station';r=d/'record'
def js(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    if not __debug__:raise RuntimeError('Run without -O')
    verify_previous.verify()
    lock=js(r/'lock.json')
    for name,h in lock['files'].items():
        p=d/name
        if not p.exists() or p.suffix in ('.py','.md'):continue
        assert sha(p)==h,name
    assert len(lock['source'])==1000
    stages=['lock','actions','actions_seal','predictions','prediction_seal','score_started','outcome']
    t=[js(r/(s+'.json'))['utc'] for s in stages]
    assert all(x<y for x,y in zip(t,t[1:]))
    assert sha(r/'actions.json')==js(r/'actions_seal.json')['actions']
    assert sha(r/'predictions.json')==js(r/'prediction_seal.json')['predictions']
    report=js(r/'outcome.json');pred=js(r/'predictions.json')['scores']
    assert report['csv']==sha(r/'results.csv')
    with (r/'results.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    assert len(rows)==400
    for mode in ['rail','heavy']:
        group=[x for x in rows if x['layout']==mode]
        assert len(group)==200 and set(int(x['id']) for x in group)==set(range(200))
        assert [sum(x['kind']==k for x in group) for k in ['complete','duplicate','outside']]==[100,50,50]
        meta=report['results'][mode]
        for k,summary in meta['scores'].items():
            hit=reject=good=bad=0
            for x in group:
                p=float(x[k]) if x[k] else None
                assert p==pred[mode][int(x['id'])][k]
                if p is None:reject+=1;continue
                ok=x['kind']=='complete'
                hit+=int((p>=.5)==ok)
                good+=int(p>=.99 and ok);bad+=int(p>=.99 and not ok)
            assert [hit,reject,good,bad]==[summary[a] for a in ['correct','rejected','positive_good','positive_fault']]
            if k in ('one','whole'):
                gain=meta['intervals'][k+'-previous']['coverage_pp'][0]
                assert meta['gates'][k]==(hit>=180 and good>=80 and bad==0 and gain>0)
    c=js(d/'continuity_demo.json')
    for name,v in c['summary'].items():
        items=[q for q in c['cases'] if q['kind']==name];assert len(items)==20
        for k in ('direct','tags','station'):assert v[k]==sum(q[k] for q in items)
        assert v['refused']==sum(q['reason'] is not None for q in items)
    print('PASS: verified 200 kits across two layouts, eight policies, seals, and continuity checks.')

if __name__=='__main__':audit()
