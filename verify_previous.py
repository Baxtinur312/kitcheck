import csv,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def j(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def verify():
    base=root/'one_look_next';rail=base/'rail';mix=rail/'mix'
    for d in [base,rail,mix]:
        for p,h in j(d/'lock.json')['hashes'].items():
            f=d/p
            if not f.exists() or f.suffix in ('.py','.md'):continue
            assert sha(f)==h,f
        if d==base:
            assert sha(d/'predictions.json')==j(d/'prediction_seal.json')['sha256']
            continue
        seal='hash' if d==rail else 'sha'
        for name,fp in [('actions','action_seal' if d==rail else 'actions_seal'),('predictions','seal')]:
            assert sha(d/(name+'.json'))==j(d/(fp+'.json'))[seal]
        assert j(d/'actions.json')['utc']<j(d/'predictions.json')['utc']<j(d/'score_started.json')['utc']
    data=rows(mix/'results.csv')
    assert len(data)==2400 and len({q['id'] for q in data})==2400
    result=j(mix/'outcome.json')
    for c,v in result['counts'].items():assert sum(float(q[c]) for q in data)==v
    for i,label in enumerate(['complete','duplicate','outside']):
        for c,v in result['by_class'][label].items():
            assert sum(float(q[c]) for q in data if int(q['kind'])==i)==v
    assert sum(int(q['advice']) for q in data if q['kind']=='0')==result['good_advice']==978
    assert sum(int(q['advice']) for q in data if q['kind']!='0')==result['bad_advice']==0
    old=rows(base/'results.csv');assert len(old)==54
    for c,v in j(base/'outcome.json')['counts'].items():assert sum(q[c]==q['end'] for q in old)==v
    ceiling=rows(rail/'results.csv');assert len(ceiling)==236
    for c,v in j(rail/'outcome.json')['totals'].items():assert sum(float(q[c]) for q in ceiling)==v
    print('PASS: verified artifact seals and counts for 54, 236, and 2,400 cases.')
if __name__=='__main__':verify()
