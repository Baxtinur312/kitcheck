from reader import *
from datetime import datetime,timezone
from scipy.stats import binomtest
import csv
def now():return datetime.now(timezone.utc).isoformat()
def write(name,d):
    with (R/name).open('x') as f:json.dump(d,f,allow_nan=False)
def read(name):return json.loads((R/name).read_text())
def sha(name):return hashlib.sha256((R/name).read_bytes()).hexdigest()
def digest():return {p:sha(p) for p in ['reader.py','experiment.py','PROTOCOL.md','train.Z','baselines.npz','rail.onnx','fit.json']}
def freeze():
    assert not (R/'cv.Z').exists()
    write('lock.json',dict(utc=now(),hashes=digest(),source='optdigits-orig.cv.Z',seed=941))

def prepare():
    assert read('lock.json')['hashes']==digest()
    x,y=load_uci('cv.Z');assert len(y)==946
    idx,rng=kits(y,941)
    seq=y[idx];roster=np.sort(seq,axis=1)
    masked=overlay(x[idx.ravel()],rng)
    for k,d in [('partial.npz',dict(crops=masked,roster=roster)),('clear.npz',dict(crops=clean(x[idx.ravel()]))),
                ('truth.npz',dict(seq=seq,idx=idx))]:
        with (R/k).open('xb') as f:np.savez_compressed(f,**d)
    write('input.json',dict(utc=now(),hashes={p:sha(p) for p in ['cv.Z','partial.npz','clear.npz','truth.npz']},kits=len(idx)))
def check():
    assert read('lock.json')['hashes']==digest()
    assert all(sha(p)==s for p,s in read('input.json')['hashes'].items())
def get(reader,x):
    temps=read('fit.json')
    return {k:(v.astype(float)/temps[k]['temp']).reshape(-1,4,10) for k,v in reader.predict(x).items()}
def predict():
    check();write('started.json',dict(utc=now()))
    readers=Readers()
    with np.load(R/'partial.npz') as z:
        ids=z['roster'];logits=get(readers,z['crops'])
    actions={m:[act(v,id4) for v,id4 in zip(z,ids)] for m,z in logits.items()}
    write('actions.json',dict(utc=now(),actions=actions))
    write('action_seal.json',dict(utc=now(),hash=sha('actions.json')))
    with np.load(R/'clear.npz') as z:clear=get(readers,z['crops'])
    rows=[]
    for i,id4 in enumerate(ids):
        r=dict(roster=id4.tolist())
        for m,z in logits.items():
            r[m]=dict(before=decide(z[i],id4),after=[decide(z[i],id4,j,clear[m][i,j]) for j in range(4)])
        rows.append(r)
    write('predictions.json',dict(utc=now(),rows=rows))
    write('seal.json',dict(utc=now(),hash=sha('predictions.json')))

def score():
    check()
    assert sha('actions.json')==read('action_seal.json')['hash']
    assert sha('predictions.json')==read('seal.json')['hash']
    write('score_started.json',dict(utc=now()))
    cases=read('predictions.json')['rows'];actions=read('actions.json')['actions']
    with np.load(R/'truth.npz') as z:
        truth=z['seq'].tolist();ix=z['idx']
    assert len(truth)==len(cases)==len(actions['cnn']) and len(np.unique(ix))==ix.size
    rows=[]
    for i,(case,t) in enumerate(zip(cases,truth)):
        assert case['roster']==sorted(t) and len(set(t))==4
        row={'kit':i,'expected_order':''.join(map(str,t))}
        for m in ['cnn','template','linear']:
            a=actions[m][i];data=case[m]
            answers=[int(v['order']==t) for v in data['after']]
            row[m]=answers[a['chosen']]
            row[m+'_before']=int(data['before']['order']==t)
            if m=='cnn':
                row['random']=sum(answers)/4
                for name in ['first','entropy','marginal']:row[name]=answers[a[name]]
                row['advice']=int(data['after'][a['chosen']]['advice'])
                row['slot']=a['chosen']+1
                row['order']=''.join(map(str,data['after'][a['chosen']]['order']))
        rows.append(row)
    names=['cnn','template','linear','cnn_before','first','random','entropy','marginal','template_before','linear_before']
    x=np.array([[r[k] for k in names] for r in rows])
    pts=x.mean(0);n=len(rows)
    b=x[np.random.default_rng(6701).integers(n,size=(20000,n))].mean(1)
    def cmp(cols):
        d=b[:,0]-b[:,cols].max(1)
        return dict(gain=float(pts[0]-pts[cols].max()),ci=np.percentile(d,[2.5,97.5]).tolist())
    classic=cmp([1,2]);passive=cmp([3]);selection=cmp([4,5,6,7])
    s=dict(n=n,unused=946-n*4,totals=dict(zip(names,x.sum(0).tolist())),
      accuracy=float(pts[0]),accuracy_ci=list(binomtest(int(x[:,0].sum()),n).proportion_ci()),
      classic=classic,passive=passive,selection=selection,
      system_gate=bool(pts[0]>=.85 and classic['gain']>=.10 and classic['ci'][0]>0 and passive['ci'][0]>0),
      query_gate=bool(selection['gain']>=.03 and selection['ci'][0]>0),
      advised=sum(r['advice'] for r in rows),wrong_advice=sum(r['advice']*(1-r['cnn']) for r in rows))
    write('outcome.json',s)
    with (R/'results.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(s,indent=1))
if __name__=='__main__':{'freeze':freeze,'prepare':prepare,'predict':predict,'score':score}[sys.argv[1]]()
