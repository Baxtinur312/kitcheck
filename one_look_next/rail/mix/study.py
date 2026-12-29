from decision import *
from datetime import datetime,timezone
from scipy.stats import binomtest
import csv
def now():return datetime.now(timezone.utc).isoformat()
def sha(f):return hashlib.sha256((R/f).read_bytes()).hexdigest()
def write(f,d):
    with (R/f).open('x') as g:json.dump(d,g,allow_nan=False)
def read(f):return json.loads((R/f).read_text())
def hashes():return {f:sha(f) for f in ['PLAN.md','study.py','decision.py','fitting.py','../reader.py','fit.json','rail.onnx','baselines.npz','images.gz','labels.gz']}
def freeze():
    write('lock.json',dict(utc=now(),hashes=hashes(),seed=3312,n=2400))
def scene():
    assert hashes()==read('lock.json')['hashes']
    rng=np.random.default_rng(3312)
    x,y=data(8000,60000)
    pools=[list(rng.permutation(np.where(y==i)[0])) for i in range(10)]
    kinds=rng.permutation(np.repeat([0,1,2],[1200,600,600]))
    ids=[];idx=[]
    for kind in kinds:
        s=rng.permutation(10)
        labels=s[:4].copy();ids.append(sorted(labels))
        if kind==1:
            a,b=rng.choice(4,2,replace=False);labels[a]=labels[b]
        if kind==2:labels[rng.integers(4)]=s[rng.integers(4,10)]
        idx.append([pools[i].pop() for i in labels])
    idx=np.asarray(idx);assert len(np.unique(idx))==9600
    crops=x[idx.ravel()];partial=overlay(crops,rng)
    for f,d in [('masked.npz',dict(x=partial,ids=np.array(ids))),('clear.npz',dict(x=clean(crops))),
                  ('key.npz',dict(kind=kinds,idx=idx+8000,actual=y[idx]))]:
        with (R/f).open('xb') as g:np.savez_compressed(g,**d)
    write('inputs.json',dict(utc=now(),files={f:sha(f) for f in ['masked.npz','clear.npz','key.npz']}))
def check():
    assert hashes()==read('lock.json')['hashes']
    assert all(sha(f)==v for f,v in read('inputs.json')['files'].items())
def results(readers,x,view):
    params=calibration()
    return {k:v.reshape(-1,4,10).astype(float)/params[k][view]['temp'] for k,v in readers.predict(x).items()}
def blind():
    check();write('started.json',dict(utc=now()))
    readers=Readers()
    with np.load(R/'masked.npz') as z:
        ids=z['ids'];x=z['x'];masks=x[:,1].reshape(-1,4,32,32)
    raw=results(readers,x,'masked')
    actions={m:[acquisition(w,id4,mask) for w,id4,mask in zip(v,ids,masks)] for m,v in raw.items()}
    write('actions.json',dict(utc=now(),by_reader=actions))
    write('actions_seal.json',dict(utc=now(),sha=sha('actions.json')))
    print('Actions committed',flush=True)
    with np.load(R/'clear.npz') as z:clears=results(readers,z['x'],'clear')
    out={}
    for name,z in raw.items():
        out[name]=[[complete(a,id4)]+[update(a,id4,j,c[j]) for j in range(4)]
                   for a,id4,c in zip(z,ids,clears[name])]
    write('predictions.json',dict(utc=now(),probability_complete=out))
    write('seal.json',dict(utc=now(),sha=sha('predictions.json')))
def bootstrap(x,groups):
    rng=np.random.default_rng(741)
    strata=[x[groups==k] for k in range(3)];means=[]
    for i in range(200):
        means.append(sum(g[rng.integers(len(g),size=(100,len(g)))].sum(1) for g in strata)/len(x))
    return np.vstack(means)
def summarize(rows,kinds):
    names=['cnn','template','linear','passive','first','random','area','entropy','marginal']
    x=np.array([[r[a] for a in names] for r in rows])
    pts=x.mean(0);b=bootstrap(x,kinds)
    def cmp(cols):
        d=b[:,0]-b[:,cols].max(1)
        return dict(gain=float(pts[0]-pts[cols].max()),ci=np.percentile(d,[2.5,97.5]).tolist())
    classic=cmp([1,2]);passive=cmp([3]);selection=cmp([4,5,6,7,8])
    good=sum(r['advice'] for r in rows if not r['kind'])
    bad=sum(r['advice'] for r in rows if r['kind'])
    bound=binomtest(bad,1200,alternative='less').proportion_ci(.95).high
    return dict(counts=dict(zip(names,x.sum(0).tolist())),rate=float(pts[0]),accuracy_ci=np.percentile(b[:,0],[2.5,97.5]).tolist(),
        by_class={n:dict(zip(names,x[kinds==i].sum(0).tolist())) for i,n in enumerate(['complete','duplicate','outside'])},
        classic=classic,passive=passive,selection=selection,
        system=bool(pts[0]>=.9 and classic['gain']>=.05 and classic['ci'][0]>0 and passive['gain']>=.02 and passive['ci'][0]>0),
        selector=bool(selection['gain']>=.01 and selection['ci'][0]>0),
        advisory=bool(good>=960 and bound<.02),good_advice=good,bad_advice=bad,
        error_upper=float(bound),error_of_suggestions=bad/max(1,good+bad))
def score():
    check();assert read('seal.json')['sha']==sha('predictions.json') and read('actions_seal.json')['sha']==sha('actions.json')
    write('score_started.json',dict(utc=now()))
    actions=read('actions.json')['by_reader'];answers=read('predictions.json')['probability_complete']
    with np.load(R/'key.npz') as z:kinds=z['kind'];ix=z['idx'];actual=z['actual']
    with np.load(R/'masked.npz') as z:ids=z['ids']
    assert len(kinds)==2400 and ix.min()>=8000 and len(np.unique(ix))==9600
    assert np.array_equal((np.sort(actual,1)==ids).all(1),kinds==0)
    rows=[]
    for i,k in enumerate(kinds):
        r=dict(id=i,kind=int(k))
        for m in ['cnn','template','linear']:
            a=actions[m][i];p=answers[m][i];correct=[int((v>=.5)==(k==0)) for v in p]
            r[m]=correct[a['chosen']+1]
            if m=='cnn':
                r['passive']=correct[0];r['random']=sum(correct[1:])/4
                r['slot']=a['chosen']+1;r['probability']=p[r['slot']]
                r['advice']=int(r['probability']>=.99)
                for item in ['first','area','entropy','marginal']:r[item]=correct[1+a[item]]
        rows.append(r)
    with (R/'results.csv').open('x') as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=summarize(rows,kinds);write('outcome.json',result);print(json.dumps(result,indent=1))
if __name__=='__main__':{'freeze':freeze,'scene':scene,'blind':blind,'score':score}[sys.argv[1]]()
