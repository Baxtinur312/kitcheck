from track import *
import rival,datetime,hashlib,csv
from scipy.stats import binomtest
CONTROLS=['rank','template','flow','rival']
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    with (ROOT/p).open('x') as f:json.dump(data,f,indent=1,allow_nan=False)
def read(p):return json.loads((ROOT/p).read_text())
def cohort():return (ROOT/'valid_ids.txt').read_text().splitlines()
def hashes():
    return {p:sha(ROOT/p) for p in ['trial.py','PLAN.md','LOCK.md','prepare.py','centers.py','track.py','rival.py',
       'detector.onnx','valid_ids.txt','train_ids.txt','../vision_lab/train/ids.txt','../vision_lab/valid/ids.txt',
       '../vision_lab/learn.py','../vision_lab/alternative.py','../vision_lab/episodes.py','../vision_lab/pixels.py',
       '../vision_lab/fitted.json']}

def freeze(method,tune):
    ks=cohort()
    old=(OLD/'valid'/'ids.txt').read_text().splitlines()
    train=(ROOT/'train_ids.txt').read_text().splitlines()
    allkeys=ks+old+train+ids()
    assert len(ks)==54 and len(set(allkeys))==len(allkeys)
    assert method in ['dense','auto'] and tune in [0,1,2,3,4]
    fresh={k:sha(ROOT/'fresh'/(k+'.npz')) for k in ks}
    save('lock.json',dict(time=stamp(),method=method,tune=tune,cohort=ks,controls=CONTROLS,hashes=hashes(),inputs=fresh))

def predict():
    f=read('lock.json');assert f['hashes']==hashes()
    assert not (ROOT/'score_started.json').exists()
    save('prediction_started.json',dict(time=stamp(),lock=sha(ROOT/'lock.json')))
    preds={};tic=time.perf_counter()
    for i,k in enumerate(f['cohort']):
        path=ROOT/'fresh'/(k+'.npz')
        assert sha(path)==f['inputs'][k]
        with np.load(path) as z:
            assert set(z.files)=={'frames','boxes','initial'}
            frames,box,initial=z['frames'],z['boxes'],int(z['initial'])
        assert len(box)==2
        r=infer(frames,box,initial,tune=f['tune'])
        r['rival']=int(rival.predict(frames,box,initial))
        assert all(r[c] in [0,1] for c in CONTROLS+['auto','dense'])
        r['advisory']=int(r['auto']==r['dense'] and max(r['post'])>=.95 and r['low']>=.45)
        preds[k]=r
        if i%10==9:print('blind decisions',i+1,flush=True)
    assert f['hashes']==hashes() and list(preds)==f['cohort']
    save('predictions.json',dict(time=stamp(),elapsed=time.perf_counter()-tic,rows=preds))
    save('prediction_seal.json',dict(time=stamp(),sha256=sha(ROOT/'predictions.json')))

def exact(a,b):
    w=int(((a==1)&(b==0)).sum());l=int(((a==0)&(b==1)).sum())
    return dict(wins=w,losses=l,p=binomtest(w,w+l).pvalue if w+l else 1.)

def summarize(rows,method):
    names=CONTROLS+['dense','auto','matched','assist'];i=names.index(method)
    x=np.array([[r[c]==r['end'] for c in names] for r in rows],int)
    n=len(x);counts=x.sum(0)
    best=int(counts[:4].argmax())
    rng=np.random.default_rng(8301)
    b=x[rng.integers(n,size=(20000,n))].mean(1)
    ci=np.percentile(b[:,i]-b[:,:4].max(1),[2.5,97.5])
    acc=binomtest(int(counts[i]),n).proportion_ci()
    y=np.array([r['moving'] for r in rows])
    changed=np.array([r['end']!=r['rank'] for r in rows])
    advised=np.array([r['advisory'] for r in rows],bool)
    subsets={}
    for key,mask in [('fixed',y==0),('moving',y==1),('changed',changed),('same',~changed),('advised',advised)]:
        sub=x[mask].sum(0)
        subsets[key]=dict(n=int(mask.sum()),counts=dict(zip(names,sub.tolist())),lead=int(sub[i]-max(sub[:4])))
    delta=float((counts[i]-counts[best])/n)
    decision=bool(counts[i]/n>=.75 and delta>=.10 and ci[0]>0 and min(subsets[c]['lead'] for c in ['fixed','moving'])>0)
    return dict(n=n,primary=method,counts=dict(zip(names,counts.tolist())),strongest=names[best],
        gain=delta,gain_ci=ci.tolist(),exact_accuracy_ci=list(acc),passed=decision,
        exact_vs_controls={s:exact(x[:,i],x[:,j]) for j,s in enumerate(CONTROLS)},
        assist_minus_matched=float((counts[-1]-counts[-2])/n),
        paired_assist_vs_matched=exact(x[:,-1],x[:,-2]),
        assist_gain_ci=np.percentile(b[:,-1]-b[:,-2],[2.5,97.5]).tolist(),subsets=subsets,
        sums={k:sum(r[k] for r in rows) for k in ['steps','bad','survives','flips','hits','total','neural_s','frames','missing']})

def score():
    f=read('lock.json');assert f['hashes']==hashes()
    seal=read('prediction_seal.json');assert sha(ROOT/'predictions.json')==seal['sha256']
    pred=read('predictions.json')['rows']
    assert list(pred)==f['cohort']
    save('score_started.json',dict(time=stamp(),seal=seal))
    obs=read('valid_obs.json');labels=read('valid_labels.json')
    rows=[]
    for key,r in pred.items():
        o=obs[key];label=labels[key];initial=o['initial']
        ticks=(np.array(o['ticks'])-o['ticks'][0])//3
        assert np.all(ticks%10==0) and ticks[-1]==r['frames']-1 and o['ticks'][-1]<label['cut']
        frames=np.load(ROOT/'fresh'/(key+'.npz'))['frames']
        d=diagnostic(r,o['boxes'],ticks,initial,label['links'])
        assist=reference(frames,o['boxes'],ticks,initial)
        missing=len(r['boxes'])-len(ticks)
        matched=r['auto']
        if missing:
            gray=[cv.cvtColor(frame,cv.COLOR_BGR2GRAY) for frame in frames]
            matched=chain(frames,gray,np.array(r['boxes'],'f')[ticks//10],initial,ticks)[0]
        row=dict(key=key,end=label['end'],moving=int(label['moving']),assist=assist,matched=matched,missing=missing,**d)
        row.update({k:r[k] for k in CONTROLS+['dense','auto','advisory','neural_s','frames']});rows.append(row)
    out=summarize(rows,f['method'])
    with (ROOT/'results.csv').open('x') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save('outcome.json',out)
    print(json.dumps(out,indent=1))

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='predict':predict()
    elif sys.argv[1]=='score':score()
