import station_core as sc
from station_core import np,cv,task,ROOT,Refusal,roster
from scenes import SRC,population,create,photo
from datetime import datetime,timezone
from scipy.stats import beta
from collections import Counter
import hashlib, json, csv, sys
RUN=ROOT/'record'
KINDS=('complete','duplicate','outside')
LAYOUTS=('rail','heavy')
NAMES=('previous','first','one','entropy','whole','direct','one8','whole8')
FILES=['station_core.py','PLAN.md','scenes.py','paired.py','develop.py','fit_station.py','train.json',
       'calibration.json','station.onnx','cpu_qdq.onnx','graph.json','../one_look_next/rail/mix/robust/rail.onnx',
       '../one_look_next/rail/mix/robust/fit.json','../one_look_next/rail/mix/decision.py',
       '../one_look_next/rail/mix/fitting.py','../one_look_next/rail/reader.py']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def deps():return {k:sha(ROOT/k) for k in FILES}
def now():return datetime.now(timezone.utc).isoformat()
def write(name,**kw):
    with (RUN/(name+'.json')).open('x') as f:json.dump(dict(utc=now(),**kw),f,allow_nan=False)
def read(name):return json.loads((RUN/(name+'.json')).read_text())

def first(img,ids,reader,q):
    try:f=sc.first_view(img)
    except Refusal as e:return None,{'rejection':str(e)}
    z=reader.predict(f,range(4))
    o=reader.predict(f,range(4),old=True)
    u=q.predict(f,range(4))
    m=task.acquisition(z,roster(ids),f.vis)
    act=dict(previous=sc.choose(o,ids,f),one=m['chosen'],entropy=m['marginal'],one8=sc.choose(u,ids,f))
    return (f,z,o,u),act

def evaluate(s,ids,cache,actions,reader,q):
    expected=roster(ids)
    out={k:None for k in NAMES}
    reasons={}
    try:
        clear=sc.inspect(photo(s,[0,1,2,3]))
        sc.require(all(v is None for v in clear.edges),'Not fully visible')
        all_z=reader.predict(clear,range(4),True)
        out['direct']=task.complete(all_z,expected)
    except Refusal as e:
        clear=None;reasons['direct']=str(e)
    if cache is None:return out,dict(reasons,first=actions['rejection'])
    f,z,o,u=cache
    out['first']=task.complete(z,expected)
    if clear is not None:
        try:
            sc.continuity(f,clear,range(4))
            out['whole']=out['direct']
            out['whole8']=task.complete(q.predict(clear,range(4),True),expected)
        except Refusal as e:reasons['whole']=str(e)
    for j in set(actions.values()):
        methods=[k for k,i in actions.items() if i==j]
        try:
            after=sc.inspect(photo(s,[j]))
            sc.continuity(f,after,[j])
            for name in methods:
                new=(q if name=='one8' else reader).predict(after,[j],True,old=name=='previous')[0]
                base={'previous':o,'one8':u}.get(name,z)
                out[name]=task.update(base,expected,j,new)
        except Refusal as e:
            for k in methods:reasons[k]=str(e)
    return out,reasons

def metrics(records):
    labels=np.array([r['kind'] for r in records])
    good=labels=='complete';blocks=np.array([r['block'] for r in records])
    score=np.array([[r[k] if r[k] is not None else -1. for k in NAMES] for r in records])
    assert np.isfinite(score).all() and (score<=1).all() and ((score>=0)|(score==-1)).all()
    ok=((score>=.5)==good[:,None])&(score>=0)
    yes=score>=.99
    result={}
    for j,k in enumerate(NAMES):
        bad=int(yes[~good,j].sum())
        result[k]=dict(correct=int(ok[:,j].sum()),rejected=int((score[:,j]<0).sum()),
                       positive_good=int(yes[good,j].sum()),positive_fault=int(bad),
                       upper95=float(beta.ppf(.95,bad+1,int((~good).sum())-bad)) if bad<(~good).sum() else 1.,
                       by_kind=[int(ok[labels==c,j].sum()) for c in KINDS])
    rng=np.random.default_rng(9951);bs=[]
    for kind in KINDS:
        ix=np.unique(blocks[labels==kind])
        draws=rng.choice(ix,(10000,len(ix)),replace=True)
        totals=np.array([np.hstack((ok[blocks==i].sum(0),yes[blocks==i].sum(0)))
                        for i in range(int(blocks.max())+1)])
        bs.append(totals[draws].sum(1)/int((labels==kind).sum()))
    cov=bs[0][:,len(NAMES):];acc=(.5*bs[0]+.25*bs[1]+.25*bs[2])[:,:len(NAMES)]
    intervals={}
    for a,b in [('one','previous'),('whole','previous'),('whole','one'),('one','first'),('one','entropy'),('direct','whole')]:
        i,j=NAMES.index(a),NAMES.index(b)
        def ci(v):return np.round(np.percentile(100*(v[:,i]-v[:,j]),[2.5,97.5]),3).tolist()
        intervals[a+'-'+b]=dict(coverage_pp=ci(cov),accuracy_pp=ci(acc))
    gates={}
    for k in ('one','whole'):
        a=result[k];b=result[k+'8']
        gates[k]=bool(a['correct']>=.9*len(good) and a['positive_good']>=.8*sum(good) and
                      not a['positive_fault'] and intervals[k+'-previous']['coverage_pp'][0]>0)
        gates[k+'8']=bool(b['correct']>=a['correct']-2 and not np.any(yes[~good,NAMES.index(k+'8')]&~yes[~good,NAMES.index(k)])
                            and b['positive_good']>=a['positive_good']-3)
    gates['prefer_whole_at_equal_cost']=bool(result['whole']['positive_good']-result['one']['positive_good']>=10
                   and result['whole']['positive_fault']<=result['one']['positive_fault']
                   and intervals['whole-one']['coverage_pp'][0]>0)
    return dict(scores=result,intervals=intervals,gates=gates)

def data_hashes():
    files=sorted(SRC.glob('*.png'))
    assert len(files)==1000
    hashes={p.name:sha(p) for p in files}
    assert len({cv.imread(str(p),0).tobytes() for p in files})==1000
    return hashes

def run(dev):
    if not dev:
        RUN.mkdir(exist_ok=False)
        write('lock',files=deps(),source=data_hashes(),seed=864310)
    rows=population(712 if dev else 864310,dev=dev);reader=sc.Reader();q=sc.Reader(True)
    actions={};cache={}
    for layout in LAYOUTS:
        actions[layout]=[];cache[layout]=[]
        for row in rows:
            s=create(row,layout)
            half,act=first(photo(s),row[1],reader,q)
            actions[layout].append(act);cache[layout].append(half)
    if not dev:
        write('actions',choices=actions)
        write('actions_seal',actions=sha(RUN/'actions.json'))
        actions=read('actions')['choices']
    print('First-view choices complete',flush=True)
    scores={};notes={}
    for layout in LAYOUTS:
        scores[layout]=[];notes[layout]=[]
        for row,c,a in zip(rows,cache[layout],actions[layout]):
            output,reasons=evaluate(create(row,layout),row[1],c,a,reader,q)
            scores[layout].append(output);notes[layout].append(reasons)
        print(layout,'predictions complete',flush=True)
    if not dev:
        write('predictions',scores=scores,reasons=notes)
        write('prediction_seal',predictions=sha(RUN/'predictions.json'))
        assert deps()==read('lock')['files'] and data_hashes()==read('lock')['source']
        assert sha(RUN/'actions.json')==read('actions_seal')['actions']
        assert sha(RUN/'predictions.json')==read('prediction_seal')['predictions']
        write('score_started',cases=len(rows))
        scores=read('predictions')['scores']
    report={};combined=[]
    for layout in LAYOUTS:
        rec=[dict(layout=layout,id=i,kind=r[0],block=r[5],**s) for i,(s,r) in enumerate(zip(scores[layout],rows))]
        report[layout]=metrics(rec)
        combined.extend(rec)
        print(layout,{k:[v[t] for t in ['correct','rejected','positive_good','positive_fault']] for k,v in report[layout]['scores'].items()})
        print(report[layout]['gates'],flush=True)
    if not dev:
        with (RUN/'results.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(combined[0]));w.writeheader();w.writerows(combined)
        write('outcome',results=report,csv=sha(RUN/'results.csv'))

if __name__=='__main__':
    if sys.argv[1:]==['dev']:run(True)
    elif sys.argv[1:]==['fresh'] and not RUN.exists() and __debug__:run(False)
    else:raise SystemExit('Use dev only for development. A stored comparison must not be rerun.')
