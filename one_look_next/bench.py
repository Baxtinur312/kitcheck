from track import *

def full_mass(g,theta):
    states=learn.perms(g.n).argmax(-1)
    index={tuple(s):i for i,s in enumerate(states)}
    idx=np.array([[index[tuple(j[i])] for i in states] for j in states])
    logits,inter=alternative.path_scores(g,theta)
    mass=np.diag(alternative.softmax(logits[0]))
    for t,q in enumerate(inter,1):
        z=logits[t][None]+q
        moved=np.exp(z-z.max()).T@mass
        mass[np.arange(len(states))[:,None],idx]=moved
        mass/=mass.sum()
    probs=mass.sum(0)
    marg=np.bincount(states[:,g.initial],probs,minlength=g.n)
    assert np.allclose(marg,alternative.posterior(g,theta),rtol=1e-6,atol=1e-7)
    return states.argsort(axis=1),probs

def plan(states,probs):
    n=states.shape[1]; choice=np.empty((n,n),int); value=[];conf=np.zeros((n,n));prior=np.zeros((n,n))
    for rank in range(n):
        for identity in range(n):
            mask=states[:,rank]==identity
            masked=np.where(mask,probs,-1.)
            k=int(masked.argmax())
            choice[rank,identity]=k
            prior[rank,identity]=probs[mask].sum()
            conf[rank,identity]=probs[k]/max(1e-30,prior[rank,identity])
        value.append(probs[choice[rank]].sum())
    return int(np.argmax(value)),choice,conf,prior,np.asarray(value)

def evaluate(states,probs,initial,links):
    n=states.shape[1]
    r,choice,conf,prior,value=plan(states,probs)
    target=int(prior[:,initial].argmax())
    truth=np.arange(n)
    for ell in links:truth=truth[np.argsort(ell)]
    correct=(states==truth).all(-1).astype(int)
    score=correct[choice[np.arange(n),truth]]
    p=float(conf[r,truth[r]])
    return dict(n=n,passive=int(correct[probs.argmax()]),uniform=float(score.mean()),left=int(score[0]),
        target=int(score[target]),active=int(score[r]),asked=r,expected=value.tolist(),
        advised=int(p>=.95 and prior[r,truth[r]]>=.02),confidence=p,truth=truth.tolist(),
        probabilities=probs.tolist(),outcomes=score.tolist())

def summarize(rows,kind='all'):
    if not rows:return {}
    k=['active','passive','uniform','target','left']
    x=np.array([[r[a] for a in k] for r in rows])
    y=x.mean(0)
    b=x[np.random.default_rng(193).integers(len(x),size=(20000,len(x)))].mean(1)
    ci=np.percentile(b[:,0]-b[:,2:].max(1),[2.5,97.5]);gap=y[0]-max(y[2:])
    return dict(group=kind,n=len(x),**dict(zip(k,y)),delta=float(gap),ci=ci.tolist(),
        advised=sum(r['advised'] for r in rows),wrong_advised=sum(r['advised']*(1-r['active']) for r in rows),
        final_localized=sum(r['localized'] for r in rows),signal=bool(y[0]>=.75 and gap>=.05 and ci[0]>0))

def develop():
    gs=learn.games('train');labels=learn.load('train','labels')
    assert [g.key for g in gs]==ids()
    train_rows=json.loads((ROOT/'development_old_0.json').read_text())
    out={}
    for fold in range(3):
        theta=alternative.fit([g for i,g in enumerate(gs) if i%3!=fold],labels)
        for i,key in enumerate(ids()):
            if i%3!=fold:continue
            with np.load(ROOT/'dev'/(key+'.npz')) as rec:
                frames=rec['frames'];j=int(rec['initial'])
                b=np.asarray(train_rows[key]['boxes'],'f')
                gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in frames]
                g=feature_game(frames,gray,b,j,np.arange(0,len(frames),10))
                states,probs=full_mass(g,theta)
                r=evaluate(states,probs,j,rec['links'])
                gt=rec['ref'][-1]*S
                diff=.5*((b[-1,:,:2]+b[-1,:,2:])-(gt[:,:2]+gt[:,2:]))
                r['localized']=int((np.linalg.norm(diff/(gt[:,2:]-gt[:,:2]),axis=-1)<=.4).all())
                assert r['truth'][int(rec['end'])]==j
                out[key]=r
    rows=list(out.values())
    report=[summarize(rows)]+[summarize([r for r in rows if r['n']==i],str(i)) for i in [3,4]]
    print(json.dumps(report,indent=2))
    (ROOT/'bench_development.json').write_text(json.dumps(dict(report=report,rows=out),indent=1))
if __name__=='__main__':develop()
