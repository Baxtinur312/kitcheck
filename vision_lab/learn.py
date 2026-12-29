import itertools, functools, os, time, json, argparse
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize
from episodes import ROOT,load

@functools.lru_cache(None)
def perms(n):
    return np.eye(n)[np.asarray(list(itertools.permutations(range(n))))]

@dataclass
class Game:
    key:str
    initial:int
    x:np.ndarray
    looks:np.ndarray
    pos:np.ndarray
    @property
    def n(self): return self.x.shape[1]

def games(split,partial=False):
    obs=load(split,"obs"); out=[]
    for k in (ROOT/split/"ids.txt").read_text().splitlines():
        p=ROOT/split/"features"/(k+".npz")
        if partial and not p.exists(): continue
        b=np.asarray(obs[k]["boxes"]); c=(b[:,:,:2]+b[:,:,2:])*.5*[480,270]
        with np.load(p) as z:
            out.append(Game(k,obs[k]["initial"],z["x"].astype(float),z["looks"].astype(float),c))
    return out

def costs(x):
    return dict(motion=-x[:,:,:,5], camera=-x[:,:,:,1],
        shape=-x[:,:,:,3]-x[:,:,:,4], appearance=-x[:,:,:,6],
        prob_motion=-1.8*x[:,:,:,1]-3*(x[:,:,:,3]+x[:,:,:,4]),
        forward_votes=x[:,:,:,39], reverse_votes=x[:,:,:,49],
        two_way_votes=x[:,:,:,9],median_flow=-x[:,:,:,13],
        two_way_soft=x[:,:,:,10], quality_flow=x[:,:,:,11],
        tight_flow=x[:,:,:,12], core_flow=x[:,:,:,14], lower_flow=x[:,:,:,19],
        consensus=x[:,:,:,10]+x[:,:,:,11]+x[:,:,:,19],
        hybrid=3*x[:,:,:,10]+2*x[:,:,:,17]-.25*x[:,:,:,13]
                 -1.5*(x[:,:,:,3]+x[:,:,:,4])-5*x[:,:,:,6])

def assign(score,temp=0.0):
    p=perms(score.shape[-1])
    scores=score.reshape(len(score),-1) @ p.reshape(len(p),-1).T
    if not temp:return p[scores.argmax(axis=1)]
    return (softmax(scores/temp,axis=1)@p.reshape(len(p),-1)).reshape(score.shape)

def follow(g,m):
    posterior=np.eye(g.n)[g.initial]
    for mm in m: posterior=posterior@mm
    return posterior

def rules(g):
    r={"rank":g.initial, "last":int(np.linalg.norm(g.pos[-1]-g.pos[0,g.initial],axis=1).argmin()),
       "start_color":int(np.abs(g.looks[-1]-g.looks[0,g.initial]).mean(-1).argmin())}
    for key,cost in costs(g.x).items():
        m=assign(cost,1.0 if key=="prob_motion" else 0.)
        r[key]=int(follow(g,m).argmax())
        if key in ("hybrid","consensus","quality_flow"):
            r[key+"_posterior"]=int(follow(g,assign(cost,.35 if key!="quality_flow" else .08)).argmax())
    return r

def engineered(x):
    core=x[:,:,:,:39].copy()
    core[:,:,:,:2]=np.log1p(core[:,:,:,:2])
    core[:,:,:,3:5]=np.log1p(core[:,:,:,3:5]*3)
    core[:,:,:,5]=np.log1p(core[:,:,:,5]/50.)
    core[:,:,:,6:8]=np.log1p(core[:,:,:,6:8]*10.)
    core[:,:,:,8]=np.log1p(core[:,:,:,8])
    core[:,:,:,[13,15,18,23,25,28,33,35,38]]=np.log1p(core[:,:,:,[13,15,18,23,25,28,33,35,38]])
    return core

def verified(g,labels):
    truth=np.eye(g.n)[labels[g.key]["links"]]
    assert follow(g,truth).argmax()==labels[g.key]["end"]
    return truth

def make_batch(gs,labels,kind):
    store=defaultdict(list)
    rng=np.random.default_rng(101)
    for g in gs:
        n=g.n; p=perms(n); truth=verified(g,labels)
        phi=engineered(g.x)
        diff=np.einsum("tijk,taij->tak",phi,p[None]-truth[:,None],optimize=True)
        base=assign(costs(g.x)["two_way_soft"])
        missed=(base!=truth).any(axis=(1,2))
        if kind=="sham": missed=rng.permutation(missed)
        weight=np.ones(len(truth)) if kind=="ordinary" else 1.+3.*missed
        store[n].append((diff,weight))
    stack=[tuple(np.concatenate(o,axis=0) for o in zip(*values)) for values in store.values()]
    norm=sum(len(w) for _,w in stack)/sum(w.sum() for _,w in stack)
    return [(d,w*norm) for d,w in stack]

def fit(gs,labels,kind="ordinary",reg=1.):
    groups=make_batch(gs,labels,kind)
    def obj(theta):
        loss=.5*reg*(theta@theta); grad=reg*theta
        for d,w in groups:
            s=d@theta; l=logsumexp(s,axis=1)
            prob=np.exp(s-l[:,None])*w[:,None]
            loss+=w@l; grad+=np.einsum("ta,tak->k",prob,d)
        return loss,grad
    opt=minimize(obj,np.zeros(groups[0][0].shape[-1]),method="L-BFGS-B",jac=True,
                 options={"maxiter":300,"ftol":1e-10})
    if not opt.success: raise RuntimeError(opt.message)
    return opt.x

def predict(g,models):
    pred=rules(g)
    for kind,theta in models.items():
        score=engineered(g.x)@theta
        for opt,temp in [("",1.),("_hard",0.)]:
            pred[kind+opt]=int(follow(g,assign(score,temp)).argmax())
    return pred

def train(gs,labels):
    return {kind:fit(gs,labels,kind) for kind in ["ordinary","errors","sham"]}

def development(partial=False):
    labels=load("train","labels"); gs=games("train",partial); results={}
    print(f"Train: {len(gs)} games. Five folds by SHA-256 ordering.",flush=True)
    for fold in range(5):
        learn=[g for j,g in enumerate(gs) if j%5!=fold]
        val=[g for j,g in enumerate(gs) if j%5==fold]
        models=train(learn,labels)
        for g in val: results[g.key]=predict(g,models)
    table={m:sum(r[m]==labels[k]["end"] for k,r in results.items()) for m in next(iter(results.values()))}
    for m,s in sorted(table.items(),key=lambda kv:-kv[1]):print(m,s,"%.1f"%(s*100/len(gs)))
    if not partial:
        (ROOT/"development.json").write_text(json.dumps(results,indent=1)+"\n")
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true")
    development(p.parse_args().partial)
