import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"
import argparse
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from learn import perms, assign, costs, verified, games, load, rules

TIGHT_GAIN = 8.0


def terms(g):
    p = perms(g.n)
    x = g.x
    d,cam,_,sw,sh,_,color,tint,dy = np.moveaxis(x[..., :9], -1, 0)
    near,tight,core = (x[...,i] for i in (10,12,14))
    diff = abs(g.looks[:-1,:,None,:27]-g.looks[1:,None,:,:27]).reshape(*d.shape,3,3,3)/255
    bottom = diff[...,1:,:,:].mean((-1,-2,-3))
    shape = sw+sh
    stationary = np.exp(-6*cam)
    fit = np.stack([
        near, tight*2, core, x[...,17], x[...,20], x[...,22]*2,
        np.sqrt(tight), np.sqrt(x[...,22]), np.exp(-3*x[...,15]),
        np.exp(-3*x[...,13]), np.exp(-3*shape),
        np.exp(-6*color), np.exp(-6*tint), np.exp(-6*bottom),
        np.exp(-6*d), stationary, np.exp(-2*dy), np.minimum(1.,cam),
        np.exp(-3*shape-6*color), np.sqrt(tight)*np.exp(-4*shape),
        stationary*(1-np.exp(-3*shape)), stationary*(1-np.exp(-6*color)),
        tight/(near+.08), np.exp(-4*cam)*np.exp(-6*color),
        np.exp(-3*x[...,25]),
    ],axis=-1)
    emission=np.einsum("tijc,pij->tpc",fit,p,optimize=True)
    pos=g.pos-g.pos.mean(1,keepdims=True)
    scale=np.maximum(15,np.std(pos[:,:,0],axis=1).mean())
    v=(pos[1:,None,:,:]-pos[:-1,:,None,:])/scale
    u=v[:-1,:,:,None,:]
    w=v[1:,None,:,:,:]
    a=np.linalg.norm(u,axis=-1)
    b=np.linalg.norm(w,axis=-1)
    cosine=(u*w).sum(-1)/np.maximum(.01,a*b)
    accel=np.linalg.norm(w-u,axis=-1)
    app=abs(g.looks[:-2,:,None,:]-g.looks[2:,None,:,:]).mean(-1)/255
    temporal=np.stack([
        cosine*np.minimum(1,np.minimum(a,b)*3), np.exp(-2*accel),
        np.exp(-2*a-2*b), np.minimum(1,accel),
        np.exp(-5*(a+b))*cosine, np.exp(-np.abs(a-b)*3),
        np.broadcast_to(np.exp(-6*app[:,:,None,:]),accel.shape),
    ],axis=-1)
    joint=np.einsum("tijkc,pij,qjk->tpqc",temporal,p,p,optimize=True)
    return emission,joint


def design(g,labels,phi):
    e,j=phi
    y=verified(g,labels)
    order=np.einsum("tij,pij->tp",y,perms(g.n)).argmax(1)
    ix=np.arange(len(y))
    ctx=np.zeros((*e.shape[:2],j.shape[-1]))
    ctx[1:]+=j[ix[:-1],order[:-1],:]
    ctx[:-1]+=j[ix[:-1],:,order[1:]]
    all_terms=np.concatenate([e,ctx],axis=-1)
    wrong=(assign(costs(g.x)["two_way_soft"])!=y).any((1,2))
    return all_terms-all_terms[ix,order][:,None],wrong


def fit(gs,labels,kind="ordinary",reg=1.,cache=None):
    if kind not in ("ordinary","errors","sham"):
        raise ValueError("unknown training mode")
    rng=np.random.default_rng(101)
    stacked=defaultdict(list)
    for g in gs:
        diff,miss=cache[g.key] if cache is not None else design(g,labels,terms(g))
        if kind=="sham": miss=rng.permutation(miss)
        weights=np.ones(len(miss)) if kind=="ordinary" else 1.+3.*miss
        stacked[g.n].append((diff,weights))
    blocks=[tuple(np.concatenate(group) for group in zip(*rows)) for rows in stacked.values()]
    norm=sum(len(w) for _,w in blocks)/sum(w.sum() for _,w in blocks)
    def loss(theta):
        val=.5*reg*(theta@theta)
        grad=reg*theta
        for diff,w in blocks:
            score=diff@theta
            z=logsumexp(score,axis=1)
            val+=norm*w@z
            grad+=np.einsum("tp,tpc->c",np.exp(score-z[:,None])*(norm*w[:,None]),diff)
        return val,grad
    opt=minimize(loss,np.zeros(blocks[0][0].shape[-1]),method="L-BFGS-B",jac=True,
                 options={"ftol":1e-10,"maxiter":300})
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x


def path_scores(g,theta,phi=None):
    e,j=terms(g) if phi is None else phi
    p=perms(g.n)
    prior=np.einsum("tij,pij->tp",g.x[...,12],p)
    return e@theta[:e.shape[-1]]+TIGHT_GAIN*prior,j@theta[e.shape[-1]:]


def posterior(g,theta,phi=None):
    p=perms(g.n)
    logits,interaction=path_scores(g,theta,phi)
    mass=softmax(logits[0])[:,None]*p[:,g.initial,:]
    for t in range(1,len(logits)):
        scores=logits[t][None,:]+interaction[t-1]
        incoming=np.exp(scores-scores.max()).T@mass
        mass=np.einsum("pi,pij->pj",incoming,p)
        mass/=mass.sum()
    return mass.sum(0)


def train(gs,labels,reg=1.):
    cache={g.key:design(g,labels,terms(g)) for g in gs}
    return {k:fit(gs,labels,k,reg,cache) for k in ("ordinary","errors","sham")}


def predict(g,models):
    phi=terms(g)
    return {k:int(posterior(g,w,phi).argmax()) for k,w in models.items()}


def development(partial=False,reg=1.):
    gs=games("train",partial)
    labels=load("train","labels")
    print("Training games:",len(gs),"intervals:",sum(len(g.x) for g in gs))
    predictions={g.key:rules(g) for g in gs}
    for fold in range(5):
        group=[g for i,g in enumerate(gs) if i%5!=fold]
        models=train(group,labels,reg)
        for i,g in enumerate(gs):
            if i%5==fold:
                predictions[g.key].update(predict(g,models))
    for name in ("motion","appearance","two_way_soft","tight_flow","hybrid",
                 "hybrid_posterior","ordinary","errors","sham"):
        score=sum(r[name]==labels[key]["end"] for key,r in predictions.items())
        print(name,f"{score}/{len(gs)}")
    return predictions


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    development(args.partial)
