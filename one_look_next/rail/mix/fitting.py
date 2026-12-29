import sys,gzip
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import reader
reader.R=HERE
from reader import *

def data(lo,hi):
    with gzip.open(R/'images.gz','rb') as f:
        f.seek(16+lo*784);x=np.frombuffer(f.read((hi-lo)*784),'u1').reshape(-1,28,28)
    with gzip.open(R/'labels.gz','rb') as f:
        f.seek(8+lo);y=np.frombuffer(f.read(hi-lo),'u1').astype(int)
    assert len(x)==len(y)==hi-lo
    return np.stack([cv.resize(a,(32,32),interpolation=cv.INTER_LINEAR) for a in x]).astype('f')/255.,y

def fit():
    import torch
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(2);torch.manual_seed(610)
    X,Y=data(0,6000);xc,yc=data(6000,8000)
    rng=np.random.default_rng(610);start=time.monotonic()
    features_=[features(clean(X))]+[features(overlay(X,rng)) for _ in range(8)]
    lr=LogisticRegression(max_iter=400).fit(np.vstack(features_),np.tile(Y,len(features_)))
    np.savez_compressed(R/'baselines.npz',w=lr.coef_,bias=lr.intercept_,bank=X,y=Y)
    net=build().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.00018)
    for e in range(20):
        net.train();crops=overlay(aug(X,rng) if e%2 else X,rng,.78)
        for part in np.array_split(rng.permutation(len(Y)),90):
            inp=torch.tensor(crops[part]).contiguous(memory_format=torch.channels_last)
            pred=net(inp).flatten(1)
            loss=torch.nn.functional.cross_entropy(pred,torch.tensor(Y[part]))
            opt.zero_grad();loss.backward();opt.step()
        sched.step()
        if e%4==0:print('epoch',e+1,'seconds',round(time.monotonic()-start,1),flush=True)
    net.eval();export(net)
    val=np.concatenate([clean(xc),overlay(xc,rng)])
    yy=np.tile(yc,2)
    methods=Readers().predict(val)
    with torch.inference_mode():
        orig=np.vstack([net(torch.from_numpy(r)).flatten(1).numpy() for r in np.array_split(val,64)])
    stats={'fit':len(Y),'calibration':len(yc),'params':sum(p.numel() for p in net.parameters()),
       'max_logit_difference':float(np.max(np.abs(orig-methods['cnn']))),
       'same_top':int((orig.argmax(1)==methods['cnn'].argmax(1)).sum()),'crops':len(yy)}
    for k,z in methods.items():
        stats[k]={}
        for key,sl in [('clear',slice(0,len(yc))),('masked',slice(len(yc),None))]:
            def cost(t):return (logsumexp(z[sl]/t,axis=1)-z[sl][np.arange(len(yc)),yc]/t).mean()
            temp=float(min(np.geomspace(.03,5,121),key=cost))
            stats[k][key]=dict(temp=temp,accuracy=float((z[sl].argmax(1)==yc).mean()))
    (R/'fit.json').write_text(json.dumps(stats,indent=1));print(stats,flush=True)
if __name__=='__main__':fit()
