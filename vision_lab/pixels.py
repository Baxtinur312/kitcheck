from pathlib import Path
import cv2 as cv
import numpy as np
import time, argparse, concurrent.futures, os
from episodes import ROOT, MEDIA, load

W,H=480,270
cv.setNumThreads(1)
def clip(split,k):
    return (MEDIA if split=="train" else MEDIA/"validation")/(k+".mp4")
xy=np.linspace(.10,.90,8)
grid=np.stack(np.meshgrid(xy,xy),axis=-1).reshape(-1,2).astype("f")

def flow(frames,A,B):
    n=len(A); size=A[:,2:]-A[:,:2]
    src=A[:,None,:2]+grid[None]*size[:,None]
    p=src.copy().reshape(-1,2); good=np.ones(len(p),bool); error=np.zeros(len(p))
    for a,b in zip(frames,frames[1:]):
        q,s,e=cv.calcOpticalFlowPyrLK(a,b,p,None,winSize=(19,19),maxLevel=3,
                      criteria=(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,12,.03))
        ok=s[:,0].astype(bool) & np.isfinite(q).all(axis=1)
        good &= ok; error+=np.where(ok,e[:,0],50)
        p=np.where(ok[:,None],q,p)
    p=p.reshape(src.shape)
    good=good.reshape(n,-1)
    trust=good*np.exp(-np.minimum(50.,error.reshape(n,-1)/(len(frames)-1))/7)
    dst=B[:,None,:2]+grid[None]*(B[:,None,2:]-B[:,None,:2])
    sc=np.maximum(6.,(size[:,None,:]+(B[:,2:]-B[:,:2])[None])/2)
    dist=(p[:,None]-dst[None])/sc[:,:,None]
    d2=(dist**2).sum(-1)
    in_box=np.abs((p[:,None]-(B[:,:2]+B[:,2:])[None,:,None,:]/2)/
                  np.maximum(2.,(B[:,2:]-B[:,:2]))[None,:,None,:]).max(-1)<.52
    med=np.sqrt(np.sum((np.median(dist,axis=2))**2,-1))
    wt=trust[:,None,:]; near=np.exp(-d2*5)
    tight=np.exp(-d2*20); mid=((grid-.5)**2).sum(-1)<.14
    return np.stack([(good[:,None]&in_box).mean(-1),(near*good[:,None]).mean(-1),
       (wt*near).mean(-1),(wt*tight).mean(-1),np.minimum(med,4),
       (near[:,:,mid]*wt[:,:,mid]).mean(-1), np.quantile(np.sqrt(d2),.2,axis=-1).clip(0,4),
       (in_box*wt).mean(-1), (wt*near).sum(-1)/(.1+wt.sum(-1)),
       (np.sqrt(d2)*wt).sum(-1)/(.1+wt.sum(-1))],axis=2)

def looks(im,box):
    out=[]
    for x,y,u,v in np.rint(box).astype(int):
        patch=cv.resize(im[y:max(y+1,v),x:max(x+1,u)],(16,16),interpolation=cv.INTER_AREA)
        crop=patch[2:-2,2:-2]
        out.append(np.r_[cv.resize(crop,(3,3),interpolation=cv.INTER_AREA).ravel(),
                         np.percentile(crop,[15,50,85],axis=(0,1)).ravel()])
    return np.array(out)

def edges(frames,A,B,L,R):
    fw=flow(frames,A,B); bw=flow(frames[::-1],B,A).transpose(1,0,2)
    sa=A[:,2:]-A[:,:2]; sb=B[:,2:]-B[:,:2]
    ca=A[:,:2]+sa*.5; cb=B[:,:2]+sb*.5; scale=np.maximum(6,(sa[:,None]+sb[None])*.5)
    delta=cb[None]-ca[:,None]; shift=delta.mean(axis=(0,1))
    d=np.linalg.norm(delta/scale,axis=-1); cam=np.linalg.norm((delta-shift)/scale,axis=-1)
    shape=np.abs(np.log(np.maximum(2,sa[:,None])/np.maximum(2,sb[None])))
    color=np.abs(L[:,None]-R[None])/255
    g=np.stack([d,cam,np.exp(-cam),shape[:,:,0],shape[:,:,1],np.linalg.norm(delta,axis=-1),
        color[:,:,:27].mean(-1),color[:,:,27:].mean(-1),np.abs(delta[:,:,1]/scale[:,:,1])],-1)
    return np.concatenate([g,(fw+bw)*.5,np.minimum(fw,bw),np.maximum(fw,bw),fw,bw],-1)

def decode(path,obs):
    ticks=obs["ticks"]; boxes=np.asarray(obs["boxes"],"f")*np.array([W,H,W,H],"f")
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    if not cap.isOpened():raise IOError(str(path))
    frames=[]; look=[]; feats=[]; j=0
    for f in range(ticks[-1]+1):
        if not cap.grab(): raise IOError((path,f))
        if f<ticks[0]: continue
        ok,im=cap.retrieve()
        if not ok: raise IOError((path,f))
        im=cv.resize(im,(W,H),interpolation=cv.INTER_LINEAR)
        gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        frames.append(gray)
        if f==ticks[j]:
            look.append(looks(im,boxes[j]))
            if j: feats.append(edges(frames,boxes[j-1],boxes[j],look[-2],look[-1]))
            frames=[gray]; j+=1
    cap.release()
    x=np.array(feats,"f")
    assert np.isfinite(x).all() and len(x)==len(ticks)-1
    return x,np.array(look,"f")

def run(job):
    split,k,obs=job; out=ROOT/split/"features"/(k+".npz")
    path=clip(split,k)
    if out.exists():return
    if not path.exists():return
    t=time.monotonic()
    x,looks_=decode(path,obs)
    tmp=out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,x=x,looks=looks_)
    os.replace(tmp,out)
    print(k,len(x),round(time.monotonic()-t,2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",choices=["train","valid"])
    p.add_argument("--workers",type=int,default=2);p.add_argument("--limit",type=int)
    a=p.parse_args(); sp=a.split
    (ROOT/sp/"features").mkdir(exist_ok=True)
    items=load(sp,"obs")
    jobs=[(sp,k,items[k]) for k in (ROOT/sp/"ids.txt").read_text().splitlines()
          if clip(sp,k).exists() and not (ROOT/sp/"features"/(k+".npz")).exists()]
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(run,jobs[:a.limit]))
