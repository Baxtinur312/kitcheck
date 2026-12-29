import os
for _key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import itertools
import functools
import numpy as np
import cv2 as cv

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def appearance(im, centers, sizes):
    h,w = im.shape[:2]
    wh = np.maximum(np.round(np.median(sizes,axis=0)).astype(int),6)
    template = []
    fg = np.zeros((h,w),np.uint8)
    masks=[]
    for c,s in zip(centers,sizes):
        patch = cv.getRectSubPix(im,tuple(np.maximum(4,np.rint(s).astype(int))),tuple(c))
        template.append(cv.resize(patch,tuple(wh),interpolation=cv.INTER_LINEAR))
        mask=np.zeros_like(fg)
        cv.rectangle(mask,tuple(np.rint(c-s*.34).astype(int)),tuple(np.rint(c+s*.34).astype(int)),1,-1)
        masks.append(mask)
        fg|=mask
    bg = 1-cv.dilate(fg, np.ones((int(wh[1]*.38)+1,int(wh[0]*.38)+1),np.uint8))
    nb = 16
    def hist(mask):
        count = cv.calcHist([im],[0,1,2],mask,[nb]*3,[0,256]*3)
        for axis in range(3):
            padded=np.pad(count,[(1,1) if a==axis else (0,0) for a in range(3)])
            count=.6*count+.2*(np.take(padded,np.arange(nb),axis=axis)+np.take(padded,np.arange(nb)+2,axis=axis))
        return count / max(1.,count.sum())
    a,b = hist(fg),hist(bg)
    model = a/(a+1.75*b+.00004)
    personal=np.stack([hist(m) for m in masks])
    rest=(personal.sum(0)-personal)/(len(masks)-1)
    strength=np.maximum(0,1-1.65*np.sqrt(np.maximum(0,personal*rest)).sum((1,2,3)))
    identities=(personal-rest)/(personal+rest+.55*b+.00016)
    identities=identities.transpose(1,2,3,0).copy()
    avg = np.median(template,axis=0).astype(np.uint8)
    wh2=np.maximum(np.rint(wh*1.18).astype(int),7)
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    outer=np.mean([cv.getRectSubPix(gray,tuple(wh2),tuple(c)) for c in centers],axis=0).astype(np.uint8)
    def score(frame):
        lookup=tuple(cv.split(frame>>4))
        heat=model[lookup]
        integral=cv.blur(heat,tuple(np.maximum(3,(wh*.83).astype(int))))
        surround=cv.blur(heat,tuple(np.maximum(3,(wh*1.5).astype(int))))
        lum=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        def centered(img,tmp,metric):
            tw,th=tmp.shape[1],tmp.shape[0]
            pad=cv.copyMakeBorder(img,th//2,th-1-th//2,tw//2,tw-1-tw//2,cv.BORDER_REPLICATE)
            return cv.matchTemplate(pad,tmp,metric)
        corr=centered(lum,outer,cv.TM_CCOEFF_NORMED)
        loss=centered(frame,avg,cv.TM_SQDIFF_NORMED)
        common=.85*integral-.45*surround+.37*corr+.3*np.exp(-loss*4)
        personal_score=cv.blur(identities[lookup],tuple(np.maximum(3,(wh*.74).astype(int))))
        return common, personal_score*strength
    return score


@functools.lru_cache(None)
def choices(n,k):
    return np.array(list(itertools.product(range(k),repeat=n)),np.int32).T


def place(x,vals,scale):
    n,k=vals.shape
    pick=choices(n,k)
    quality=vals[np.arange(n)[:,None],pick].sum(0)
    for i in range(n):
        for j in range(i):
            d2=np.sum(((x[i,:,None]-x[j,None,:])/scale)**2,axis=-1)
            cost=1.4*np.maximum(0,1.-d2/.63)**2
            quality-=cost[pick[i],pick[j]]
    return x[np.arange(n),pick[:,quality.argmax()]]


def peaks(scores,scale,count):
    h,w=scores.shape
    heat=scores.copy()
    out=[]
    sx,sy=np.maximum(2,np.round(scale*.45).astype(int))
    for _ in range(count):
        _,_,_,(x,y)=cv.minMaxLoc(heat)
        out.append((x,y))
        heat[max(y-sy,0):y+sy+1,max(x-sx,0):x+sx+1]=-100
    return np.array(out,np.float32)


def tracks(frames,initial_boxes,modes):
    h,w=frames[0].shape[:2]
    boxes=np.asarray(initial_boxes,np.float32)*np.float32([w,h,w,h])
    center=(boxes[:,:2]+boxes[:,2:])*.5
    sizes=np.maximum(5,boxes[:,2:]-boxes[:,:2])
    scale=np.median(sizes,axis=0)
    n=len(center)
    if n not in (2,3,4):
        raise ValueError("Expected 2, 3 or 4 initial boxes.")
    center=np.repeat(center[None],len(modes),axis=0)
    velocity=np.zeros_like(center)
    down=2
    detector=appearance(cv.resize(frames[0],(w//down,h//down),interpolation=cv.INTER_AREA),
                        center[0]/down,sizes/down)
    grid=np.stack(np.meshgrid(np.linspace(-.36,.36,6),np.linspace(-.34,.39,6)),axis=-1)
    offsets=grid.reshape(1,-1,2).astype(np.float32)*sizes[:,None,:]
    last=cv.cvtColor(frames[0],cv.COLOR_BGR2GRAY)
    path=[center.copy()]
    win=int(np.clip(min(scale)*.42,9,21))|1
    aps,ids,flo,vel,dist=np.array(modes,dtype=np.float32).T[:,:,None,None]
    for frame in frames[1:]:
        small=cv.resize(frame,(w//down,h//down),interpolation=cv.INTER_AREA)
        scores,identity=detector(small)
        current=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        src=(center[:,:,None]+offsets[None]).astype(np.float32)
        pts,ok,err=cv.calcOpticalFlowPyrLK(last,current,src.reshape(-1,2),None,
               winSize=(win,win),maxLevel=3,
               criteria=(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,12,.05))
        err[ok==0]=100.
        np.nan_to_num(err,copy=False,nan=100.,posinf=100.,neginf=100.)
        trust=(ok*np.exp(-np.clip(err,0,100)/14.)).reshape(len(modes),n,-1)
        votes=pts.reshape(src.shape)-offsets[None]
        valid=np.isfinite(votes).all(-1)&(trust>.01)
        trust[~np.isfinite(votes).all(-1)]=0
        ballistic=center+velocity*.86
        votes=np.where(valid[...,None],votes,ballistic[:,:,None])
        median=np.median(votes,axis=2)
        points=peaks(scores,scale/down,n+4)*down
        candidates=np.concatenate([median[:,:,None],ballistic[:,:,None],center[:,:,None],
                                   np.broadcast_to(points,(*center.shape[:2],*points.shape))],axis=2)
        candidates=np.clip(candidates,[0,0],[w-1,h-1]).astype(np.float32)
        sample=np.rint(candidates/down).astype(int)
        yy=np.minimum(sample[...,1],scores.shape[0]-1)
        xx=np.minimum(sample[...,0],scores.shape[1]-1)
        sim=scores[yy,xx]
        personal=identity[yy,xx,np.arange(n)[None,:,None]]
        def d2(delta):
            return np.sum((delta/scale)**2,axis=-1)
        residual=d2(candidates[:,:,:,None]-votes[:,:,None])
        support=(np.exp(-residual*11)*trust[:,:,None]).mean(-1)
        inertia=d2(candidates-ballistic[:,:,None])
        quality=aps*sim+ids*personal+flo*support+vel*np.exp(-3*inertia)-dist*np.minimum(inertia,5)
        ix=np.argsort(-quality,axis=2)[:,:,:6]
        rows=np.arange(n)[:,None]
        updated=np.stack([place(c[rows,i],q[rows,i],scale) for c,q,i in zip(candidates,quality,ix)])
        velocity=.3*velocity+.7*(updated-center)
        center=updated
        path.append(center.copy())
        last=current
    return np.array(path).transpose(1,0,2,3)


RIVAL=(2.15,1.3,.9,.13,.08)


def track(frames,initial_boxes):
    return tracks(frames,initial_boxes,(RIVAL,))[0]


def predict(frames,initial_boxes,initial_target):
    last=track(frames,initial_boxes)[-1]
    return int(np.flatnonzero(np.lexsort((last[:,1],last[:,0]))==int(initial_target))[0])
