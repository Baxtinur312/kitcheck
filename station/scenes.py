from station_core import cv, np, ROOT, render, TAGS, W,H
from functools import lru_cache
SRC=ROOT.parent/'hwd_source'/'img'

@lru_cache(None)
def lighting():
    return np.linspace(0,1,944,dtype='f')[None,:,None]

def scene(k,ids,serial,mode,seed):
    rng=np.random.default_rng(seed)
    digits=[]
    for d,s in zip(ids,serial):
        img=cv.imread(str(SRC/f'{d}-{s:03}.png'),0)
        assert img.shape==(28,28)
        m=cv.getRotationMatrix2D((13.5,13.5),rng.uniform(-5,5),rng.uniform(.95,1.05))
        m[:,2]+=rng.uniform(-.95,.95,2)
        digits.append(cv.warpAffine(1-img.astype('f')/255,m,(28,28)))
    if mode=='rail':
        edges=[0]*4
        widths=[int(rng.integers(7,13))]*4
    else:
        edges=rng.integers(4,size=4)
        widths=rng.integers(11,20,size=4)
    tags=rng.choice(np.arange(8,50),4,replace=False)
    corners=np.float32([[55,54],[868,54],[868,351],[55,351]])+rng.uniform(-24,24,(4,2))
    brightness=rng.uniform(.70,.94)
    blur=rng.uniform(.45,1.12)
    return np.array(digits),edges,widths,tags,corners,brightness,blur,seed

def photo(scene,opened=()):
    digits,edges,widths,tags,corners,brightness,blur,seed=scene
    rng=np.random.default_rng(seed+980+int(bool(opened)))
    image=render(digits,edges,widths,opened,tags)
    dst=corners+rng.uniform(-2.7,2.7,(4,2))
    M=cv.getPerspectiveTransform(np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]]),np.float32(dst))
    canvas=cv.warpPerspective(image,M,(944,406),borderValue=(52,58,57))
    alpha=brightness+(1-brightness)*lighting()
    canvas=np.clip(canvas*alpha*rng.uniform(.95,1.03),0,255).astype('u1')
    return cv.GaussianBlur(canvas,(7,7),blur+rng.uniform(-.11,.11))

def population(seed,dev=True):
    rng=np.random.default_rng(seed)
    serials=[list(rng.permutation(np.arange(1,21) if dev else np.arange(21,101))) for _ in range(10)]
    rows=[]
    for block in range(4 if dev else 20):
        kind=['complete','complete','duplicate','outside'][block%4]
        s=rng.choice(10,5,replace=False)
        for shift in range(10):
            t=(s+shift)%10
            correct=t[:4].copy()
            v=correct.copy()
            if kind=='duplicate':v[3]=v[1]
            if kind=='outside':v[3]=t[4]
            actual=list(map(int,rng.permutation(v)))
            ids=''.join(map(str,sorted(correct)))
            serial=[int(serials[d].pop()) for d in actual]
            rows.append((kind,ids,actual,serial,int(rng.integers(1,1000000000)),block))
    assert len({(d,i) for _,_,a,s,_,_ in rows for d,i in zip(a,s)})==4*len(rows)
    return [rows[i] for i in rng.permutation(len(rows))]

def create(row,mode):
    kind,ids,actual,serial,seed,block=row
    return scene(kind,actual,serial,mode,seed)
