from centers import *
import itertools,functools
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
import onnxruntime as ort
sys.path.insert(0,str(OLD))
import pixels,learn,alternative
THETA=np.asarray(json.loads((OLD/'fitted.json').read_text())['families']['chain']['ordinary'])
@functools.lru_cache(None)
def session(name):
    op=ort.SessionOptions();op.intra_op_num_threads=1;op.inter_op_num_threads=1
    return ort.InferenceSession(str(ROOT/(name+'.onnx')),op,providers=['CPUExecutionProvider'])

def grid(b,k=6,d=.34):
    lin=np.linspace(-d,d,k,dtype='f')
    table=np.stack(np.meshgrid(lin,lin),-1).reshape(1,-1,2)
    return table*(b[:,None,2:]-b[:,None,:2])

def flow(a,b,p):
    flat=p.reshape(-1,2).astype('f')
    q,st,err=cv.calcOpticalFlowPyrLK(a,b,flat,None,winSize=(17,17),maxLevel=3,
        criteria=(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,13,.03))
    ok=(st[:,0]>0)&np.isfinite(q).all(-1)
    residual=np.where(ok,err[:,0],100.)
    trust=np.where(ok,np.exp(-np.clip(residual,0,100)/15),0.)
    return np.where(ok[:,None],q,flat).reshape(p.shape),trust.reshape(p.shape[:-1])

def order(c): return np.lexsort((c[:,1],c[:,0]))
def rank(c,j):return int(np.nonzero(order(c)==j)[0][0])

def raw_motion(gray,box,target):
    offset=grid(box,k=7)
    c=(box[:,:2]+box[:,2:])*.5
    for a,b in zip(gray,gray[1:]):
        q,w=flow(a,b,c[:,None]+offset)
        c=np.clip(np.median(q-offset,1),0,[319,179]).astype('f')
    return rank(c,target)

def templates(first,last,box,target):
    size=box[:,2:]-box[:,:2]; c=(box[:,:2]+box[:,2:])*.5
    w,h=np.maximum(6,np.rint(np.median(size,0)).astype(int))
    def heat(z):
        patch=cv.getRectSubPix(first,(w,h),tuple(z))
        return 1-cv.matchTemplate(last,patch,cv.TM_SQDIFF_NORMED)
    maps=np.stack([heat(z) for z in c]); score=maps.mean(0)
    pts=[]; vals=[]
    for _ in c:
        y,x=np.unravel_index(np.argmax(score),score.shape)
        vals.append(maps[:,y,x]);pts.append((x,y))
        cv.ellipse(score,(int(x),int(y)),(int(.76*w),int(.76*h)),0,0,360,-2,-1)
    rows,cols=linear_sum_assignment(-np.array(vals).T)
    return rank(np.asarray(pts)[cols],target)

def appearance_field(im):
    x=cv.resize(im[:,:,3:].copy(),(40,24),interpolation=cv.INTER_AREA)
    c=cv.copyMakeBorder(x,2,2,2,2,cv.BORDER_REPLICATE)
    v=np.concatenate([c,np.abs(c)],-1)
    p=np.lib.stride_tricks.sliding_window_view(v,(5,5),axis=(0,1))
    return np.concatenate([p.reshape(24,40,-1),np.ones((24,40,1),'f')],-1)

def calibrate(frame,mat,color,centers):
    train=[];target=[]
    for shift in [(0.,0.),(1.5,1.5),(-1.5,1.5),(1.5,-1.5),(-1.5,-1.5)]:
        m=mat.copy();m[:,2]+=shift
        loc=(centers@m[:,:2].T)+m[:,2]
        y=np.exp(-((coord[:,:,None]-loc)**2).sum(-1).min(-1)/32.)
        x=appearance_field(view(frame,m,color))
        w=np.sqrt(1+20*y)
        train.append((x*w[:,:,None]).reshape(-1,x.shape[-1]))
        target.append((y*w).ravel())
    x,y=np.vstack(train),np.concatenate(target)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1],dtype='f')*60,x.T@y)

def detect(net,frame,mat,color,k,adapter=None,mix=.5):
    im=view(frame,mat,color)
    z=net.run(None,{'scene':im.transpose(2,0,1)[None]})[0][0,0]
    if adapter is not None:
        fit=appearance_field(im)@adapter
        z=(1-mix)*np.clip(z,-5,4)+mix*np.clip(7*(fit-.45),-4,4)
    field=z.copy();centers=[];scores=[]
    sensor=(coord-mat[:,2])/mat.diagonal()
    field[((sensor<0)|(sensor>=[320,180])).any(-1)]=-50.
    for _ in range(k+3):
        y,x=np.unravel_index(field.argmax(),field.shape)
        region=np.s_[max(0,y-1):y+2,max(0,x-1):x+2]
        weights=np.exp(2.5*(z[region]-z[region].max()))
        xy=(coord[region]*weights[:,:,None]).sum((0,1))/weights.sum()
        centers.append((xy-mat[:,2])/mat.diagonal())
        scores.append(float(expit(field[y,x])))
        mask=(((coord-xy)/14.2)**2).sum(-1)<1
        field[mask]=-50.
    return np.array(centers,'f'),np.array(scores,'f')

def boxes_at(p,wh):
    c=p[order(p)]
    return np.clip(np.c_[c-wh/2,c+wh/2],0,S).astype('f')

def feature_game(frames,gray,b,target,ticks):
    ls=np.asarray([pixels.looks(frames[t],bb) for t,bb in zip(ticks,b)],float)
    x=np.asarray([pixels.edges(gray[i:j+1],a,bb,l,r) for i,j,a,bb,l,r in
                   zip(ticks,ticks[1:],b,b[1:],ls,ls[1:])],float)
    pos=.5*(b[...,:2]+b[...,2:])
    return learn.Game('anon',target,x,ls,pos)

def chain(frames,gray,b,target,ticks):
    g=feature_game(frames,gray,b,target,ticks)
    p=alternative.posterior(g,THETA)
    return int(p.argmax()),p

def track(frames,gray,box,target,model='detector',tune=0):
    net=session(model)
    c=(box[:,:2]+box[:,2:])*.5
    n=len(c);vel=np.zeros_like(c);offset=grid(box)
    center,wh,color=geom(frames[0],box)
    mat=affine(center,wh)
    adapter=calibrate(frames[0],mat,color,c) if tune>=3 else None
    hist=[c.copy()]; quality=[];secs=0.
    for i in range(1,len(frames)):
        t=time.perf_counter()
        peaks,scores=detect(net,frames[i],mat,color,n,adapter,.4 if tune==3 else .68)
        secs+=time.perf_counter()-t
        q,w=flow(gray[i-1],gray[i],c[:,None,:]+offset)
        pred=c+.80*vel
        p=q-offset
        med=np.median(p,axis=1)
        pts=np.clip(np.vstack([peaks,med,pred]),[1,1],[318,178]).astype('f')
        def d2(delta):return ((delta/wh)**2).sum(-1)
        votes=d2(pts[None,:,None]-p[:,None])
        agree=(np.exp(-votes*10)*w[:,None]).mean(-1)
        drift=d2(pts[None]-pred[:,None])
        d=d2(pts[:,None]-peaks[None])
        evidence=(np.exp(-d*6.)*scores).max(-1)
        support,reg,app=[(1.5,.15,2.2),(1.0,.10,3.5),(2.3,.23,1.5),(1.5,.15,2.2),(1.1,.1,3.)][tune]
        u=support*agree+app*evidence[None]+.25*np.exp(-3*drift)-reg*np.minimum(drift,6)
        near=d2(pts[:,None]-pts[None])<.48**2
        work=u.copy()
        for _ in range(n+1):
            _,ix=linear_sum_assignment(-work)
            pairs=np.triu(near[ix][:,ix],1)
            if not pairs.any(): break
            a,b=np.argwhere(pairs)[0]
            weak=a if work[a,ix[a]]<work[b,ix[b]] else b
            work[weak,near[ix[weak]]]-=2.
        nxt=pts[ix]
        quality.append([float(evidence[ix].min()),float(agree[target,ix[target]]),float(drift[target,ix[target]])])
        vel=.25*vel+.75*(nxt-c)
        c=nxt;hist.append(c.copy())
    return np.array(hist),np.array(quality),wh,secs

def infer(frames,initial_boxes,initial_target,model='detector',tune=0,controls=True):
    box=np.asarray(initial_boxes,'f')*S
    assert (np.diff(box[:,0]+box[:,2])>=0).all() and 0<=initial_target<len(box)
    j=int(initial_target);ticks=np.arange(0,len(frames),10)
    assert ticks[-1]==len(frames)-1
    gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in frames]
    path,q,wh,seconds=track(frames,gray,box,j,model,tune)
    auto=np.array([boxes_at(c,wh) for c in path[ticks]]);auto[0]=box
    pred,post=chain(frames,gray,auto,j,ticks)
    seq=[rank(c,j) for c in path[ticks]]
    ret=dict(dense=seq[-1],auto=pred,post=post.tolist(),sequence=seq,boxes=auto.tolist(),
             neural_s=seconds,frames=len(frames),low=float(np.quantile(q[:,0],.1)),
             support=float(np.quantile(q[:,1],.1)),drift=float(np.quantile(q[:,2],.95)))
    if controls:
        ret.update(rank=j,flow=raw_motion(gray,box,j),template=templates(frames[0],frames[-1],box,j))
    return ret

def reference(frames,ref,ticks,initial):
    gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in frames]
    boxes=np.array(ref,'f')*S
    return chain(frames,gray,boxes,int(initial),ticks)[0]

def diagnostic(r,ref,ticks,initial,links):
    gt=np.asarray(ref)*S
    obs=np.asarray(r['boxes'])[np.asarray(ticks)//10]
    ctr=.5*(obs[...,:2]+obs[...,2:])
    truth=.5*(gt[...,:2]+gt[...,2:])
    bad=hits=total=flips=steady=0
    k=int(initial);prev=True
    for i,(t,ell) in enumerate(zip(ticks[1:],links),1):
        k=ell[k];ok=r['sequence'][t//10]==k
        bad+=int(not ok);flips+=int(prev!=ok);prev=ok
        scale=np.maximum(3.,gt[i,:,2:]-gt[i,:,:2])
        dist=np.linalg.norm((ctr[i,:,None]-truth[i,None])/scale[None],axis=2)
        x,y=linear_sum_assignment(dist)
        hits+=int((dist[x,y]<=.4).sum());total+=len(truth[i])
    return dict(steps=len(ticks)-1,bad=bad,survives=int(bad==0),flips=flips,hits=hits,total=total)

if __name__=='__main__':
    part=sys.argv[1];mode=int(sys.argv[2])
    keys=ids() if part=='old' else (ROOT/'train_ids.txt').read_text().splitlines()
    out={};t0=time.monotonic()
    for i,key in enumerate(keys):
        with np.load(ROOT/'dev'/(key+'.npz')) as z:
            name=f'fold{i%3}' if part=='old' else 'detector'
            frames=z['frames'];j=int(z['initial'])
            r=infer(frames,z['boxes'],j,name,mode)
            r.update(diagnostic(r,z['ref'],z['ticks'],j,z['links']))
            r.update(end=int(z['end']),assist=reference(frames,z['ref'],z['ticks'],j))
        out[key]=r
        if (i+1)%10==0:print(i+1,'elapsed',round(time.monotonic()-t0,1),flush=True)
    (ROOT/f'development_{part}_{mode}.json').write_text(json.dumps(out))
    print('development',part,mode,len(out),{k:sum(r[k]==r['end'] for r in out.values()) for k in ['rank','template','flow','dense','auto','assist']})
    print({k:sum(r[k] for r in out.values()) for k in ['steps','bad','survives','flips','hits','total','neural_s','frames']})
