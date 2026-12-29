import sys, time, json
from pathlib import Path
from dataclasses import dataclass
ROOT = Path(__file__).resolve().parent
MIX = ROOT.parent/'one_look_next'/'rail'/'mix'
sys.path.insert(0, str(MIX))
import decision as task
import cv2 as cv
import numpy as np

W,H = 816,300
ANCHORS = {0:(18,18),1:(738,18),2:(738,222),3:(18,222)}
LEFT = [114+156*i for i in range(4)]
LABEL_Y = 116
TAGS = (8,17,26,35)
DICT = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
def detector():
    p = cv.aruco.DetectorParameters()
    p.cornerRefinementMethod=cv.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize=3
    p.minMarkerPerimeterRate=.060
    return cv.aruco.ArucoDetector(DICT,p)
FINDER=detector()

class Refusal(ValueError):
    pass

def require(ok, reason):
    if not ok: raise Refusal(reason)

def roster(ids):
    require(isinstance(ids,str) and len(ids)==4 and len(set(ids))==4 and
            ids.isascii() and ids.isdigit(),'Enter four different digits from the job card.')
    return list(map(int,ids))

def square(x,y):
    return np.float32([[x,y],[x+59,y],[x+59,y+59],[x,y+59]])

def mark(canvas,k,x,y,scale=1):
    a=cv.aruco.generateImageMarker(DICT,int(k),60*scale)
    canvas[y*scale:(y+60)*scale,x*scale:(x+60)*scale]=a[...,None]

def carrier(tags=TAGS,scale=1):
    img=np.full((H*scale,W*scale,3),255,np.uint8)
    for k,(x,y) in ANCHORS.items():mark(img,k,x,y,scale)
    for j,x in enumerate(LEFT):
        if tags is not None:mark(img,tags[j],x+30,24,scale)
        cv.rectangle(img,((x-6)*scale,110*scale),((x+125)*scale,241*scale),(158,166,172),scale)
        cv.putText(img,str(j+1),((x+51)*scale,278*scale),cv.FONT_HERSHEY_SIMPLEX,
                   .82*scale,(64,62,24),2*scale,cv.LINE_AA)
    return img

def render(digits,edges,widths,opened=(),tags=TAGS):
    img=carrier(tags)
    for j,x in enumerate(LEFT):
        a=cv.resize(digits[j].astype('f'),(120,120))
        b=np.repeat(np.clip(247-222*a[:,:,None],0,255).astype('uint8'),3,axis=2)
        if j not in opened:
            m=np.zeros((120,120),bool);m[:round(120*widths[j]/32)]=True
            b[np.rot90(m,int(edges[j]))]=(205,71,25)
        img[116:236,x:x+120]=b
    return img

def register(img):
    require(isinstance(img,np.ndarray) and img.ndim==3 and img.shape[2]==3 and
            img.dtype==np.uint8 and min(img.shape[:2])>=220,'Show the whole carrier, including all eight markers.')
    g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    points,ids,_=FINDER.detectMarkers(g)
    require(ids is not None and len(ids)==8 and len(set(ids.ravel()))==8,
            'Need eight distinct markers. Check focus and framing.')
    seen={int(k):p.reshape(4,2) for k,p in zip(ids.ravel(),points)}
    require(set(ANCHORS)<=set(seen),'A corner marker is missing.')
    src=np.vstack([seen[k] for k in ANCHORS])
    dst=np.vstack([square(*p) for p in ANCHORS.values()])
    corners=np.array([seen[k].mean(0) for k in ANCHORS])
    require(cv.isContourConvex(corners) and cv.contourArea(corners)>80000 and
            corners[1,0]-corners[0,0]>450 and corners[2,1]>corners[1,1],
            'Use a closer, upright, unmirrored view.')
    M,_=cv.findHomography(src,dst,0)
    require(M is not None and np.max(np.linalg.norm(cv.perspectiveTransform(src[None],M)[0]-dst,axis=1))<3.6,
            'Keep the carrier flat. Check all four corners.')
    trays=sorted([(k,cv.perspectiveTransform(v[None],M)[0]) for k,v in seen.items()
                  if k not in ANCHORS],key=lambda z:z[1][:,0].mean())
    for x,(k,v) in zip(LEFT,trays):
        require(k>=8 and np.max(np.linalg.norm(v-square(x+30,24),axis=1))<5,
                'Seat each tray in its marked position.')
    aligned=cv.warpPerspective(img,M,(W,H))
    return aligned,tuple(k for k,_ in trays),np.stack([v for _,v in trays]),corners

def window(a):
    b,g,r=a.astype('f').transpose(2,0,1)
    blue=(b>78)&(b>g+29)&(b>r+48)
    fraction=blue.mean()
    if fraction<.006:
        edge=None; hidden=np.zeros_like(blue)
    else:
        require(.19<=fraction<=.62,'Use a straight blue sleeve on just one edge.')
        w=round(fraction*120)
        u=np.zeros_like(blue);u[:w]=True
        quality,edge=min(((blue!=np.rot90(u,e)).mean(),e) for e in range(4))
        require(quality<.036,'Check the sleeve shape and remove any obstruction.')
        u[:w+2]=True
        hidden=np.rot90(u,edge)
    visible=~hidden
    lum=cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('f')
    white=np.percentile(lum[visible],85)
    require(white>100,'Increase the light on the white paper.')
    chroma=np.ptp(a,axis=2)
    require((chroma[visible]>55).mean()<.035,'Use dark ink on white paper. Remove your hand.')
    base=lum.copy();base[hidden]=white
    base=cv.morphologyEx(base,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(37,37)))
    base=cv.GaussianBlur(base,(17,17),4)
    dark=(base-lum)/np.maximum(90,base)
    dark[hidden]=0
    peak=float(np.partition(dark.ravel(),-54)[-54])
    require(peak>.17,'Not enough contrast. Check the paper or glare.')
    ink=np.clip((dark-.07)/np.clip(peak-.07,.16,.78),0,1)
    require(.0035<ink.mean()<.39 and np.count_nonzero(ink>.43)>=32,
            'Not enough readable ink. Check for a blank label or glare.')
    require((lum[visible]<white*.34).mean()<.55,'Too much shadow on a label.')
    return ink,visible,edge

@dataclass
class Frame:
    ink: np.ndarray
    vis: np.ndarray
    edges: tuple
    tags: tuple
    centers: np.ndarray
    corners: np.ndarray
    shape: tuple
    raw: np.ndarray

def inspect(img):
    a,t,c,p=register(img)
    raw=np.stack([a[116:236,x:x+120] for x in LEFT])
    ink,vis,edges=zip(*(window(s) for s in raw))
    return Frame(np.stack(ink),np.stack(vis),edges,t,c,p,img.shape,raw)

def continuity(first,second,opened):
    require(first.shape==second.shape and np.max(np.linalg.norm(first.corners-second.corners,axis=1))<18,
            'The camera or carrier moved too far.')
    require(first.tags==second.tags,'The tray order changed.')
    require(np.max(np.linalg.norm(first.centers-second.centers,axis=2))<3.5,
            'A tray shifted in its slot.')
    actual={i for i,x in enumerate(second.edges) if x is None}
    require(actual==set(opened),'Uncover only the requested slot. Check the kit manually.')
    for j in range(4):
        if j not in opened:
            require(first.edges[j]==second.edges[j] and (first.vis[j]!=second.vis[j]).mean()<.026,
                    'Another sleeve moved.')
        shared=cv.erode((first.vis[j]&second.vis[j]).astype('u1'),np.ones((5,5),'u1'))
        strokes=[cv.GaussianBlur(a[j]*shared,(7,7),1.5) for a in (first.ink,second.ink)]
        a,b=[float(v.sum()) for v in strokes]
        require(min(a,b)>12 and .38<a/b<2.6,'Insufficient shared ink on a label.')
        strokes[1]*=a/b
        diff=np.abs(strokes[0]-strokes[1]).sum()/max(1,sum(v.sum() for v in strokes))
        require(diff<.175,'Visible handwriting changed. Check for a swap or obstruction.')

def shrink(a):
    return cv.resize(a.astype('f'),(32,32),interpolation=cv.INTER_AREA)

def legacy(frame,slots):
    batch=[]
    for j in slots:
        a=cv.resize(frame.raw[j],(96,96),interpolation=cv.INTER_AREA)
        b,g,r=a.astype('f').transpose(2,0,1)
        mask=(b>90)&(b>g+35)&(b>r+55)
        lum=cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('f')
        white=np.percentile(lum[~mask],88)
        ink=np.clip((white-lum)/(.9*white),0,1);ink[mask]=0
        batch.append([shrink(ink),shrink(~mask)])
    return np.array(batch,'f')

def normalized(ink,visible,clear):
    a=shrink(ink);v=shrink(visible)
    m=(a>.23).astype('u1')
    x,y,w,h=cv.boundingRect(m)
    scale=np.clip(23/max(1,w,h),.79,1.55) if clear else 1.
    dx=np.clip(16-x-w/2,-3,3) if clear or np.all(v.max(0)>.9) else 0.
    dy=np.clip(16-y-h/2,-3,3) if clear or np.all(v.max(1)>.9) else 0.
    if clear:dx,dy=16-x-w/2,16-y-h/2
    mat=cv.getRotationMatrix2D((15.5,15.5),0.,float(scale))
    mat[:,2]+=np.array([dx,dy])*scale
    a=cv.warpAffine(a,mat,(32,32))
    v=cv.warpAffine(v,mat,(32,32),borderValue=1)
    n=(a>.22).astype('u1')
    width=a.sum()/max(1,cv.erode(n,np.ones((3,3),'u1')).sum()+.01)
    if width>2.25:
        a=np.maximum(a,cv.dilate(a,np.ones((3,3),'u1'))*.75)*v
    return np.stack([a,v])

def views(frame,slots,clear):
    base=np.array([normalized(frame.ink[j],frame.vis[j],clear) for j in slots],'f')
    out=[base]
    for angle,scale in [(-5,1.04),(5,1.04),(0,.92),(0,1.12)]:
        m=cv.getRotationMatrix2D((15.5,15.5),angle,scale)
        out.append(np.stack([[cv.warpAffine(a,m,(32,32)),cv.warpAffine(v,m,(32,32),borderValue=1)]
                             for a,v in base]))
    return np.stack(out)

def encode(x):
    ink=x[:,0]
    envelope=np.stack([cv.dilate(i,np.ones((3,3),'u1')) for i in ink])
    return np.stack((ink,x[:,1],envelope*x[:,1]),axis=1).astype('f')

def open_net(name):
    opts=task.ort.SessionOptions()
    opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    return task.ort.InferenceSession(str(ROOT/name),opts,providers=['CPUExecutionProvider'])

class Reader:
    def __init__(self,quant=False):
        self.net=open_net('cpu_qdq.onnx' if quant else 'station.onnx')
        self.oldnet=None
        self.temps=json.loads((ROOT/'calibration.json').read_text())
        self.temp=json.loads((MIX/'robust/fit.json').read_text())['cnn']
    def predict(self,f,slots,clear=False,old=False):
        tag='clear' if clear else 'masked'
        if old:
            if self.oldnet is None:self.oldnet=task.net_session('robust/rail')
            raw=task.forward(self.oldnet,legacy(f,slots))
            return raw.astype(float)/self.temp[tag]['temp']
        x=views(f,slots,clear)
        z=task.forward(self.net,encode(x.reshape(-1,2,32,32))).reshape(len(x),len(slots),10)
        return z.mean(0).astype(float)/max(1.,self.temps[tag]['temp'])

def first_view(img):
    f=inspect(img)
    require(None not in f.edges,'Start with one blue sleeve on each label.')
    return f

def choose(z,ids,frame):
    return task.acquisition(z,roster(ids),frame.vis)['chosen']

class Station:
    def __init__(self):
        self.reader=Reader()
        self.reset()
    def reset(self):
        self._ticket=None
    def visible(self,frame,ids):
        self.reset()
        card=roster(ids)
        f=inspect(frame)
        require(all(edge is None for edge in f.edges),'Show all four labels without any blue covers.')
        score=task.complete(self.reader.predict(f,range(4),clear=True),card)
        require(np.isfinite(score),'Unreliable model output.')
        return score>=.99,score
    def start(self,frame,ids,*,whole=False):
        self.reset()
        roster(ids)
        f=first_view(frame)
        z=self.reader.predict(f,range(4))
        i=choose(z,ids,f)
        self._ticket=(time.monotonic(),f,ids,z,i,self.reader,bool(whole))
        return 0 if whole else i+1
    def finish(self,frame,ids):
        ticket,self._ticket=self._ticket,None
        require(ticket is not None,'Start a new check. No active request.')
        start,f,card,z,i,net,whole=ticket
        require(time.monotonic()-start<=45,'Request expired. Check the labels manually.')
        require(ids==card,'The job card changed.')
        require(self.reader is net,'The reader changed.')
        g=inspect(frame)
        continuity(f,g,range(4) if whole else {i})
        if whole:
            score=task.complete(net.predict(g,range(4),clear=True),roster(ids))
        else:
            score=task.update(z,roster(ids),i,net.predict(g,[i],clear=True)[0])
        require(np.isfinite(score),'Unreliable model output.')
        return score>=.99,score

def demo_frame(case,opened):
    require(case in ('complete','duplicate','wrong slot','uncover all','row match','row duplicate','row partial','ambiguous'),'Unknown rehearsal.')
    with np.load(MIX/'example.npz' if case=='ambiguous' else ROOT/'rehearsal.npz') as data:
        a=data['duplicate' if 'duplicate' in case else 'complete']
    if case.startswith('row'):return render(a,[0]*4,[11]*4,opened)
    return render(a,[0,1,2,3],[9,10,10,11],opened)

def demo_before(case):
    return demo_frame(case,()),'1357'

def demo_after(case,slot):
    if case.startswith('row'):return demo_frame(case,[2] if case=='row partial' else range(4))
    return demo_frame(case,range(4) if case=='uncover all' else
                      [slot%4 if case=='wrong slot' else slot-1])

if __name__=='__main__':
    s=Station()
    for case in ('complete','duplicate','wrong slot','uncover all'):
        try:
            img,ids=demo_before(case)
            slot=s.start(img,ids);print(case,slot,s.finish(demo_after(case,slot),ids))
        except Refusal as e:print(case,'MANUAL:',e)
