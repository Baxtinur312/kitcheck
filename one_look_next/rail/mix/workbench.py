from decision import *
import argparse
import decision
def runtime(robust):
    decision.R=HERE/'robust' if robust else HERE
    return net_session('robust/rail' if robust else 'rail')

def crop(img,clear=False):
    if img is None or img.ndim!=3 or min(img.shape[:2])<32:raise ValueError('Use a larger crop.')
    if abs(img.shape[1]/img.shape[0]-1)>.10:raise ValueError('Each label must be square.')
    f=cv.resize(img,(96,96),interpolation=cv.INTER_AREA)
    b,g,r=f.astype(float).transpose(2,0,1)
    mask=(b>90)&(b>g+35)&(b>r+55)
    lum=cv.cvtColor(f,cv.COLOR_BGR2GRAY).astype('f')
    if clear:
        if mask.mean()>.01:raise ValueError('Blue sleeve still visible.')
        mask[:]=False
    elif not .29<=mask.mean()<=.64:raise ValueError('Need a single blue band on each label.')
    else:
        w=int(round(mask.mean()*96));bands=[]
        for j in range(4):
            m=np.zeros_like(mask);m[:w]=True;bands.append(np.rot90(m,j))
        if min((band!=mask).mean() for band in bands)>.055:raise ValueError('Blue band is not along one straight edge.')
    white=np.percentile(lum[~mask],88)
    if white<100:raise ValueError('Paper is too dark.')
    ink=np.clip((white-lum)/(white*.9),0,1);ink[mask]=0
    if not .009<ink.mean()<.43:raise ValueError('Unreadable or blank number.')
    return np.stack([cv.resize(a.astype('f'),(32,32),interpolation=cv.INTER_AREA)
           for a in [ink,~mask]])

def split_strip(img):
    if img is None or img.ndim!=3 or abs(img.shape[1]/img.shape[0]-4)>.22:
        raise ValueError('Crop the first photo tightly to a 4:1 strip of four square labels.')
    return np.stack([crop(a) for a in np.array_split(img,4,axis=1)])

def start(strip,roster,net):
    patches=split_strip(strip)
    z=neural_logits(patches,net=net)
    a=acquisition(z,roster,patches[:,1])
    return dict(roster=list(map(int,roster)),scores=z.tolist(),slot=a['chosen']+1)

def finish(ticket,img,net):
    z=np.array(ticket['scores'])
    view=crop(img,True)
    new=neural_logits(view[None],view='clear',net=net)[0]
    p=update(z,ticket['roster'],ticket['slot']-1,new)
    return 'CONSISTENT' if p>=.99 else 'MANUAL CHECK',p

def render(x,edge,w,shift=0):
    a=cv.resize(np.clip(245.-220*x,0,255).astype('uint8'),(96,96),interpolation=cv.INTER_NEAREST)
    img=cv.cvtColor(a,cv.COLOR_GRAY2BGR)
    if shift:
        m=cv.getRotationMatrix2D((47.5,47.5),float(shift*2),1.0)
        m[:,2]+=[shift*3,-shift*3]
        img=cv.warpAffine(img,m,(96,96),borderValue=(245,245,245))
        img=(img.astype(float)*np.linspace(.73,1,96)[None,:,None]).astype('uint8')
        img=cv.GaussianBlur(img,(5,5),1.2)
    if w>0:
        v=np.zeros((96,96),bool);v[:3*w]=True
        img[np.rot90(v,int(edge))]=(200,68,32)
    return img

def demo(net):
    a=np.load(R/'example.npz')
    for key in ['complete','duplicate','outside']:
        original=a[key]
        view=np.hstack([render(v,i,w) for i,(v,w) in enumerate(zip(original,[13,14,15,16]))])
        ticket=start(view,[1,3,5,7],net)
        j=ticket['slot']-1
        result,p=finish(ticket,render(original[j],0,0),net)
        print(f"{key}: clear slot {j+1}; {result}; model score {p:.5f}")
    print('Software examples only. Check labels and contents manually.')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--robust',action='store_true',help='Use the separate development model.')
    sub=ap.add_subparsers(dest='action',required=True)
    sub.add_parser('demo')
    q=sub.add_parser('ask');q.add_argument('strip');q.add_argument('--ids',required=True)
    q.add_argument('--ticket',type=Path,required=True)
    q=sub.add_parser('read');q.add_argument('square');q.add_argument('--ticket',type=Path,required=True)
    args=ap.parse_args();net=runtime(args.robust)
    try:
        if args.action=='demo':demo(net);return
        if args.action=='ask':
            if not (len(args.ids)==len(set(args.ids))==4 and args.ids.isascii() and args.ids.isdigit()):
                raise ValueError('Expected four different single digits.')
            t=start(cv.imread(args.strip),list(map(int,args.ids)),net)
            t['robust']=args.robust
            with args.ticket.open('x') as f:json.dump(t,f)
            print('Keep all trays in place. Uncover and photograph only slot',t['slot'],'from the left.')
        else:
            t=json.loads(args.ticket.read_text())
            if bool(t.get('robust'))!=args.robust:raise ValueError('Use the same model for both views.')
            with Path(str(args.ticket)+'.used').open('x') as f:f.write('One additional view attempted.\n')
            result,p=finish(t,cv.imread(args.square),net)
            print(f'{result} | model score {p:.4f}. Advisory only. Check labels and contents manually.')
    except (ValueError,KeyError,IndexError,OSError,cv.error) as e:
        print('MANUAL CHECK |',e);raise SystemExit(2)
if __name__=='__main__':main()
