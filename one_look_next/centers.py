import os
for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:os.environ[k]="1"
from pathlib import Path
import cv2 as cv,numpy as np,sys,json,time
cv.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'vision_lab'
SHAPE=np.array([160,96])
S=np.array([320.,180.,320.,180.],dtype='f')
osize=SHAPE//4
coord=np.indices(tuple(osize[::-1]))[::-1].transpose(1,2,0).astype('f')*4+1.5
def geom(frame,b):
    centers=(b[:,:2]+b[:,2:])/2
    diam=np.maximum(8,np.median(b[:,2:]-b[:,:2],0))
    patches=[cv.getRectSubPix(frame,tuple(np.maximum(5,np.rint(.60*diam).astype(int))),tuple(c)) for c in centers]
    median=np.median(np.vstack(patches).reshape(-1,3),axis=0).astype('f')
    return centers.mean(0),diam,median

def affine(cx,diam,zoom=1.,jitter=0.):
    scale=np.clip(20.*zoom/diam,.31,1.35)
    size=SHAPE/scale
    origin=cx-size*.5
    limit=np.array([320,180])-size
    origin=np.where(limit>0,np.clip(origin,0,limit),limit/2)
    return np.c_[np.diag(scale),-origin*scale+jitter].astype('f')

def view(frame,mat,median):
    x=cv.warpAffine(frame,mat,tuple(SHAPE),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype('f')
    return np.concatenate([(x-127.5)/85.,np.clip((x-median)/32.,-2.5,2.5)],-1)

def build():
    import torch.nn as nn
    layers=[];c=6
    for n,s in [(12,2),(16,2),(24,1),(32,1),(32,1),(24,1)]:
        layers+=[nn.Conv2d(c,n,3,stride=s,padding=1,bias=False),nn.BatchNorm2d(n),nn.ReLU()]
        c=n
    return nn.Sequential(*layers,nn.Conv2d(c,1,1))

def ids():return (OLD/'train/ids.txt').read_text().splitlines()
def train(fold,epochs):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(771)
    rng=np.random.default_rng(771)
    net=build().to(memory_format=torch.channels_last)
    records=[]
    for i,key in enumerate(ids()):
        if fold>=0 and i%3==fold:continue
        with np.load(ROOT/'dev'/(key+'.npz')) as rec:
            xs=rec['frames'][rec['ticks']]; boxes=rec['ref'].astype('f')*S
        init=geom(xs[0],boxes[0])
        for x,b in zip(xs,boxes):
            records.append((x,(b[:,:2]+b[:,2:])/2,init))
    t=time.monotonic(); print(len(records),'images, fold',fold,sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    optim=torch.optim.AdamW(net.parameters(),lr=.0022,weight_decay=.005)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(optim,epochs,eta_min=.0002)
    net.train()
    for epoch in range(epochs):
        labs=[];ims=[];losses=[]
        for seq,idx in enumerate(rng.permutation(len(records))):
            x,loc,(center,diam,color)=records[idx]
            mat=affine(center,diam,rng.uniform(.85,1.15,2),rng.uniform(-7,7,2))
            pts=loc@mat[:,:2].T+mat[:,2]
            im=view(x,mat,color+rng.normal(0,6,3).astype('f'))
            im[:,:,:3]+=rng.normal(0,.15,3).astype('f')
            if rng.random()<.5:
                im=im[:,::-1];pts[:,0]=SHAPE[0]-1-pts[:,0]
            if rng.random()<.25:
                im=im[:,:,[2,1,0,5,4,3]]
            d=(coord[:,:,None]-pts)**2
            lab=np.exp(-d.sum(-1).min(-1)/(2*3.1**2))
            ims.append(im);labs.append(lab)
            if len(ims)==16 or seq==len(records)-1:
                X=torch.from_numpy(np.stack(ims)).permute(0,3,1,2)
                Y=torch.from_numpy(np.stack(labs))
                logits=net(X)[:,0];p=logits.sigmoid()
                loss=(Y*(1-p)**2*torch.nn.functional.softplus(-logits)*6+
                      (1-Y)**3*p**2*torch.nn.functional.softplus(logits)).mean()
                optim.zero_grad();loss.backward();optim.step()
                losses.append(float(loss.detach()));ims=[];labs=[]
        sch.step()
        if (epoch+1)%4==0 or epoch==0:print(fold,epoch+1,np.mean(losses),round(time.monotonic()-t,2),flush=True)
    net.eval()
    path=ROOT/('detector' if fold<0 else f'fold{fold}')
    torch.save(net.state_dict(),path.with_suffix('.pt'))
    save_graph(net,path)

def save_graph(net,path):
    from onnx import helper as h,TensorProto as T,numpy_helper as nh,checker,save
    import torch
    nodes=[]; init=[];name='scene'
    for i in range(0,len(net),3):
        conv=net[i]
        last=i==len(net)-1
        if not last:conv=torch.nn.utils.fuse_conv_bn_eval(conv,net[i+1])
        w,b='w'+str(i),'b'+str(i)
        init.extend([nh.from_array(conv.weight.detach().numpy(),w),nh.from_array(conv.bias.detach().numpy(),b)])
        out='heat' if last else 'z'+str(i)
        nodes.append(h.make_node('Conv',[name,w,b],[out],kernel_shape=list(conv.kernel_size),pads=list(conv.padding)*2,strides=list(conv.stride)))
        name=out
        if not last:
            name='relu'+str(i)
            nodes.append(h.make_node('Relu',[out],[name]))
    g=h.make_graph(nodes,'OneLook',[h.make_tensor_value_info('scene',T.FLOAT,[1,6,96,160])],
         [h.make_tensor_value_info('heat',T.FLOAT,[1,1,24,40])],init)
    model=h.make_model(g,opset_imports=[h.make_opsetid('',13)],ir_version=8)
    checker.check_model(model);save(model,str(path.with_suffix('.onnx')))

if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]))
