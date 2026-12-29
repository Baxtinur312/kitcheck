import station_core as sc
from station_core import np,cv,ROOT,MIX,task
import reader, time, json
import torch
import torch.nn as nn

def train_only():
    x,y=task.data(0,6000)
    reader.R=MIX.parent
    try: a,b=reader.load_uci('train.Z')
    finally: reader.R=MIX
    assert len(b)==1934
    ix=np.random.default_rng(250).permutation(len(b))[320:]
    z=np.zeros_like(a[ix])
    z[:,4:27,4:27]=np.stack([cv.resize(u,(23,23),interpolation=cv.INTER_AREA) for u in a[ix]])
    return np.vstack((x,z)),np.concatenate((y,b[ix]))

def augment(x,rng):
    out=[]
    for a in x:
        m=cv.getRotationMatrix2D((15.5,15.5),rng.uniform(-12,12),rng.uniform(.84,1.18))
        m[0,:2]*=rng.uniform(.9,1.11)
        m[:,2]+=rng.normal(0,.85,2)
        b=cv.warpAffine(a,m,(32,32))
        t=rng.random()
        if t<.23:b=cv.erode(b,np.ones((2,2),'u1'))
        elif t<.43:b=cv.dilate(b,np.ones((2,2),'u1'))
        elif t<.57:b=(b>.39).astype('f')
        if rng.random()<.5:b=cv.GaussianBlur(b,(3,3),rng.uniform(.3,.8))
        out.append(b)
    X=np.array(out,'f')
    X*=rng.uniform(.72,1.24,(len(X),1,1))
    X+=rng.normal(0,.021,X.shape).astype('f')
    V=np.ones_like(X)
    for i in range(len(X)):
        if rng.random()<.25:continue
        w=int(rng.integers(7,20))
        a=np.rot90(V[i],int(rng.integers(4)))
        a[:w]=0;a[w]=rng.random()
    return sc.encode(np.stack([np.clip(X,0,1)*V,V],axis=1))

def build():
    layers=[];c=3
    for n,stride in [(24,1),(24,2),(32,1),(40,2),(56,1),(64,2),(80,1)]:
        layers.extend([nn.Conv2d(c,n,3,stride=stride,padding=1,bias=False),
                       nn.BatchNorm2d(n),nn.ReLU()])
        c=n
    return nn.Sequential(*layers,nn.Conv2d(c,10,4))

def export(net):
    from onnx import helper as h,TensorProto as T,numpy_helper as nh,checker,save
    name='crop';nodes=[];weights=[]
    for i in range(0,len(net),3):
        last=i==len(net)-1
        c=net[i] if last else torch.nn.utils.fuse_conv_bn_eval(net[i],net[i+1])
        w,b='w'+str(i),'b'+str(i)
        weights.extend([nh.from_array(c.weight.detach().numpy(),w),nh.from_array(c.bias.detach().numpy(),b)])
        out='read' if last else 'x'+str(i)
        nodes.append(h.make_node('Conv',[name,w,b],[out],kernel_shape=list(c.kernel_size),pads=list(c.padding)*2,strides=list(c.stride)))
        name=out
        if not last:
            name='act'+str(i);nodes.append(h.make_node('Relu',[out],[name]))
    graph=h.make_graph(nodes,'KitCheckReader',[h.make_tensor_value_info('crop',T.FLOAT,[1,3,32,32])],
         [h.make_tensor_value_info('read',T.FLOAT,[1,10,1,1])],weights)
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',13)],ir_version=8)
    checker.check_model(model);save(model,str(ROOT/'station.onnx'))

def fit():
    assert not (ROOT/'station.onnx').exists()
    rng=np.random.default_rng(977);torch.manual_seed(977);torch.set_num_threads(2)
    x,y=train_only();start=time.monotonic()
    net=build().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,36,eta_min=.00016)
    for e in range(36):
        net.train();crops=augment(x,rng)
        for part in np.array_split(rng.permutation(len(y)),92):
            inp=torch.tensor(crops[part]).contiguous(memory_format=torch.channels_last)
            pred=net(inp).flatten(1)
            loss=nn.functional.cross_entropy(pred,torch.tensor(y[part]))
            opt.zero_grad();loss.backward();opt.step()
        sched.step()
        if e%4==0:print('epoch',e+1,'seconds',round(time.monotonic()-start,1),round(float(loss.detach()),3),flush=True)
    net.eval();export(net)
    model=sc.open_net('station.onnx')
    val=augment(task.data(6000,6360)[0],rng)
    with torch.inference_mode():
        orig=np.vstack([net(torch.from_numpy(r)).flatten(1).numpy() for r in np.array_split(val,12)])
    onnx=task.forward(model,val)
    stats=dict(seed=977,epochs=36,train_examples=len(y),params=sum(p.numel() for p in net.parameters()),
               torch_onnx_agreement=int((orig.argmax(1)==onnx.argmax(1)).sum()),n=len(val),
               max_logit_difference=float(abs(orig-onnx).max()))
    (ROOT/'train.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':fit()
