import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,cv2 as cv,time,json,subprocess,sys,itertools,hashlib
from pathlib import Path
import onnxruntime as ort
from scipy.special import softmax,logsumexp
cv.setNumThreads(1)
R=Path(__file__).resolve().parent
P=np.array(list(itertools.permutations(range(4))))

def load_uci(name):
    raw=subprocess.check_output(['gzip','-dc',str(R/name)]).splitlines()[21:]
    assert len(raw)%33==0
    y=np.array([int(i) for i in raw[32::33]])
    x=np.frombuffer(b''.join(b''.join(raw[j:j+32]) for j in range(0,len(raw),33)),dtype='u1')
    x=x.reshape(-1,32,32).astype('f')-48
    assert x.min()==0 and x.max()==1 and len(x)==len(y)
    return x,y

def overlay(x,rng,p=1.0):
    v=np.ones_like(x)
    for i in range(len(x)):
        if rng.random()>=p:continue
        edge=int(rng.integers(4));w=int(rng.integers(11,20))
        if edge==0:v[i,:w]=0
        if edge==1:v[i,-w:]=0
        if edge==2:v[i,:,:w]=0
        if edge==3:v[i,:,-w:]=0
    return np.stack([x*v,v],1)

def clean(x):return np.stack([x,np.ones_like(x)],1)
def pool(x):return x.reshape(*x.shape[:-2],8,4,8,4).mean(axis=(-1,-3))
def features(x):return pool(x).reshape(len(x),-1)

def kits(y,seed):
    rng=np.random.default_rng(seed)
    pools=[list(rng.permutation(np.where(y==i)[0])) for i in range(10)]
    rows=[]
    while sum(bool(p) for p in pools)>=4:
        ids=sorted(rng.permutation(10),key=lambda i:-len(pools[i]))[:4]
        rows.append([pools[i].pop() for i in rng.permutation(ids)])
    a=np.array(rows);assert len(np.unique(a))==a.size
    return a,rng

def build():
    import torch.nn as nn
    layers=[];c=2
    for n,stride in [(16,1),(20,2),(28,1),(32,2),(40,1),(56,2),(64,1)]:
        layers+=[nn.Conv2d(c,n,3,stride=stride,padding=1,bias=False),nn.BatchNorm2d(n),nn.ReLU()]
        c=n
    return nn.Sequential(*layers,nn.Conv2d(c,10,4))

def export(net):
    from onnx import helper as h,TensorProto as T,numpy_helper as nh,checker,save
    import torch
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
    graph=h.make_graph(nodes,'RailReader',[h.make_tensor_value_info('crop',T.FLOAT,[1,2,32,32])],
         [h.make_tensor_value_info('read',T.FLOAT,[1,10,1,1])],weights)
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',13)],ir_version=8)
    checker.check_model(model);save(model,str(R/'rail.onnx'))

def net_session(name='rail'):
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    return ort.InferenceSession(str(R/(name+'.onnx')),opts,providers=['CPUExecutionProvider'])

def forward(net,batch):
    return np.stack([net.run(None,{'crop':z[None].astype('f')})[0].ravel() for z in batch])

class Readers:
    def __init__(self):
        self.net=net_session()
        z=np.load(R/'baselines.npz');self.w=z['w'];self.bias=z['bias'];self.bank=z['bank'];self.y=z['y']
    def predict(self,inputs):
        raw=forward(self.net,inputs)
        linear=features(inputs)@self.w.T+self.bias
        template=np.empty_like(linear)
        masks,ix=np.unique(inputs[:,1].reshape(len(inputs),-1),axis=0,return_inverse=True)
        for t,m in enumerate(masks):
            bank=pool(self.bank*m.reshape(32,32)).reshape(len(self.bank),64)
            q=pool(inputs[ix==t,0]).reshape(-1,64)
            d=(q*q).sum(1,keepdims=True)+(bank*bank).sum(1)-2*q@bank.T
            template[ix==t]=np.stack([-np.partition(d[:,self.y==a],2,axis=1)[:,:3].mean(1) for a in range(10)],1)
        return dict(cnn=raw,linear=linear,template=template)

def aug(x,rng):
    out=[]
    for a in x:
        m=cv.getRotationMatrix2D((15.5,15.5),rng.uniform(-9,9),rng.uniform(.93,1.07))
        m[:,2]+=rng.uniform(-1.2,1.2,2)
        out.append(cv.warpAffine(a,m,(32,32)))
    return np.array(out)

def train():
    import torch
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(2);torch.manual_seed(4103)
    x,y=load_uci('train.Z');assert len(y)==1934
    rng=np.random.default_rng(4103)
    order=rng.permutation(len(y));cal=order[:320];fit=order[320:]
    X,Y=x[fit],y[fit]
    linx=[features(clean(X))]+[features(overlay(X,rng)) for _ in range(14)]
    lr=LogisticRegression(max_iter=400,C=1.0).fit(np.vstack(linx),np.tile(Y,len(linx)))
    np.savez_compressed(R/'baselines.npz',w=lr.coef_,bias=lr.intercept_,bank=X,y=Y)
    net=build().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,26,eta_min=.0002)
    st=time.perf_counter()
    for e in range(26):
        net.train()
        crops=overlay(aug(X,rng) if e%3 else X,rng,.76)
        for part in np.array_split(rng.permutation(len(Y)),26):
            inp=torch.tensor(crops[part]).contiguous(memory_format=torch.channels_last)
            z=net(inp).flatten(1)
            loss=torch.nn.functional.cross_entropy(z,torch.tensor(Y[part]))
            opt.zero_grad();loss.backward();opt.step()
        sched.step()
        if e%5==0:print(e,loss.item(),round(time.perf_counter()-st,2),flush=True)
    net.eval();export(net)
    val=np.concatenate([clean(x[cal]),overlay(x[cal],rng),overlay(x[cal],rng)])
    yy=np.tile(y[cal],3)
    methods=Readers().predict(val)
    with torch.inference_mode():
        orig=np.vstack([net(torch.from_numpy(r)).flatten(1).numpy() for r in np.array_split(val,16)])
    stats={'fit':len(fit),'calibration':len(cal),'params':sum(p.numel() for p in net.parameters()),
       'max_logit_difference':float(np.max(np.abs(orig-methods['cnn']))),
       'same_top':int((orig.argmax(1)==methods['cnn'].argmax(1)).sum()),'crops':len(yy)}
    for k,z in methods.items():
        def cost(t):return (logsumexp(z/t,axis=1)-z[np.arange(len(yy)),yy]/t).mean()
        temp=float(min(np.geomspace(.03,5,121),key=cost));hit=z.argmax(1)==yy
        stats[k]={'temp':temp,'clean':float(hit[:len(cal)].mean()),'partial':float(hit[len(cal):].mean())}
    (R/'fit.json').write_text(json.dumps(stats,indent=1));print(stats,flush=True)

def distribution(logits,ids):
    z=logits[:,ids];known=softmax(z,axis=1)
    p=softmax(z[np.arange(4),P].sum(1))
    members=np.eye(4)[P]
    marginal=(p[:,None,None]*members).sum(0)
    value=(p[:,None,None]*members).max(0).sum(1)
    return p,known,marginal,value

def act(logits,ids):
    p,known,marginal,value=distribution(logits,ids)
    def uncertain(z):return int((-(z*np.log(z+1e-20)).sum(1)).argmax())
    return dict(chosen=int(value.argmax()),first=0,entropy=uncertain(known),marginal=uncertain(marginal))

def decide(logits,ids,rank=None,read=None):
    z=logits.copy()
    if rank is not None:z[rank]=read
    p=distribution(z,ids)[0]
    order=ids[P[p.argmax()]]
    return dict(order=order.tolist(),mass=float(p.max()),advice=bool(rank is not None and p.max()>=.99 and read.argmax()==order[rank]))

if __name__=='__main__':train()
