from fitting import *
import reader
def vary(X,rng):
    out=[]
    for a in X:
        s=rng.uniform(.89,1.49)
        m=cv.getRotationMatrix2D((15.5,15.5),rng.uniform(-10,10),s)
        m[0,0]*=rng.uniform(.91,1.09)
        m[:,2]+=(rng.uniform(-1.7,1.7,2))
        b=cv.warpAffine(a,m,(32,32))
        choice=rng.integers(7)
        if choice==0:b=cv.erode(b,np.ones((2,2),'u1'))
        if choice==1:b=cv.dilate(b,np.ones((2,2),'u1'))
        if choice==2:b=cv.GaussianBlur(b,(3,3),.7)
        if choice==3:b=(b>.4).astype('f')
        b=b*rng.uniform(.78,1.08)+np.linspace(0,rng.uniform(0,.23),32)[None]
        out.append(np.clip(b,0,1))
    return np.asarray(out,'f')

def run():
    import torch
    torch.manual_seed(887);torch.set_num_threads(2);rng=np.random.default_rng(887)
    X,Y=data(0,6000);C,y=data(6000,8000)
    net=build().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.00013)
    for e in range(30):
        x=overlay(vary(X,rng) if e%5!=0 else X,rng,.75)
        net.train()
        for batch in np.array_split(rng.permutation(len(X)),90):
            pred=net(torch.from_numpy(x[batch]).contiguous(memory_format=torch.channels_last)).flatten(1)
            loss=torch.nn.functional.cross_entropy(pred,torch.from_numpy(Y[batch]))
            opt.zero_grad();loss.backward();opt.step()
        schedule.step()
        if e%5==0:print('robust fit',e+1,float(loss.detach()),flush=True)
    folder=HERE/'robust';folder.mkdir(exist_ok=True)
    reader.R=folder
    net.eval();export(net);model=net_session();stats={}
    for name,z in [('masked',overlay(vary(C,rng),rng)),('clear',clean(vary(C,rng)))]:
        v=forward(model,z).astype(float)
        def cost(t):return float((logsumexp(v/t,axis=1)-v[np.arange(len(y)),y]/t).mean())
        temp=float(min(np.geomspace(.03,5,121),key=cost))
        stats[name]=dict(temp=temp,accuracy=float((v.argmax(1)==y).mean()))
    print(stats)
    (folder/'fit.json').write_text(json.dumps(dict(cnn=stats),indent=2))
    reader.R=HERE
if __name__=='__main__':run()
