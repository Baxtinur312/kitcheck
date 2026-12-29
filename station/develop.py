import station_core as sc
from station_core import np,cv,task,ROOT
from scenes import population,create,photo
from collections import Counter
import json

def simulate():
    for mode in ['rail','heavy']:
        counts=Counter()
        checks=Counter()
        for row in population(712):
            s=create(row,mode)
            try:
                f=sc.first_view(photo(s))
                counts['first']+=1
                for j in [0,1,2,3,4]:
                    opened=[j] if j<4 else list(range(4))
                    try:
                        g=sc.inspect(photo(s,opened))
                        sc.continuity(f,g,opened)
                        counts['good after']+=1
                    except sc.Refusal as e: checks[str(e)]+=1
            except sc.Refusal as e:counts[str(e)]+=1
        print(mode,counts,checks,flush=True)

def calibrate():
    net=sc.open_net('station.onnx')
    collect={False:[],True:[]}
    for seed in [712,840,528,632]:
        for mode in ['rail','heavy']:
            for row in population(seed):
                s=create(row,mode)
                for clear in [False,True]:
                    try: f=sc.inspect(photo(s,list(range(4)) if clear else []))
                    except sc.Refusal:continue
                    xx=sc.views(f,range(4),clear)
                    z=task.forward(net,sc.encode(xx.reshape(-1,2,32,32))).reshape(len(xx),4,10).mean(0)
                    collect[clear].append((z,row[2]))
    temp={}
    for clear in [False,True]:
        z,y=zip(*collect[clear]);z=np.vstack(z).astype(float);y=np.array(y).ravel()
        def loss(t): return float((task.logsumexp(z/t,axis=1)-z[np.arange(len(y)),y]/t).mean())
        best=float(min(np.arange(.60,2.41,.01),key=loss))
        temp['clear' if clear else 'masked']=dict(n=len(y),accuracy=float((z.argmax(1)==y).mean()),
                    temp=round(best,2),logloss=loss(best),uncalibrated=loss(1.0))
    print(temp)
    with (ROOT/'calibration.json').open('x') as h:json.dump(temp,h,indent=2)

def quantize():
    import onnx
    from onnxruntime.quantization import quantize_static,QuantFormat,QuantType,CalibrationDataReader
    class Feed(CalibrationDataReader):
        def __init__(self):
            self.rows=iter(self.generate())
        def generate(self):
            for mode in ['rail','heavy']:
                for row in population(712):
                    for clear in (False,True):
                        try:f=sc.inspect(photo(create(row,mode),list(range(4)) if clear else []))
                        except sc.Refusal:continue
                        x=sc.views(f,range(4),clear)[0]
                        for a in sc.encode(x):yield {'crop':a[None]}
        def get_next(self):return next(self.rows,None)
    path=ROOT/'station.onnx'
    assert not (ROOT/'cpu_qdq.onnx').exists()
    g=onnx.shape_inference.infer_shapes(onnx.load(str(path))).graph
    assert set(n.op_type for n in g.node)=={'Conv','Relu'}
    macs=0
    for v in list(g.input)+list(g.value_info)+list(g.output):
        d=[a.dim_value for a in v.type.tensor_type.shape.dim]
        assert len(d)==4 and 0<min(d) and d[1]<32768 and max(d[2:])<8192
    for n in g.node:
        if n.op_type=='Conv':
            attr={a.name:list(a.ints) for a in n.attribute}
            assert max(attr['pads'])<64 and max(attr['strides'])<16 and max(attr['kernel_shape'])<16
            w=next(v for v in g.initializer if v.name==n.input[1])
            out=next(v for v in list(g.value_info)+list(g.output) if v.name==n.output[0])
            macs+=int(np.prod(w.dims))*int(np.prod([a.dim_value for a in out.type.tensor_type.shape.dim[2:]]))
    quantize_static(str(path),str(ROOT/'cpu_qdq.onnx'),Feed(),quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,
        calibration_providers=['CPUExecutionProvider'])
    result=dict(float_bytes=path.stat().st_size,qdq_bytes=(ROOT/'cpu_qdq.onnx').stat().st_size,
                macs_per_crop=macs,conv=sum(n.op_type=='Conv' for n in g.node),relu=sum(n.op_type=='Relu' for n in g.node))
    print(result)
    with (ROOT/'graph.json').open('x') as h:json.dump(result,h,indent=2)

def fixtures():
    x,y=task.data(6000,6070)
    good=x[[np.where(y==d)[0][1] for d in (1,3,5,7)]]
    bad=good.copy();bad[3]=x[np.where(y==5)[0][2]]
    with (ROOT/'rehearsal.npz').open('xb') as f:np.savez_compressed(f,complete=good,duplicate=bad)

if __name__=='__main__':
    import sys
    {'parser':simulate,'calibrate':calibrate,'quantize':quantize,'fixtures':fixtures}[sys.argv[1]]()
