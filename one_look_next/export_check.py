from track import *
import onnx,torch
from onnxruntime.quantization import quantize_static,QuantFormat,QuantType,CalibrationDataReader
torch.set_num_threads(1)

def inputs(key,each):
    with np.load(ROOT/'dev'/(key+'.npz')) as z:
        frames=z['frames'];b=z['boxes'].astype('f')*S
        center,diam,color=geom(frames[0],b)
        mat=affine(center,diam)
        for t in z['ticks'][1:] if each else z['ticks'][[0,len(z['ticks'])//2,-1]]:
            x=view(frames[t],mat,color).transpose(2,0,1)[None].copy()
            yield {'scene':x}

class Cal(CalibrationDataReader):
    def __init__(self):
        self.it=(x for k in ids() for x in inputs(k,False))
    def get_next(self):return next(self.it,None)

def check():
    path=ROOT/'detector.onnx'
    graph=onnx.load(str(path));onnx.checker.check_model(graph)
    g=onnx.shape_inference.infer_shapes(graph).graph
    assert set(n.op_type for n in g.node)=={'Conv','Relu'}
    for v in list(g.input)+list(g.value_info)+list(g.output):
        d=[a.dim_value for a in v.type.tensor_type.shape.dim]
        assert len(d)==4 and 0<min(d) and d[1]<32768 and max(d[2:])<8192
    for n in g.node:
        if n.op_type=='Conv':
            attr={a.name:list(a.ints) for a in n.attribute}
            assert max(attr['pads'])<64 and max(attr['strides'])<16 and max(attr['kernel_shape'])<16
            assert n.input[1] in {w.name for w in g.initializer}
    net=build()
    net.load_state_dict(torch.load(ROOT/'detector.pt',map_location='cpu',weights_only=True));net.eval()
    quantize_static(str(path),str(ROOT/'cpu_int8.onnx'),Cal(),quant_format=QuantFormat.QDQ,
         activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,
         calibration_providers=['CPUExecutionProvider'])
    full=session('detector');small=session('cpu_int8')
    rows=[]
    with torch.inference_mode():
        for k in (ROOT/'train_ids.txt').read_text().splitlines():
            for inp in inputs(k,True):
                a=net(torch.from_numpy(inp['scene'])).numpy()
                t=time.perf_counter();b=full.run(None,inp)[0];u=time.perf_counter();c=small.run(None,inp)[0];v=time.perf_counter()
                rows.append((abs(a-b).max(),a.argmax()==b.argmax(),b.argmax()==c.argmax(),
                       abs(expit(b)-expit(c)).mean(),(u-t)*1000,(v-u)*1000))
    r=np.array(rows)
    stats=dict(parameters=sum(x.numel() for x in net.parameters()),input=[1,6,96,160],output=[1,1,24,40],
        op_counts={op:sum(n.op_type==op for n in g.node) for op in ['Conv','Relu']},
        float_bytes=path.stat().st_size,int8_bytes=(ROOT/'cpu_int8.onnx').stat().st_size,
        frames=len(rows),max_float_logit_error=float(r[:,0].max()),same_float_top=int(r[:,1].sum()),
        same_quant_top=int(r[:,2].sum()),mean_quant_sigmoid_error=float(r[:,3].mean()),
        cpu_median_ms_float_quant=np.median(r[:,4:],0).tolist(),cpu_p95_ms_float_quant=np.percentile(r[:,4:],95,axis=0).tolist(),
        hardware='CPU inference only; no DX-COM compile, NPU run or Pi power measurement')
    print(json.dumps(stats,indent=2))
    (ROOT/'export_check.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':check()
