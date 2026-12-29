from decision import *
from onnxruntime.quantization import quantize_static,QuantFormat,QuantType,CalibrationDataReader
import onnx
class Feed(CalibrationDataReader):
    def __init__(self):
        x,_=data(0,250)
        views=np.vstack([clean(x),overlay(x,np.random.default_rng(718))])
        self.rows=iter({'crop':a[None]} for a in views)
    def get_next(self):return next(self.rows,None)
def run():
    path=R/'rail.onnx'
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
    quantize_static(str(path),str(R/'cpu_int8.onnx'),Feed(),quant_format=QuantFormat.QDQ,
          activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,
          calibration_providers=['CPUExecutionProvider'])
    net=net_session();small=net_session('cpu_int8')
    x,y=data(6000,8000)
    result={'float_bytes':path.stat().st_size,'int8_bytes':(R/'cpu_int8.onnx').stat().st_size,
            'conv':sum(v.op_type=='Conv' for v in g.node),'relu':sum(v.op_type=='Relu' for v in g.node),
            'device':'CPU only'}
    for tag,inputs in [('masked',overlay(x,np.random.default_rng(573))),('clear',clean(x))]:
        calls=[]
        for a in inputs:
            d={'crop':a[None]};t=time.perf_counter()
            h=net.run(None,d)[0];v=time.perf_counter()
            k=small.run(None,d)[0];u=time.perf_counter()
            calls.append((h.argmax(),k.argmax(),(v-t)*1000,(u-v)*1000))
        f,q,a,b=np.asarray(calls).T
        result[tag]=dict(n=len(f),same_top=int((f==q).sum()),float_hits=int((f==y).sum()),int8_hits=int((q==y).sum()),
                         median_ms_float_quant=[float(np.median(a)),float(np.median(b))])
    (R/'quantcheck.json').write_text(json.dumps(result,indent=1));print(result)
if __name__=='__main__':run()
