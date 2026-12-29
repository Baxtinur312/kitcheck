from station_core import np,cv,ROOT,Station,demo_before,demo_after
import station_core as sc
import argparse,json,time,platform,hashlib
from pathlib import Path
DIR=ROOT/'board_inputs'
CONFIG=ROOT/'dxcom.json'

def pack(a):
    if a.shape!=(1,3,32,32) or not np.isfinite(a).all():raise ValueError('Invalid reader input')
    return np.ascontiguousarray((a[0].transpose(1,2,0).clip(0,1)*255).round().astype('u1'))

def unpack(b):
    return np.ascontiguousarray(b.transpose(2,0,1)[None].astype('f')/255)

def prepare():
    from scenes import create,population,photo
    DIR.mkdir(exist_ok=False)
    for folder in ['calibrate','probe']:(DIR/folder).mkdir()
    ref=[];slots=[];rng=np.random.default_rng(931);net=sc.open_net('station.onnx')
    for i,row in enumerate(population(712)):
        s=create(row,'heavy' if i%2 else 'rail')
        try: pair=[sc.first_view(photo(s)),sc.inspect(photo(s,[0,1,2,3]))]
        except sc.Refusal:continue
        for j,f in enumerate(pair):
            slots.extend(sc.encode(sc.views(f,range(4),bool(j))[int(rng.integers(5))]))
        if len(slots)>=192:break
    assert len(slots)==192
    for i,a in enumerate(slots):
        b=pack(a[None])
        p=DIR/('calibrate' if i<128 else 'probe')/f'{i:03}.png'
        assert cv.imwrite(str(p),b) and np.array_equal(b,cv.imread(str(p)))
        if i>=128:
            raw=net.run(None,{'crop':a[None]})[0].ravel()
            z=net.run(None,{'crop':unpack(b)})[0].ravel()
            ref.append(dict(file=p.name,logits=z.tolist(),float_top=int(raw.argmax())))
    cfg={'inputs':{'crop':[1,3,32,32]},'calibration_method':'ema','calibration_num':128,
          'default_loader':{'dataset_path':'./board_inputs/calibrate','file_extensions':['png'],
              'preprocessings':[{'div':{'x':255}},{'transpose':{'axis':[2,0,1]}},{'expandDim':{'axis':0}}]}}
    with CONFIG.open('x') as f:json.dump(cfg,f,indent=2)
    with (DIR/'reference.json').open('x') as f:json.dump(ref,f)

def validate():
    c=json.loads(CONFIG.read_text())
    if c['inputs']!={'crop':[1,3,32,32]} or c['default_loader']['preprocessings']!=[
        {'div':{'x':255}},{'transpose':{'axis':[2,0,1]}},{'expandDim':{'axis':0}}]:raise ValueError('Bad configuration')
    sig=set()
    for p in DIR.glob('*/*.png'):
        b=cv.imread(str(p))
        if b.shape!=(32,32,3) or not np.array_equal(b,pack(unpack(b))):raise ValueError('Packing failed')
        sig.add(hashlib.sha256(b.tobytes()).hexdigest())
    if len(sig)!=192 or len(list((DIR/'calibrate').glob('*.png')))!=128:raise ValueError('Missing samples')

class Device:
    def __init__(self,path):
        if not Path(path).is_file():raise FileNotFoundError('Use a local compiled .dxnn model')
        from dx_engine import InferenceEngine
        self.engine=InferenceEngine(str(path))
        if self.engine.get_input_size()!=3072:raise ValueError('Expected one uint8 HWC crop')
    def run(self,outputs,inputs):
        buf=pack(inputs['crop']).reshape(-1)
        result=self.engine.run([buf])
        if len(result)!=1:raise ValueError('Expected one output')
        z=np.asarray(result[0])
        if z.size!=10 or z.dtype.kind!='f' or not np.isfinite(z).all():
            raise ValueError('Need ten finite dequantized logits; inspect DXNN export')
        return [z.copy().astype('f').reshape(1,10,1,1)]

def compare(engine):
    probes=json.loads((DIR/'reference.json').read_text())
    if len(probes)!=64:raise ValueError('Missing probes')
    errors=[];correct=0;packing=0;cos=[]
    for p in probes:
        x=unpack(cv.imread(str(DIR/'probe'/p['file'])))
        z=engine.run(None,{'crop':x})[0].ravel().astype(float)
        ref=np.array(p['logits'])
        packing+=int(ref.argmax()==p['float_top'])
        correct+=int(z.argmax()==ref.argmax())
        errors.extend(abs(z-ref).tolist())
        cos.append(np.dot(z,ref)/(np.linalg.norm(z)*np.linalg.norm(ref)+1e-10))
    return dict(probes=len(probes),packing_preserves_top=packing,same_top=correct,
                median_cosine=float(np.median(cos)),mean_logit_error=float(np.mean(errors)))

def checked_station(path):
    validate()
    net=Device(path);e=compare(net)
    print('DX-RT probe, not a placement report:',e)
    if e['same_top']<63 or e['median_cosine']<.99 or e['mean_logit_error']>.65:
        raise RuntimeError('Device parity failed. Do not demonstrate.')
    s=Station();s.reader.net=net
    return s

def timing(s):
    tests=[]
    for name in ('complete','duplicate','row match','row duplicate'):
        a,ids=demo_before(name);whole=name.startswith('row')
        i=s.start(a,ids,whole=whole);b=demo_after(name,i)
        tests.append((a,b,ids,i,whole))
    s.reset()
    raw={'before':[],'second_one':[],'second_whole':[],'direct':[]}
    for t in range(108):
        a,b,ids,i,whole=tests[t%4]
        t0=time.perf_counter()
        chosen=s.start(a,ids,whole=whole)
        t1=time.perf_counter()
        if i!=chosen:raise RuntimeError('Inconsistent prompts')
        s.finish(b,ids)
        t2=time.perf_counter()
        if whole:s.visible(b,ids)
        t3=time.perf_counter()
        if t>=8:
            raw['before'].append((t1-t0)*1000)
            raw['second_whole' if whole else 'second_one'].append((t2-t1)*1000)
            if whole:raw['direct'].append((t3-t2)*1000)
    return {k:dict(n=len(v),median_ms=round(float(np.median(v)),3),
                   p95_ms=round(float(np.percentile(v,95)),3)) for k,v in raw.items()}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare',action='store_true',help='Initial builder only; requires raw development inputs')
    ap.add_argument('--dxnn',type=Path)
    ap.add_argument('--save',type=Path)
    args=ap.parse_args()
    if args.prepare:prepare()
    validate()
    s=checked_station(args.dxnn) if args.dxnn else Station()
    result=dict(hardware=platform.machine(),engine='DX-RT candidate' if args.dxnn else 'ONNX Runtime CPU only',
                model=hashlib.sha256((args.dxnn or ROOT/'station.onnx').read_bytes()).hexdigest(),
                comparison=compare(s.reader.net),fixture_processing=timing(s))
    print(json.dumps(result,indent=2))
    if args.save:
        with args.save.open('x') as f:json.dump(result,f,indent=2)
