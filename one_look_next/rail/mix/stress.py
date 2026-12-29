from workbench import *
import reader
def example():
    x,y=data(6000,8000)
    def batch(digits):
        pools=[list(np.where(y==i)[0]) for i in range(10)]
        return x[[pools[d].pop(0) for d in digits]]
    np.savez_compressed(R/'example.npz',complete=batch([1,3,5,7]),duplicate=batch([1,3,5,5]),outside=batch([1,3,5,9]))
def stress(robust=False):
    reader.R=HERE.parent
    x,y=load_uci('train.Z')
    reader.R=HERE
    rng=np.random.default_rng(824);net=runtime(robust)
    pools=[list(rng.permutation(np.where(y==i)[0])) for i in range(10)]
    kinds=rng.permutation(np.repeat([0,1,2],[180,90,90]))
    out={}
    for k in kinds:
        s=rng.permutation(10);labels=s[:4].copy();original=labels.copy()
        if k==1:
            a,b=rng.choice(4,2,replace=False);labels[a]=labels[b]
        if k==2:labels[rng.integers(4)]=s[rng.integers(4,10)]
        four=x[[pools[i].pop() for i in labels]]
        widths=rng.integers(11,20,4);edges=rng.integers(4,size=4)
        for tag in ['full','framed','perturbed']:
            shapes=four.copy()
            if tag!='full':
                shapes[:]=0
                shapes[:,4:27,4:27]=np.array([cv.resize(u,(23,23),interpolation=cv.INTER_AREA) for u in four])
            d=int(tag=='perturbed')
            strip=np.hstack([render(q,e,w,d) for q,e,w in zip(shapes,edges,widths)])
            rec=out.setdefault(tag,dict(n=0,rejected=0,correct=0,good_advice=0,bad_advice=0))
            rec['n']+=1
            try:
                ticket=start(strip,sorted(original),net)
                result,p=finish(ticket,render(shapes[ticket['slot']-1],0,0,d),net)
                rec['correct']+=int((p>=.5)==(k==0))
                if result=='CONSISTENT':rec['bad_advice' if k else 'good_advice']+=1
            except ValueError:rec['rejected']+=1
    print(out)
    (decision.R/'stress.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    if '--robust' in sys.argv:stress(True)
    else:example();stress()
