from station_core import Station, np, ROOT, Refusal,first_view,inspect,require
from scenes import create,photo,population
import json,hashlib

def run():
    rows=[r for r in population(712) if r[0]=='complete']
    assert len(rows)==20
    tests=[];s=Station()
    for i,r in enumerate(rows):
        a=create(r,'rail');frame=photo(a,[0,1,2,3])
        rest=inspect(frame)
        direct,_=s.visible(frame,r[1])
        j=i%4;k=(j+1)%4
        for name in ['stable','slip','swap']:
            d,e,w,t,*other=a
            d=d.copy();t=t.copy()
            if name=='slip':d[j]=d[k]
            if name=='swap':d[[j,k]]=d[[k,j]];t[[j,k]]=t[[k,j]]
            first=photo((d,e,w,t,*other))
            attempt=dict(id=i,kind=name,direct=bool(direct),tags=False,station=False,reason=None)
            try:
                f=first_view(first)
                require(f.tags==rest.tags,'changed tag')
                require(np.max(np.linalg.norm(f.centers-rest.centers,axis=2))<3.5,'moved marker')
                require(np.max(np.linalg.norm(f.corners-rest.corners,axis=1))<18,'moved board')
                attempt['tags']=bool(direct)
            except Refusal:pass
            try:
                s.start(first,r[1],whole=True)
                yes,p=s.finish(frame,r[1]);attempt['station']=bool(yes)
            except Refusal as ex:attempt['reason']=str(ex)
            tests.append(attempt)
    summary={}
    for name in ('stable','slip','swap'):
        group=[r for r in tests if r['kind']==name]
        summary[name]={k:sum(int(r[k]) for r in group) for k in ['direct','tags','station']}
        summary[name]['refused']=sum(r['reason'] is not None for r in group)
    print(summary,flush=True)
    return dict(summary=summary,cases=tests,development_only=True,
        plan_sha256=hashlib.sha256((ROOT/'continuity_plan.md').read_bytes()).hexdigest())

if __name__=='__main__':
    with (ROOT/'continuity_demo.json').open('x') as f:json.dump(run(),f,indent=1)
