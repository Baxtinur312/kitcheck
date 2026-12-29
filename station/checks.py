from station_core import *
from unittest.mock import patch
from collections import Counter

def controls():
    s=Station()
    counts=Counter()
    for kind in ['complete','duplicate','ambiguous']:
        for shift in range(4):
            before,ids=demo_before(kind)
            def roll(a):
                b=a.copy()
                for j,x in enumerate(LEFT):
                    u=LEFT[(j+shift)%4]
                    b[:,x-8:x+128]=a[:,u-8:u+128]
                return b
            first=roll(before)
            j=s.start(first,ids)-1
            opened=roll(demo_after(kind,(j+shift)%4+1))
            x=LEFT[j];other=(j+1)%4;y=LEFT[other]
            def blank(a,col):
                a[116:236,x:x+120]=col
                return a
            def swap(a):
                tmp=a[:,x:x+120].copy()
                a[:,x:x+120]=a[:,y:y+120]
                a[:,y:y+120]=tmp
                return a
            def cover_change(a):
                a[116:236,y:y+120]=np.rot90(a[116:236,y:y+120]).copy()
                return a
            def new_digit(a):
                with np.load(ROOT/'rehearsal.npz') as data:
                    new=data['complete'][3 if kind=='duplicate' else (j+shift+1)%4]
                if kind=='duplicate' and (j+shift)%4==3:counts['corrected_fault_challenges']+=1
                a[116:236,x:x+120]=render([new]*4,[0]*4,[0]*4)[116:236,LEFT[0]:LEFT[0]+120]
                return a
            missing=opened.copy();missing[:100,x:x+120]=255
            damaged=opened.copy();damaged[:90,:90]=245
            moved=opened.copy();moved[12:98,x:x+120]=np.roll(moved[12:98,x:x+120],11,axis=1)
            pair=opened.copy();all_clear=roll(demo_after('uncover all',1))
            pair[116:236,y:y+120]=all_clear[116:236,y:y+120]
            examples={'unchanged':first,'wrong slot':roll(demo_after(kind,(other+shift)%4+1)),
                    'two slots':pair,'all instead of one':all_clear,'detached crop':opened[116:236,x:x+120],
                    'marker absent':missing,'missing corner':damaged,'tray movement':moved,
                    'tray swap':swap(opened.copy()),'other label rotated':cover_change(opened.copy()),
                    'blank':blank(opened.copy(),245),'washout':blank(opened.copy(),255),
                    'color obstruction':blank(opened.copy(),(112,152,204)),
                    'replacement writing':new_digit(opened.copy()),'misalignment':np.roll(opened,26,axis=1),
                    'list changed':opened,'timeout':opened,'partial instead of row':opened}
            for name,img in examples.items():
                s.start(first,ids,whole=name=='partial instead of row')
                stamp=time.monotonic()+(50 if name=='timeout' else 0)
                try:
                    with patch('station_core.time.monotonic',return_value=stamp):
                        s.finish(img,'1358' if name=='list changed' else ids)
                except Refusal:counts[name]+=1
                else:raise AssertionError((name,kind,shift,j))
                try:s.finish(opened,ids)
                except Refusal as e:
                    assert 'No active' in str(e)
                    counts['retry after refusal']+=1
                else:raise AssertionError('reused ticket')
            s.start(first,ids)
            s.finish(opened,ids)
            try:s.finish(opened,ids)
            except Refusal as e:
                assert 'No active' in str(e)
                counts['retry after result']+=1
            else:raise AssertionError('repeated ticket')
    return dict(counts)

def multiple():
    from scenes import photo,create,population
    outcomes=Counter();s=Station()
    for row in population(999):
        actual=set(row[2])
        if len(actual)!=4:continue
        ids=''.join(map(str,sorted(actual)[:2]+sorted(set(range(10))-actual)[:2]))
        a=create(row,'rail')
        for whole in [False,True]:
            prefix='whole' if whole else 'one'
            outcomes[prefix+'_n']+=1
            try:
                i=s.start(photo(a),ids,whole=whole)
                yes,p=s.finish(photo(a,list(range(4)) if whole else [i-1]),ids)
                outcomes[prefix+'_suggestions']+=int(yes)
                outcomes[prefix+'_binary_faults_detected']+=int(p<.5)
            except Refusal:outcomes[prefix+'_refusals']+=1
    return dict(outcomes)

if __name__=='__main__':
    g=controls();print(g,flush=True)
    if '--dev' in sys.argv:
        m=multiple();print(m)
        with (ROOT/'controls.json').open('x') as f:json.dump(dict(guards=g,two_outside=m),f,indent=2)
