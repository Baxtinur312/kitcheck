from workbench import *
from tempfile import TemporaryDirectory
def test():
    assert len(STATES)==744 and np.allclose(np.exp(PRIOR).sum(),1)
    ids=[1,3,5,7]
    for j in range(4):
        z=np.zeros((4,10));z[np.arange(4),ids]=100
        assert complete(z,ids)>.999
        z[j]=0.;assert acquisition(z,ids,np.ones((4,32,32)))['chosen']==j
        assert update(z,ids,j,np.eye(10)[9]*100)<.001
    for img,clear in [(np.zeros((90,90,3),'u1'),True),(np.full((96,96,3),255,'u1'),False),
       (np.full((96,96,3),255,'u1'),True),(np.zeros((12,12,3),'u1'),False)]:
        try:crop(img,clear)
        except ValueError:pass
        else:raise RuntimeError('Expected a rejected input')
    def command(args,code=0):
        r=subprocess.run([sys.executable,'-B',str(R/'workbench.py'),*args],capture_output=True,text=True)
        assert r.returncode==code,(r.stdout,r.stderr)
        return r.stdout
    a=np.load(R/'example.npz')
    with TemporaryDirectory() as td:
        root=Path(td)
        for k in ['complete','duplicate','outside']:
            x=a[k];ticket=root/(k+'.json');strip=root/'strip.png';square=root/'square.png'
            im=np.hstack([render(u,i,i+13) for i,u in enumerate(x)])
            assert cv.imwrite(str(strip),im)
            assert 'Uncover' in command(['ask',str(strip),'--ids','1357','--ticket',str(ticket)])
            j=json.loads(ticket.read_text())['slot']-1
            assert cv.imwrite(str(square),render(x[j],0,0))
            args=['read',str(square),'--ticket',str(ticket)]
            out=command(args)
            assert ('CONSISTENT' if k=='complete' else 'MANUAL CHECK') in out
            assert 'MANUAL CHECK' in command(args,2)
        assert 'MANUAL CHECK' in command(['ask',str(strip),'--ids','1157','--ticket',str(root/'bad.json')],2)
    print('PASS: state probabilities, four query positions, rejected photos, both CLI stages, three fixtures, duplicate list rejection, one-use tickets.')
if __name__=='__main__':test()
