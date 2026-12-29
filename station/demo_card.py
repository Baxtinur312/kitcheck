from PIL import Image,ImageDraw,ImageFont
from app import demo_before,demo_after
from station_core import ROOT,Station,np

def make():
    paper='#F2F5F3';ink='#102D36';muted='#415C63';teal='#00685B';orange='#904214'
    page=Image.new('RGB',(1800,1260),paper)
    draw=ImageDraw.Draw(page)
    def txt(x,y,s,size,color=ink,b=False,anchor='la'):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',size)
        draw.text((x,y),s,font=font,fill=color,anchor=anchor)
    def img(frame,x,y,w):
        a=Image.fromarray(frame[:,:,::-1])
        page.paste(a.resize((w,round(w*300/816)),Image.Resampling.LANCZOS),(x,y))
    def line(y):draw.line((78,y,1722,y),fill='#C1D0CE',width=2)
    draw.rectangle((0,0,1800,219),fill=ink)
    txt(78,46,'KITCHECK     /     VISION',27,'#90DFCA',True)
    txt(1722,46,'SIMULATION    /    NO LIVE CAMERA',25,'#C2DAD9',True,'ra')
    txt(75,94,'Same final photo. Three different histories.',66,'white',True)
    txt(78,260,'01    /    Before lifting the cover',35,ink,True)
    txt(1722,265,'Expected labels:   1, 3, 5, 7',31,muted,False,'ra')
    results=[]
    for i,(name,title,desc) in enumerate([
        ('row match','A    Original row','The same four slips stay in place.'),
        ('row change','B    Replaced label','A second 5 is replaced by a 7.'),
        ('row swap','C    Swapped cards','Cards 3 and 4 trade places.')]):
        before,ids=demo_before(name)
        engine=Station();engine.start(before,ids,whole=True);after=demo_after(name,0)
        results.append(after)
        try:pos,score=engine.finish(after,ids)
        except ValueError:pos=False
        assert pos==(i==0)
        x=78+i*556
        draw.rounded_rectangle((x,330,x+532,765),22,fill='white')
        txt(x+22,351,title,30,ink,True)
        img(before,x+8,414,516)
        if i:
            draw.rounded_rectangle((x+(364 if i==1 else 265),424,x+459,572),9,outline='#C0662C',width=4)
        txt(x+22,628,desc,25,muted)
        color=teal if pos else orange
        draw.rounded_rectangle((x+20,689,x+512,745),12,fill='#E3F5EC' if pos else '#FFF0DF')
        txt(x+36,700,'Possible label match' if pos else 'Manual check',27,color,True)
    assert all(np.array_equal(results[0],f) for f in results)
    line(800)
    txt(78,834,'02    /    The identical final photo',35,ink,True)
    img(results[0],78,912,710)
    txt(854,917,'All three rows now read 1, 3, 5, 7.',37,teal,True)
    txt(854,988,'The camera checks what stayed visible while the',32)
    txt(854,1032,'cover moved. In B the ink changed. In C the tray',32)
    txt(854,1076,'markers moved. Both need a fresh check.',32)
    txt(854,1164,'Advisory only. The camera cannot see the contents.',26,muted)
    txt(78,1212,'Software examples using modified MNIST digits, Y. LeCun and C. Cortes, CC BY-SA 3.0.   https://keras.io/api/datasets/mnist/',22,muted)
    page.save(ROOT/'KitCheck-Demo.png')
if __name__=='__main__':make()
