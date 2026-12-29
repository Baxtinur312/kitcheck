from station_core import carrier, LEFT,ROOT,TAGS,register,np,cv
from PIL import Image,ImageDraw,ImageFont

def make():
    page=Image.new('RGB',(2970,2100),'white')
    d=ImageDraw.Draw(page)
    black='#142F3B';sub='#3B5260';teal='#006D66';color=(25,71,205)
    def text(x,y,s,n=35,c=black,bold=False,anchor='la'):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        d.text((x,y),s,font=font,fill=c,anchor=anchor)
    def rule(y):d.line((165,y,2805,y),fill='#B6C7C9',width=3)
    text(165,107,'KitCheck',62,black,True)
    text(556,124,'/   Four-label camera guide',43,sub)
    text(2805,128,'A4   /   LANDSCAPE   /   COLOR',31,teal,True,'ra')
    rule(208)
    x0,y0=261,257
    b=carrier(scale=3)
    page.paste(Image.fromarray(b[:,:,::-1]),(x0,y0))
    def dashed(x1,y1,x2,y2):
        for x in range(x1,x2,23):
            for y in [y1,y2]:d.line((x,y,min(x+12,x2),y),fill='#98ACB3',width=2)
        for y in range(y1,y2,23):
            for x in [x1,x2]:d.line((x,y,x,min(y+12,y2)),fill='#98ACB3',width=2)
    for x in LEFT:dashed(x0+3*(x-12),y0+24,x0+3*(x+132),y0+750)
    rule(1190)
    text(165,1230,'01   /   Prepare the cards',39,teal,True)
    text(1510,1230,'02   /   Lift the blue cover',39,teal,True)
    text(165,1301,'Write one black digit inside each square, about 25 mm tall.',36,sub)
    text(165,1355,'Keep its small marker attached. Keep the four corner markers',36,sub)
    text(165,1409,'fixed. Frame the entire guide upright, with no hands in view.',36,sub)
    text(1510,1301,'Cut out the blue strip. Align both ends with the outer',36,sub)
    text(1510,1355,'edges of the label squares. Cover the top third of each',36,sub)
    text(1510,1409,'digit window, not the markers. Follow the screen prompt.',36,sub)
    x1=x0+3*LEFT[0];x2=x0+3*(LEFT[-1]+120)
    d.rectangle((x1,1535,x2-1,1654),fill=color)
    for x in LEFT[1:]:
        j=x0+3*(x-18)
        for y in [1508,1659]:d.line((j,y,j,y+20),fill=sub,width=3)
    text(1485,1710,'Whole row: keep the strip intact.    /    One slot: divide at the three pairs of ticks.',36,black,True,'ma')
    rule(1822)
    text(165,1875,'For the swap test, print a second copy. Cut along the dotted lines and overlay the four cards on the base.',35,sub)
    text(165,1932,'Use non-critical examples only. This guide does not verify what is inside a kit.',34,sub)
    d.line((2305,1965,2805,1965),fill=black,width=4)
    for x in (2305,2805):d.line((x,1952,x,1978),fill=black,width=4)
    text(2555,1910,'50 mm at full size',31,teal,False,'ma')
    p=ROOT/'KitCheck-Carrier.png'
    page.save(p,dpi=(254,254))
    small=cv.resize(cv.imread(str(p)),(1280,905),interpolation=cv.INTER_AREA)
    _,tags,_,_=register(small)
    assert tags==TAGS
    print('All eight markers recognized in a digital downsample. Physical printing untested.')

if __name__=='__main__':make()
