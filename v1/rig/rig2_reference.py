# reference rig v2 (no outlines). monster(parts,T,pose) -> RGBA
import json,math,random,sys
from PIL import Image
A=json.load(open('/workspace/fleshybits/rigqa/anchors2.json'))
B='/workspace/fleshybits/art/v1/bits/'
R=dict(neckSink=0.05, legH=0.72, legFit=0.92, armLen=0.60, armThickMax=0.24, armDroop=32, headW=0.80, headHMax=0.80, tailMax=0.48, wingW=1.7, spikeW=1.05)
_c={}
def load(n):
    if n not in _c: _c[n]=Image.open(B+n+'.png').convert('RGBA')
    return _c[n]
def place(C,img,af,at,s,rot=0,flip=False):
    img=img.resize((max(1,int(img.width*s)),max(1,int(img.height*s))),Image.LANCZOS); ax,ay=af[0]*img.width,af[1]*img.height
    if flip: img=img.transpose(Image.FLIP_LEFT_RIGHT); ax=img.width-ax
    if rot:
        pad=int(max(img.size)*1.2); big=Image.new('RGBA',(img.width+2*pad,img.height+2*pad)); big.paste(img,(pad,pad)); ax+=pad; ay+=pad
        img=big.rotate(rot,center=(ax,ay),resample=Image.BICUBIC)
    C.alpha_composite(img,(int(at[0]-ax),int(at[1]-ay)))
def monster(parts,T=360):
    head,torso,arms,legs=parts[:4]; extras=parts[4:]
    C=Image.new('RGBA',(int(T*3.4),int(T*3.2))); ta=A[torso]; ti=load(torso); ts=T/ti.height; tw=ti.width*ts
    ox,oy=C.width/2-tw/2,T*1.0; P=lambda f:(ox+f[0]*tw,oy+f[1]*T)
    back=[];front=[]
    li=load(legs); la=A[legs]
    s=min(T*R['legH']/li.height, ta['pelvisWidth']*tw*R['legFit']/(la['topWidth']*li.width)); s=max(s,T*0.55/li.height)
    back.append((li,la['hip'],P(ta['pelvis']),s))
    ai=load(arms); aa=A[arms]; span=(aa['hand'][0]-aa['shoulder'][0])*ai.width
    s=T*R['armLen']/span; s=min(s, tw*R['armThickMax']/(aa['rootThick']*ai.height))
    back.append((ai,aa['shoulder'],P(ta['shoulderR']),s,-R['armDroop'],False))
    back.insert(0,(ai,aa['shoulder'],P(ta['shoulderL']),s,R['armDroop'],True))
    hi=load(head); ha=A[head]; hs=min(tw*R['headW']/hi.width, T*R['headHMax']/hi.height)
    neck=P(ta['neck']); topY=oy+ta['bodyBox'][1]*T; hb=ha['bbox'][3]; neckFrac=ha['neck'][1]; hh0=hi.height*hs; neck=(neck[0], topY+T*R['neckSink']-(ha['chin']-neckFrac)*hh0); hh=hi.height*hs; headTop=(neck[0],neck[1]-(ha['neck'][1]-ha['top'][1])*hh)
    for e in extras:
        ea=A[e]; ei=load(e); mt=ea['mount']
        if mt=='back':
            at=P(ta['back'])
            if 'spike' in e: at=(at[0],at[1]-T*0.16); sc=tw*R['spikeW']/ei.width
            else: sc=tw*R['wingW']/ei.width
            back.insert(0,(ei,ea['anchor'],at,sc))
        elif mt=='tail': at=P(ta['tail']); at=(at[0],at[1]+T*0.10); sc=T*R['tailMax']/max(ei.width,ei.height); back.insert(0,(ei,ea['anchor'],at,sc,12))
        elif mt=='headTop': front.append((ei,ea['anchor'],(headTop[0],headTop[1]+hh*0.16),hi.width*hs*0.80/ei.width))
        elif mt=='headSides': back.append((ei,ea['anchor'],(neck[0],neck[1]-hh*0.55),hi.width*hs*1.45/ei.width))
        else: front.append((ei,ea['anchor'],(neck[0],neck[1]-hh*(1-ha['face'][1]/ha['neck'][1])* 1.0),hi.width*hs*0.42/ei.width))
    for L in back: place(C,*L)
    place(C,ti,(0,0),(ox,oy),ts)
    place(C,hi,ha['neck'],neck,hs)
    for L in front: place(C,*L)
    return C.crop(C.getbbox())
def sheet(specs,out,T=300,cols=4,label=True):
    from PIL import ImageDraw
    ims=[monster(s,T) for s in specs]; cw=int(T*2.4); ch=int(T*2.9)
    S=Image.new('RGB',(cols*cw,((len(ims)+cols-1)//cols)*ch),(72,33,59)); d=ImageDraw.Draw(S)
    for i,(im,sp) in enumerate(zip(ims,specs)):
        im.thumbnail((cw-10,ch-40)); x=(i%cols)*cw+(cw-im.width)//2; y=(i//cols)*ch+ch-30-im.height
        S.paste(im,(x,y),im)
        if label: d.text(((i%cols)*cw+6,(i//cols)*ch+4),' '.join(p.split('-',1)[1] for p in sp),fill=(255,220,240))
    S.save(out,quality=85); return out
def parts(slot,boss=False): return sorted(k for k,v in A.items() if v['slot']==slot and (boss or not k.startswith('boss')))
if __name__=='__main__':
    random.seed(int(sys.argv[1])); n=int(sys.argv[2])
    sp=[[random.choice(parts('head')),random.choice(parts('torso')),random.choice(parts('arms')),random.choice(parts('legs'))]+random.sample(parts('extra'),random.choice([0,1,1,2])) for _ in range(n)]
    print(sheet(sp,sys.argv[3]))
