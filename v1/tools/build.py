# v3.11.9 ring art: (1) paint out ghost low rope (moved rings), (2) retint pink mats + deepen floor under fighters,
# (3) front-low rope at mid-shin (frac of gap). Reads mats/orig, writes art/v1/brawl (+ repo via copy).
import numpy as np, json, cv2, sys
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0,'mats'); from mask import matmask
from skimage.color import rgb2hsv, hsv2rgb
posts=json.load(open('v3/posts.json')); lr=json.load(open('v3/lowrope.json'))
MOVED=['sewer','butcher','rooftop','candy','bounce']; FRAC=float(sys.argv[1]) if len(sys.argv)>1 else 0.6
TINT={'alley':(0.50,0.55,0.62),'sewer':(0.46,0.6,0.55),'candy':(0.45,0.55,0.88),'tent':(0.66,0.6,0.62),'gutdome':(0.97,1.1,0.55)}
def runs(col):
    r=[];inr=False
    for y,v in enumerate(col):
        if v and not inr: s=y;inr=True
        if not v and inr: r.append((s,y));inr=False
    if inr: r.append((s,len(col)))
    return r
for n in ['alley','sewer','butcher','rooftop','candy','bounce','tent','gutdome']:
    A=np.array(Image.open(f'mats/orig/arena-{n}.jpg').convert('RGB')); H,W=A.shape[:2]
    if n in MOVED:
        F=np.array(Image.open(f'mats/orig/arena-{n}-front-low.png').convert('RGBA')); ps=sorted(posts[n])
        X0,X1=int(ps[0][1]*W)+2,int(ps[-1][0]*W)-2; ghost=np.zeros((H,W),bool); B=F.copy()
        for x in range(int(ps[0][1]*W)-2,int(ps[-1][0]*W)+2):
            rr=[r for r in runs(F[:,x,3]>40)]
            if len(rr)<2: continue
            rope,apron=rr[-2],rr[-1]; g=apron[0]-rope[1]
            if X0<=x<X1: ghost[max(0,rope[0]-2):rope[1]+2,x]=True
            if g<=0: continue
            sh=int(round(g*FRAC)); r0=max(0,rope[0]-3); seg=F[r0:rope[1]+2,x].copy()
            B[r0:apron[0],x]=0; dst=B[r0+sh:r0+sh+len(seg),x]; B[r0+sh:r0+sh+len(seg),x]=np.where(seg[:,3:4]>0,seg,dst)
        ghost=ndi.binary_dilation(ghost,iterations=3)
        A=cv2.inpaint(A,ghost.astype(np.uint8)*255,7,cv2.INPAINT_TELEA)
        Image.fromarray(B).save(f'art/v1/brawl/arena-{n}-front-low.png'); Image.fromarray(B).save(f'art/v1/brawl/arena-{n}-front-low.webp',quality=90)
    if n in TINT:
        m=matmask(A,n); a=ndi.gaussian_filter(m.astype(float),1.2)[...,None]
        hsv=rgb2hsv(A); h,ks,kv=TINT[n]
        yy=np.arange(H)[:,None]/H; xx=np.arange(W)[None,:]/W; fy=(lr[n]['apronTop'] or 0.75)-0.04
        deep=1-0.22*np.exp(-((yy-fy)/0.09)**2-((xx-0.5)/0.32)**2)
        t=hsv.copy(); t[...,0]=h; t[...,1]=np.clip(hsv[...,1]*ks,0,1); t[...,2]=hsv[...,2]*kv*deep
        R=hsv2rgb(t)*255; A=(A*(1-a)+R*a).clip(0,255).astype(np.uint8)
    if n=='gutdome':  # deepen the cavern behind the ring so pink fighters separate (depth, not a filter)
        yy=np.arange(H)[:,None]/H; k=0.58+0.42/(1+np.exp(-(yy-0.60)/0.025))
        hsv=rgb2hsv(A); hsv[...,2]*=k; hsv[...,1]=np.clip(hsv[...,1]*(1+0.15*(1-k)),0,1); A=(hsv2rgb(hsv)*255).clip(0,255).astype(np.uint8)
    Image.fromarray(A).save(f'art/v1/brawl/arena-{n}.jpg',quality=90)
    print(n,'done')
