# v3.11.10 ring art. Goal: ONE front rope over the fighters' shins, feet visible under it on the mat inside the ring.
# (1) paint ALL front ropes out of the bg (copy mat from above, top-down), (2) retint pink mats + deeper floor,
# (3) front-low overlay: lowest front rope at original height (alley/gutdome raised off the apron), tent gets a synthesized front rope.
import numpy as np, json, sys
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0,'mats'); from mask import matmask
from skimage.color import rgb2hsv, hsv2rgb
posts=json.load(open('v3/posts.json')); lr=json.load(open('v3/lowrope.json'))
RAISE={'alley':0.032,'gutdome':0.024}          # lift the low rope off the apron (image frac)
TINT={'alley':(0.50,0.55,0.62),'sewer':(0.46,0.6,0.55),'candy':(0.45,0.55,0.88),'tent':(0.66,0.6,0.62),'gutdome':(0.97,1.1,0.55)}
FEET={}
def runs(col):
    r=[];inr=False
    for y,v in enumerate(col):
        if v and not inr: s=y;inr=True
        if not v and inr: r.append((s,y));inr=False
    if inr: r.append((s,len(col)))
    return r
for n in ['alley','sewer','butcher','rooftop','candy','bounce','tent','gutdome']:
    A=np.array(Image.open(f'mats/orig/arena-{n}.jpg').convert('RGB')).astype(np.float32); H,W=A.shape[:2]
    if n!='tent':
        F=np.array(Image.open(f'mats/orig/arena-{n}-front.png').convert('RGBA')); ps=sorted(posts[n])
        X0,X1=int(ps[0][1]*W)-1,int(ps[-1][0]*W)+1; fill=np.zeros((H,W),bool)
        PAD={'rooftop':(20,26),'sewer':(4,32)}.get(n,(4,8))
        rm=np.zeros((H,W),bool)
        for x in range(X0,X1):
            rr=[r for r in runs(F[:,x,3]>10) if r[1]-r[0]>=3]
            if len(rr)<1: continue
            for a,b in rr[:-1]: rm[max(0,a-PAD[0]):b+PAD[1],x]=True
            if n in RAISE: a=rr[-1][0]; rm[max(0,a-PAD[0]):a+int(0.044*H),x]=True
        for x in range(X0,X1):
            for a,b in runs(rm[:,x]):
                h=b-a; src=A[a-h-2:a-2,x].copy()
                if len(src)==h: A[a:b,x]=src; fill[a:b,x]=True
        # soften the vertical copy seams
        blur=ndi.gaussian_filter(A,(1.5,1.5,0)); m=ndi.binary_dilation(fill,iterations=2)
        A[m]=A[m]*0.5+blur[m]*0.5
    A=A.clip(0,255).astype(np.uint8)
    if n in TINT:
        m=matmask(A,n); a=ndi.gaussian_filter(m.astype(float),1.2)[...,None]
        hsv=rgb2hsv(A); h,ks,kv=TINT[n]
        yy=np.arange(H)[:,None]/H; xx=np.arange(W)[None,:]/W; fy=(lr[n]['apronTop'] or 0.75)-0.04
        deep=1-0.22*np.exp(-((yy-fy)/0.09)**2-((xx-0.5)/0.32)**2)
        t=hsv.copy(); t[...,0]=h; t[...,1]=np.clip(hsv[...,1]*ks,0,1); t[...,2]=hsv[...,2]*kv*deep
        R=hsv2rgb(t)*255; A=(A*(1-a)+R*a).clip(0,255).astype(np.uint8)
    if n=='gutdome':
        yy=np.arange(H)[:,None]/H; k=0.58+0.42/(1+np.exp(-(yy-0.60)/0.025))
        hsv=rgb2hsv(A); hsv[...,2]*=k; hsv[...,1]=np.clip(hsv[...,1]*(1+0.15*(1-k)),0,1); A=(hsv2rgb(hsv)*255).clip(0,255).astype(np.uint8)
    Image.fromarray(A).save(f'art/v1/brawl/arena-{n}.jpg',quality=90)
    # ---- overlay
    if n=='tent':
        F=np.array(Image.open('mats/orig/arena-tent-front.png').convert('RGBA'))
        R=np.array(Image.open('mats/orig/arena-alley-front-low.png').convert('RGBA'))
        # alley low rope strip between x .30-.70, rows .628-.676
        strip=R[int(.628*H):int(.676*H),int(.30*W):int(.70*W)].copy()
        strip[...,3]=np.where(np.arange(strip.shape[0])[:,None]<int(.044*H),strip[...,3],0)
        tw=int((.69-.30)*W); th=int(.040*H); sim=Image.fromarray(strip).resize((tw,int(strip.shape[0]*th/(.044*H))),Image.LANCZOS)
        S=np.array(sim); top=int(.662*H); x0=int(.30*W)
        reg=F[top:top+S.shape[0],x0:x0+tw]; keep=reg[...,3:4]>200
        reg[:]=np.where(keep,reg,np.where(S[...,3:4]>0,S,reg))
        FEET[n]=round(.662+S.shape[0]/H*0.92+0.012,3)
        Image.fromarray(F).save('art/v1/brawl/arena-tent-front.png'); Image.fromarray(F).save('art/v1/brawl/arena-tent-front.webp',quality=90)
        continue
    L=np.array(Image.open(f'mats/orig/arena-{n}-front-low.png').convert('RGBA')); B=L.copy(); bots=[]
    ps=sorted(posts[n]); X0,X1=int(ps[0][1]*W)+2,int(ps[-1][0]*W)-2
    for x in range(X0,X1):
        rr=runs(L[:,x,3]>40)
        if not rr: continue
        if n in RAISE:
            top=rr[0][0]; t=int(0.040*H); seg=L[top:top+t,x].copy(); d=int(RAISE[n]*H)
            B[top:top+t,x]=0; B[top-d:top-d+t,x]=np.where(seg[:,3:4]>0,seg,B[top-d:top-d+t,x]); bots.append(top-d+t)
        elif len(rr)>=2: bots.append(rr[-2][1])
    if n in RAISE:
        Image.fromarray(B).save(f'art/v1/brawl/arena-{n}-front-low.png'); Image.fromarray(B).save(f'art/v1/brawl/arena-{n}-front-low.webp',quality=90)
    else:
        Image.fromarray(L).save(f'art/v1/brawl/arena-{n}-front-low.png'); Image.fromarray(L).save(f'art/v1/brawl/arena-{n}-front-low.webp',quality=90)
    FEET[n]=round(float(np.median(bots))/H+0.012,3)
    print(n,'feet',FEET[n],'apron',lr[n]['apronTop'])
print(FEET); json.dump(FEET,open('mats/feet.json','w'))
