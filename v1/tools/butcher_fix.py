import numpy as np, cv2, json
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hsv
O=np.array(Image.open('mats/orig/arena-butcher.jpg').convert('RGB')); H,W=O.shape[:2]; h=rgb2hsv(O)
ps=sorted(json.load(open('v3/posts.json'))['butcher']); X0,X1=int(ps[0][1]*W)+1,int(ps[-1][0]*W)-1
rope=(((h[...,0]>0.94)|(h[...,0]<0.03))&(h[...,1]>0.55)&(h[...,2]<0.74)&(h[...,2]>0.28))
rope=ndi.binary_closing(rope,iterations=2)
def bands(lo,hi,pad=6):
    top={};bot={}
    for x in range(X0,X1):
        col=rope[lo:hi,x]; ys=np.where(col)[0]
        if len(ys)<8: continue
        top[x]=ys.min()+lo-pad; bot[x]=ys.max()+lo+pad
    xs=np.array(sorted(top)); t=ndi.median_filter(np.array([top[x] for x in xs]),31); b=ndi.median_filter(np.array([bot[x] for x in xs]),31)
    return dict(zip(xs,t)),dict(zip(xs,b))
cx=W/2
def src(Im,dy,s):
    mx=(cx+(np.arange(W)[None,:]-cx)*s).astype(np.float32).repeat(H,0)
    my=(np.arange(H)[:,None]+dy).astype(np.float32).repeat(W,1)
    return cv2.remap(Im.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def fix(Im,lo,hi,dys):
    top,bot=bands(lo,hi); xs=sorted(top)
    band=np.zeros((H,W),bool)
    for x in xs: band[top[x]:bot[x],x]=True
    best=None
    for dy in dys:
      for s in np.arange(0.90,1.101,0.02):
        S=src(Im,dy,s); sc=0
        for x in xs[100:-100:12]:
            a=top[x];b=bot[x]; sc+=((S[a-4:a,x]-Im[a-4:a,x])**2).mean()+((S[b:b+4,x]-Im[b:b+4,x])**2).mean()
        if best is None or sc<best[0]: best=(sc,dy,s)
    print(lo,hi,best,len(xs)); sc,dy,s=best; S=src(Im,dy,s)
    al=np.clip(ndi.gaussian_filter(band.astype(np.float32),2.0)*1.6,0,1)[...,None]
    return (Im*(1-al)+S*al).clip(0,255).astype(np.uint8), band
A,b1=fix(O,550,625,range(-140,-60,2))
h=rgb2hsv(A); rope=(((h[...,0]>0.94)|(h[...,0]<0.03))&(h[...,1]>0.55)&(h[...,2]<0.74)&(h[...,2]>0.28)); rope=ndi.binary_closing(rope,iterations=2)
A,b2=fix(A,635,700,range(-110,-50,2))
Image.fromarray(A).save('art/v1/brawl/arena-butcher.jpg',quality=92)
Image.fromarray(A).crop((150,450,1450,800)).save('/tmp/bu_fix2.png')
