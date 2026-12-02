import numpy as np
from PIL import Image
from scipy import ndimage as ndi
B=np.array(Image.open('art/v1/brawl/arena-alley-front-low.png').convert('RGBA')).astype(np.float32); H,W=B.shape[:2]
rng=np.random.default_rng(5)
# apron top per column: first alpha>40 row at/after y=585 (below the new thin rope band 540-580)
ra=np.zeros(W,int)
for x in range(W):
    ys=np.where(B[585:760,x,3]>40)[0]; ra[x]=585+ys[0] if len(ys) else -1
import json
ps=sorted(json.load(open('v3/posts.json'))['alley']); XA,XB=int(ps[0][1]*W)+1,int(ps[-1][0]*W)-1
ok=(ra>0)&(np.arange(W)>=XA)&(np.arange(W)<XB); ra_s=ndi.median_filter(np.where(ok,ra,int(np.median(ra[ok]))),9)
REF=np.array([B[ra_s[x]+22:ra_s[x]+27,x,:3].mean(0) if ok[x] else [0,0,0] for x in range(W)]); REF=ndi.gaussian_filter1d(REF,10,axis=0)
for x in range(W):
    if not ok[x]: continue
    a=ra_s[x]; ref=REF[x]; top=B[a-0:a+1,x]
    n=17
    for k in range(n):
        y=a+k; t=k/n
        # blend from lighter lip to ref pink; remove dark rope outline
        col=ref*(1.0+0.06*(1-t))+rng.standard_normal(3)*1.5
        B[y,x,:3]=col; B[y,x,3]=B[y,x,3] if k>=5 else 255*min(1,(k+1)/5)
# soften the dark scallop line: lighten rows a+17..a+40 where dark
for x in range(W):
    if not ok[x]: continue
    a=ra_s[x]; seg=B[a+17:a+45,x,:3]; ref=B[a+22:a+27,x,:3].mean(0)
    lum=seg.mean(-1); dark=np.clip((ref.mean()-lum)/ref.mean(),0,1)[:,None]
    B[a+17:a+45,x,:3]=seg*(1-0.45*dark)+ref*(0.45*dark)
B=B.clip(0,255).astype(np.uint8); Image.fromarray(B).save('art/v1/brawl/arena-alley-front-low.png'); Image.fromarray(B).save('art/v1/brawl/arena-alley-front-low.webp',quality=90)
fr=Image.fromarray(B); bg=Image.open('art/v1/brawl/arena-alley.jpg').convert('RGBA'); bg.alpha_composite(fr); bg.convert('RGB').crop((300,500,1300,800)).save('/tmp/alley_z2.png')
