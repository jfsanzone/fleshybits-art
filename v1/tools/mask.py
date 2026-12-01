# mat mask = connected light-pink component(s) from seeds; returns bool HxW
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
SEEDS={'alley':[(0.5,0.55),(0.35,0.62),(0.65,0.62)],
       'candy':[(0.5,0.60),(0.5,0.745),(0.3,0.745),(0.7,0.745),(0.27,0.70),(0.73,0.70),(0.35,0.66),(0.65,0.66)],
       'tent':[(0.45,0.62),(0.55,0.55),(0.5,0.72)],
       'sewer':[(0.5,0.52),(0.5,0.695),(0.3,0.695),(0.7,0.695),(0.33,0.53),(0.67,0.53),(0.5,0.62),(0.35,0.60),(0.65,0.60)],
       'gutdome':[(0.5,0.62),(0.35,0.66),(0.65,0.66),(0.5,0.75)]}
def hls(A):
    a=A.astype(float)/255; mx=a.max(2); mn=a.min(2); l=(mx+mn)/2; d=mx-mn
    s=np.where(l<0.5,d/(mx+mn+1e-6),d/(2-mx-mn+1e-6))
    r,g,b=a[...,0],a[...,1],a[...,2]
    h=np.where(mx==r,((g-b)/(d+1e-6))%6,np.where(mx==g,(b-r)/(d+1e-6)+2,(r-g)/(d+1e-6)+4))*60
    return h,l,s
def matmask(A,n,lmin=0.42):
    lmin={'gutdome':0.34}.get(n,lmin)
    h,l,s=hls(A); H,W=l.shape
    like=((h>315)|(h<20))&(l>lmin)&(s>0.2)
    like=ndi.binary_opening(like,iterations=1)
    lab,k=ndi.label(like); keep=set()
    for x,y in SEEDS[n]:
        yy,xx=int(y*H),int(x*W)
        win=lab[yy-6:yy+7,xx-6:xx+7].ravel(); win=win[win>0]
        if len(win): keep.add(np.bincount(win).argmax())
    m=np.isin(lab,list(keep))
    m=ndi.binary_closing(m,iterations=3); m=ndi.binary_fill_holes(m)
    return m
if __name__=='__main__':
    import sys
    for n in SEEDS:
        A=np.array(Image.open(f'art/v1/brawl/arena-{n}.jpg').convert('RGB')); m=matmask(A,n)
        V=A.copy(); V[m]=(V[m]*0.3+np.array([0,255,255])*0.7).astype(np.uint8)
        im=Image.fromarray(V); im.thumbnail((800,800)); im.save(f'/tmp/mm_{n}.png'); print(n,m.mean())
