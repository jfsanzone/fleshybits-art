# v3.11.13 ring art: smooth-fill front ropes out of bg (normalized conv + grain), tint, thin front rope above feet.
import numpy as np, json, sys
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0,'mats'); from mask import matmask
from skimage.color import rgb2hsv, hsv2rgb
posts=json.load(open('v3/posts.json')); lr=json.load(open('v3/lowrope.json')); FE=json.load(open('mats/feet.json'))
rings=sys.argv[1].split(',') if len(sys.argv)>1 else ['alley','sewer','rooftop','candy','bounce','gutdome','butcher','tent']
FILL=['alley','sewer','rooftop','candy','bounce','gutdome']
PAD={'alley':(14,46),'rooftop':(26,70),'sewer':(14,48),'candy':(16,46),'bounce':(14,44),'gutdome':(14,44)}
TRAP={'alley':(.33,.67),'rooftop':(.27,.73),'bounce':(.31,.69),'sewer':(.31,.69),'gutdome':(.35,.65)}
MATTOP={'butcher':.55,'sewer':.50,'rooftop':.55,'candy':.52,'bounce':.52,'gutdome':.57,'alley':.53}
RAISE={'alley':0.032}
TINT={'alley':(0.50,0.55,0.62),'sewer':(0.46,0.6,0.55),'candy':(0.45,0.55,0.88),'tent':(0.66,0.6,0.62),'gutdome':(0.97,1.1,0.55)}
GAP=float(sys.argv[2]) if len(sys.argv)>2 else 0.017; TH=float(sys.argv[3]) if len(sys.argv)>3 else 0.024
def runs(col):
    r=[];inr=False
    for y,v in enumerate(col):
        if v and not inr: s=y;inr=True
        if not v and inr: r.append((s,y));inr=False
    if inr: r.append((s,len(col)))
    return r
rng=np.random.default_rng(3)
for n in rings:
    if n in ('tent',): continue
    O=np.array(Image.open(f'mats/orig/arena-{n}.jpg').convert('RGB')).astype(np.float32)
    H,W=O.shape[:2]; A=O.copy()
    F=np.array(Image.open(f'mats/orig/arena-{n}-front.png').convert('RGBA')); ps=sorted(posts[n]); X0,X1=int(ps[0][1]*W)+1,int(ps[-1][0]*W)-1
    poly=None
    if n in FILL:
        ysr=np.arange(int(MATTOP[n]*H),int((lr[n]['apronTop'] or .75)*H))
        if n in TRAP:
            tl,tr=TRAP[n]; t=(ysr-ysr[0])/(len(ysr)-1); xl=(tl+(ps[0][1]-tl)*t)*W; xr=(tr+(ps[-1][0]-tr)*t)*W
        else:
            mm0=matmask(O.astype(np.uint8),n); xl=np.full(len(ysr),np.nan); xr=xl.copy()
            for i,y in enumerate(ysr):
                xs=np.where(mm0[y,X0-60:X1+60])[0]
                if len(xs)>0.25*(X1-X0): xl[i]=np.percentile(xs,0.5)+X0-60; xr[i]=np.percentile(xs,99.5)+X0-60
            ok=~np.isnan(xl); xl=np.interp(np.arange(len(ysr)),np.where(ok)[0],xl[ok]); xr=np.interp(np.arange(len(ysr)),np.where(ok)[0],xr[ok])
            xl=ndi.uniform_filter1d(xl,25); xr=ndi.uniform_filter1d(xr,25)
        poly=np.zeros((H,W),bool)
        for i,y in enumerate(ysr): poly[y,int(xl[i])-4:int(xr[i])+4]=True
        P=PAD[n]; bad=np.zeros((H,W),bool)
        for x in range(X0,X1):
            rr=[r for r in runs(F[:,x,3]>10) if r[1]-r[0]>=3]
            for a,b in rr[:-1]:
                dpost=min(x-X0,X1-x); tp=P[0] if dpost>int(0.07*W) else 3+int((P[0]-3)*dpost/(0.07*W)); bad[max(0,a-tp):b+P[1],x]=True
            if n in RAISE and rr: a=rr[-1][0]; bad[max(0,a-P[0]):a+int(0.05*H),x]=True
        stub=np.zeros((H,W),bool)
        for x in range(X0,X1):
            rr=[r for r in runs(F[:,x,3]>10) if r[1]-r[0]>=3]
            for a,b in rr[:-1]: stub[max(0,a-3):b+10,x]=True
        stub&=~poly; stub=ndi.binary_dilation(stub,iterations=2)&~poly; stub0=stub.copy()
        bad=ndi.binary_dilation(bad,iterations=3)&poly
        w=np.zeros((H,W),np.float32); y0=int(MATTOP[n]*H); y1=int((lr[n]['apronTop'] or .75)*H)-4
        dx=int(0.045*W); w[poly]=1; w[bad]=0; w[:,:X0]=0; w[:,X1:]=0
        outp=np.zeros((H,W),bool); base=O; R=O.copy(); rem=bad&~outp; U1=np.zeros((H,W),bool); U2=U1
        for sy,sx,th in [(14,30,0.05),(40,80,0.01),(120,200,1e-4)]:
            num=np.stack([ndi.gaussian_filter(base[...,c]*w,(sy,sx)) for c in range(3)],-1); den=ndi.gaussian_filter(w,(sy,sx))[...,None]
            sel=rem&(den[...,0]>th); R[sel]=(num/np.maximum(den,1e-9))[sel]; rem&=~sel
        hsO=rgb2hsv(O.astype(np.uint8)); stoneW=((~bad)&(~stub0)&(~ndi.binary_dilation(poly,iterations=8))&(~ndi.binary_dilation(F[...,3]>10,iterations=6))&~(((hsO[...,0]>0.84)|(hsO[...,0]<0.06))&(hsO[...,1]>0.25))).astype(np.float32); stoneW[:,:X0-2]*=0; stoneW[:,X1+2:]*=0
        for sg in [(6,10),(14,26),(40,80)]:
            dS=ndi.gaussian_filter(stoneW,sg)[...,None]; nS=np.stack([ndi.gaussian_filter(O[...,c]*stoneW,sg) for c in range(3)],-1)/np.maximum(dS,1e-6)
            sel=outp&(dS[...,0]>0.04); R[sel]=nS[sel]; outp=outp&~sel
        stub=stub|outp; stub=stub&~(stub0&~outp)  # remaining unfilled outp falls to stub pass
        w3=(~stub&~bad).astype(np.float32); w3[:,:X0]=0
        w3[:,X1:]=0
        for sg in [(10,20),(25,60),(60,150)]:
            d3=ndi.gaussian_filter(w3,sg)[...,None]; n3=np.stack([ndi.gaussian_filter(R[...,c]*w3,sg) for c in range(3)],-1)/np.maximum(d3,1e-6)
            sel=stub&(d3[...,0]>0.03)&~np.all(R[...,:1]==-1,-1); R[sel]=n3[sel]; stub=stub&~sel if sg!=(60,150) else stub
        stub=np.zeros((H,W),bool)|stub; bad=bad|stub0; U1=U1|stub0
        # grain from clean mat
        clean=(w>0)&~ndi.binary_dilation(bad,iterations=6); hp=O-ndi.gaussian_filter(O,(3,3,0)); sd=np.array([hp[...,c][clean].std() for c in range(3)])
        g=np.stack([ndi.gaussian_filter(rng.standard_normal((H,W)),1.0) for _ in range(3)],-1)*1.8
        g=g[...,:1]*sd[None,None,:]*0.9
        m=bad; soft=np.clip(ndi.gaussian_filter(m.astype(np.float32),4.0)*1.5,0,1)[...,None]
        Fd=ndi.binary_dilation(F[...,3]>10,iterations=3)
        hs0=rgb2hsv(O.astype(np.uint8)); pkb=((hs0[...,0]>0.86)|(hs0[...,0]<0.05))&(hs0[...,1]>0.25)&(hs0[...,2]>0.50)
        reg=(bad|stub0)&~Fd; reg[:,:X0-1]=False; reg[:,X1+1:]=False
        D=ndi.binary_dilation(pkb&reg&~ndi.binary_dilation(poly,iterations=2),iterations=1)&~Fd&reg
        D=ndi.binary_opening(D,iterations=2)
        m=bad; soft=np.clip(ndi.gaussian_filter(m.astype(np.float32),4.0)*1.5,0,1)[...,None]
        soft=np.where(ndi.binary_dilation(D,iterations=1)[...,None],1.0,soft)
        # vertical interpolation across stub band (outside mat poly), skipping rope pixels for refs
        hsq=rgb2hsv(O.astype(np.uint8)); rp=(((hsq[...,0]>0.84)|(hsq[...,0]<0.06))&(hsq[...,1]>0.25)&(hsq[...,2]>0.40))|(hsq[...,2]<0.12)|ndi.binary_dilation(F[...,3]>10,iterations=2)
        SB=stub0&~ndi.binary_dilation(poly,iterations=1); SBF=np.zeros((H,W,3),np.float32); SBM=np.zeros((H,W),bool)
        for x in range(X0,X1):
            col=SB[:,x]
            if not col.any(): continue
            for y0,y1 in runs(col):
                ty=y0-1
                while ty>y0-70 and rp[ty,x]: ty-=1
                by=y1
                while by<y1+70 and rp[by,x]: by+=1
                ct=O[max(0,ty-2):ty+1,x].mean(0); cb=O[by:by+3,x].mean(0)
                t=((np.arange(y0,y1)-ty)/max(by-ty,1))[:,None]
                SBF[y0:y1,x]=ct*(1-t)+cb*t; SBM[y0:y1,x]=True
        for c in range(3): SBF[...,c]=ndi.gaussian_filter(np.where(SBM,SBF[...,c],0),(0.1,3))/np.maximum(ndi.gaussian_filter(SBM.astype(np.float32),(0.1,3)),1e-3)
        R=R+g*soft; A=O*(1-soft)+R*soft
    A=A.clip(0,255).astype(np.uint8)
    if n in TINT:
        m=matmask(A,n)
        if poly is not None:
            hs=rgb2hsv(A); pk=((hs[...,0]>0.86)|(hs[...,0]<0.06))&(hs[...,1]>0.2)&(hs[...,2]>0.3)
            ring=ndi.binary_dilation(poly,iterations=14 if n=='sewer' else 7); ring[:int(0.60*H)]=False
            m=m|(ring&pk)|(poly&pk)
        a=ndi.gaussian_filter(m.astype(float),1.2)[...,None]
        hsv=rgb2hsv(A); h,ks,kv=TINT[n]
        yy=np.arange(H)[:,None]/H; xx=np.arange(W)[None,:]/W; fy=(lr[n]['apronTop'] or 0.75)-0.04
        deep=1-0.22*np.exp(-((yy-fy)/0.09)**2-((xx-0.5)/0.32)**2)
        t=hsv.copy(); t[...,0]=h; t[...,1]=np.clip(hsv[...,1]*ks,0,1); t[...,2]=hsv[...,2]*kv*deep
        Rr=hsv2rgb(t)*255; A=(A*(1-a)+Rr*a).clip(0,255).astype(np.uint8)
    if False:
            A=A.clip(0,255).astype(np.uint8); hsA=rgb2hsv(A); pkA=((hsA[...,0]>0.86)|(hsA[...,0]<0.04))&(hsA[...,1]>0.30)&(hsA[...,2]>0.40)&(hsA[...,2]<0.62)
            tealW=((hsA[...,0]>0.38)&(hsA[...,0]<0.55)&(hsA[...,1]>0.2)).astype(np.float32) if n!='gutdome' else ((hsA[...,2]>0.1)&~pkA&(hsA[...,0]<0.2)|(hsA[...,0]>0.5)).astype(np.float32)
            smr=np.zeros((H,W),bool); vl=np.zeros((H,W),bool)
            for side in (0,1):
                xp=X0 if side==0 else X1
                rr=[r for r in runs(F[:,xp+(8 if side==0 else -8),3]>10) if r[1]-r[0]>=3]
                for a,b in (rr[:-1] if len(rr)>=2 else rr):
                    xa,xb=(xp-3,xp+int(0.075*W)) if side==0 else (xp-int(0.075*W),xp+3)
                    smr[max(0,a-14):b+36,xa:xb]=True
            sm=ndi.binary_dilation(smr&pkA,iterations=2)&smr
            smr0=sm.copy(); FILLV=A.astype(np.float32).copy()
            for sg in [(5,8),(12,20),(30,50)]:
                dT=ndi.gaussian_filter(tealW*(~sm),sg)[...,None]; nT=np.stack([ndi.gaussian_filter(A[...,c]*tealW*(~sm),sg) for c in range(3)],-1)/np.maximum(dT,1e-6)
                sel=sm&(dT[...,0]>0.03); FILLV[sel]=nT[sel]; sm=sm&~sel
            sm2=ndi.gaussian_filter(smr0.astype(float),3.5)>0.45; al=ndi.gaussian_filter(sm2.astype(float),1.5)[...,None]
            A=(A*(1-al)+FILLV*al).clip(0,255).astype(np.uint8)

    if n in FILL:
        A=A.astype(np.float32); hs5=rgb2hsv(A.clip(0,255).astype(np.uint8))
        S0=stub0&~ndi.binary_dilation(poly,iterations=1)
        rope5=(((hs5[...,0]>0.84)|(hs5[...,0]<0.06))&(hs5[...,1]>0.25)&(hs5[...,2]>0.35))|(hs5[...,2]<0.10)
        W5=(~(ndi.binary_dilation(S0,iterations=3)|ndi.binary_dilation(F[...,3]>10,iterations=5)|ndi.binary_dilation(rope5,iterations=1))).astype(np.float32); W5[:,:X0-1]=0; W5[:,X1+1:]=0
        FIL=A.copy(); R5=ndi.binary_dilation(rope5|ndi.binary_dilation(F[...,3]>10,iterations=4),iterations=1)
        for x in range(X0,X1):
            col=S0[:,x]
            if not col.any(): continue
            for y0,y1 in runs(col):
                ty=y0-1
                while ty>y0-80 and R5[ty,x]: ty-=1
                by=y1
                while by<y1+80 and R5[by,x]: by+=1
                ct=A[max(0,ty-2):ty+1,x].mean(0); cb=A[by:by+3,x].mean(0)
                t=((np.arange(y0,y1)-ty)/max(by-ty,1)).clip(0,1)[:,None]
                FIL[y0:y1,x]=ct*(1-t)+cb*t
        FIL=ndi.gaussian_filter(FIL,(0.1,3,0)) if False else FIL
        sm5=ndi.gaussian_filter(FIL,(0,2.5,0)); FIL=np.where(S0[...,None],sm5,FIL)
        al=np.clip(ndi.gaussian_filter(S0.astype(np.float32),2.5)*1.5,0,1)[...,None]
        FIL=FIL+(rng.standard_normal((H,W,1))*2.0)
        A=(A*(1-al)+FIL*al).clip(0,255).astype(np.uint8)
    if n=='gutdome':
        yy=np.arange(H)[:,None]/H; k=0.58+0.42/(1+np.exp(-(yy-0.60)/0.025))
        hsv=rgb2hsv(A); hsv[...,2]*=k; hsv[...,1]=np.clip(hsv[...,1]*(1+0.15*(1-k)),0,1); A=(hsv2rgb(hsv)*255).clip(0,255).astype(np.uint8)
    Image.fromarray(A).save(f'art/v1/brawl/arena-{n}.jpg',quality=92)
    # ---- overlay: thin the low rope and set it GAP above the feet line
    L=np.array(Image.open(f'mats/orig/arena-{n}-front-low.png').convert('RGBA')); B=L.copy(); segs={}
    for x in range(X0,X1):
        rr=runs(L[:,x,3]>40)
        if not rr: continue
        if n in RAISE: a=rr[0][0]; b=a+int(0.04*H)
        elif len(rr)>=2: a,b=rr[-2]
        else: continue
        segs[x]=(a,b)
    bm=np.median([b for a,b in segs.values()]); fy=FE[n]*H; tb=fy-GAP*H
    for x,(a,b) in segs.items():
        d=min(x-X0,X1-x)/W; wgt=float(np.clip(d/0.10,0,1)); wgt=wgt*wgt*(3-2*wgt)
        h0=b-a; th=h0+(TH*H-h0)*wgt; bot=b+((tb+(b-bm)*0.5)-b)*wgt
        top=bot-th; src=L[max(0,a-2):b+2,x].astype(np.float32); sh=src.shape[0]
        # clear old rope rows
        B[max(0,a-4):b+4,x]=0 if n not in RAISE else B[max(0,a-4):b+4,x]*0
        ys=np.arange(int(np.floor(top))-1,int(np.ceil(bot))+1)
        u=(ys-(top))/max(th,1)*(h0+2-0)+(a-2-(a-2))  # position in src rows
        u=(ys-top)/max(th,1)*(b-a)+(a-max(0,a-2))
        ok=(u>=0)&(u<=sh-1)
        for c in range(4): B[ys[ok],x,c]=np.interp(u[ok],np.arange(sh),src[:,c]).astype(np.uint8)
    # re-add apron for non-RAISE rings (apron rows untouched since we cleared only rope rows); for RAISE rings apron kept in B? restore apron:
    if n in RAISE:
        for x in range(X0,X1):
            rr=runs(L[:,x,3]>40)
            if not rr: continue
            a=rr[0][0]; b=a+int(0.04*H); B[b:,x]=L[b:,x]
    Image.fromarray(B).save(f'art/v1/brawl/arena-{n}-front-low.png'); Image.fromarray(B).save(f'art/v1/brawl/arena-{n}-front-low.webp',quality=90)
    print(n,'ok')
