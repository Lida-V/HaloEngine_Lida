# Copyright (c) 2026 Lida
"""写実の水しぶきの連番（VX37）。作り直しは python -m halo.vfx.combust splash（CUDA版の PyTorch、数秒）

水は細い筋になって飛び、伸びて、ちぎれて滴になる。細かい滴ほど空気に止められ、まわりに霧が残る。
値は 0 覆う割合・白さ　1 右から・左からの光の当たり　2 上から・下からの光の当たり"""
import math
import torch

DEV, FR = 'cuda', 48


def wave(x,y,seed,octaves=4,f=1.):
    """x は輪に沿う角度（一周でつながる）。滑らかな乱れ -1〜1"""
    g=torch.Generator(device=DEV); g.manual_seed(seed); s=0; w=0
    for o in range(octaves):
        for _ in range(4):
            r=torch.rand(4,generator=g,device=DEV); k=torch.round((r[0]*2-1)*3*f*2**o); a=.6**o
            s=s+a*torch.sin(k*x+(r[1]*2-1)*5*f*2**o*y+6.283*r[2]); w+=a*a
    return s/math.sqrt(w/2)/1.6

def soft(img,k):
    r=int(3*k)+1; x=torch.arange(-r,r+1,device=DEV,dtype=torch.float32); w=torch.exp(-x*x/(2*k*k)); w/=w.sum()
    img=torch.nn.functional.conv2d(img[None,None],w[None,None,None],padding=(0,r)); return torch.nn.functional.conv2d(img,w[None,None,:,None],padding=(r,0))[0,0]

def splash(seed=5,jets=1300,drops=110,each=26,size=1024,seconds=1.35):
    """画面は横 1、縦 1.25。底は 0.03。水は細い筋（jet）になって飛び、筋の上の滴（drop）は、出たときの速さの差で離れていく"""
    g=torch.Generator(device=DEV); g.manual_seed(seed); R=lambda *s:torch.rand(*s,generator=g,device=DEV); N=lambda *s:torch.randn(*s,generator=g,device=DEV)
    J=jets; layer=R(J); th=6.2832*R(J); nf=torch.where(layer>.5,17.,9.); th=th+.85/nf*torch.sin(nf*th+3*layer); layer=(layer+.10*wave(th,layer,seed+7,3)).clamp(0,1)                                   # layer 0 真ん中の柱 〜 1 外の冠
    big=wave(th,layer*2,seed+1,3); fin=wave(th,layer*3,seed+2,4,2.)
    lean=(.05+.50*layer**1.25)*(1+.22*fin); power=(2.95-1.05*layer**.8)*(1+.20*big+.13*fin+.07*N(J)).clamp(.45,1.18)      # 傾き、勢い
    t0=.015+.05*R(J)+.10*(1-layer)*R(J); mass=torch.exp(.55*N(J)+.6*big).clamp(.15,4)
    dirv=torch.stack([torch.sin(lean)*torch.cos(th),torch.sin(lean)*torch.sin(th),torch.cos(lean)],1)
    base=torch.stack([(.025+.075*layer)*torch.cos(th),(.025+.075*layer)*torch.sin(th),torch.full_like(th,.03)],1)
    G=J*drops; jn=torch.arange(J,device=DEV)[:,None].expand(J,drops).reshape(-1); u=((torch.arange(drops,device=DEV)+R(J,drops))/drops).reshape(-1)
    fine=R(G)<.70; rad=torch.where(fine,.0005+.0008*R(G),.0010+.0034*R(G)**5)*mass[jn]**.33
    v=dirv[jn]*(power[jn]*(.10+.90*u**.62))[:,None]+N(G,3)*torch.where(fine,.085,.018)[:,None]*(.4+u)[:,None]
    drag=torch.where(fine,1.1,.22); late=t0[jn]+.10*(1-u)*R(G)
    q=N(G,each,3); q=q/q.norm(dim=2,keepdim=True)*R(G,each,1)**(1/3); along=R(G,each)-.5
    tb=.24+.50*R(G); M=20000; mu=N(M,3); mj=torch.randint(0,J,(M,),generator=g,device=DEV); mv=dirv[mj]*(power[mj]*(.35+.55*R(M)))[:,None]+mu*.17
    out_=[]; H=int(size*1.25); grav=5.2
    def splat(X,w,k=1):
        x=(X[:,0]+.5)*size-.5; z=(1.25-X[:,2])*size-.5; ok=(x>1)&(x<size-2)&(z>1)&(z<H-2); x,z,w=x[ok],z[ok],w[ok]
        T=torch.zeros(H*size,device=DEV); x0,z0=x.floor(),z.floor(); fx,fz=x-x0,z-z0
        for dx,dz,ww in ((0,0,(1-fx)*(1-fz)),(1,0,fx*(1-fz)),(0,1,(1-fx)*fz),(1,1,fx*fz)): T.scatter_add_(0,((z0+dz)*size+x0+dx).long(),w*ww)
        return T.reshape(H,size)
    for i in range(FR):
        t=(i+.6)/FR*seconds; a=(t-late).clamp(min=0); e=(1-torch.exp(-drag*a))/drag
        P=base[jn]+v*e[:,None]; P[:,2]-=grav*(a-e)/drag; alive=(a>0)&(P[:,2]>.012)
        V=v*torch.exp(-drag*a)[:,None]; V[:,2]-=grav*(1-torch.exp(-drag*a))/drag
        k=(a/tb).clamp(0,1); k=k*k*(3-2*k)
        # 筋：隣の滴まで届く長さから、ちぎれて丸まる。残りは速さのぶれで流れる長さ
        L=(power[jn]/drops*a*2.2)*(1-k)+rad*1.2; o=q*rad[:,None,None]*(1+.5*(1-k))[:,None,None]
        X=P[:,None,:]+o+V[:,None,:]/(V.norm(dim=1)+.15)[:,None,None]*(along*(L+.006*V.norm(dim=1))[:,None])[...,None]
        w=((rad*size)**3*1.5)[:,None].expand(G,each)/each
        T=splat(X[alive].reshape(-1,3),w[alive].reshape(-1))
        me=(1-math.exp(-2.6*t))/2.6; Q=base[mj]+mv*me; Q[:,2]-=1.4*(t-me)/2.6; Q=Q+mu*.05*t                        # 霧
        F=soft(splat(Q,torch.full((M,),34.,device=DEV)),11.)*math.exp(-1.1*t)*min(1,t/.26)**2
        out_.append((T,F))
    return out_

def shade(TF):
    """水の厚み → 覆う割合、白さ、右左上下からの光"""
    T,F=TF; f=soft(T,.9); mid=soft(T,3.2); wide=soft(T,11.); mist=1-torch.exp(-F*.13)
    foam=1-torch.exp(-mid*.62); cover=1-(1-(1-torch.exp(-f*1.15)))*(1-mist)
    b=torch.log1p(f*4)+.9*torch.log1p(mid*2)+1.2*torch.log1p(wide); d=lambda q,i:torch.roll(q,-1,i)-torch.roll(q,1,i)
    gx,gz=d(b,1),-d(b,0); n=torch.sqrt(gx*gx+gz*gz+.09); nx,nz=-gx/n,-gz/n
    deep=torch.cumsum(wide,0)/160; occ=torch.exp(-deep*.13); left=torch.cumsum(wide,1)/160; right=left[:,-1:]-left
    side=lambda q:(.5+.5*q)**1.5; m=lambda x,o:(x*(.35+.65*o))*(1-mist*.5)+mist*.5*.8*o
    return torch.stack([cover,torch.maximum(foam,mist*.8),m(side(nx),torch.exp(-right*.22)),m(side(-nx),torch.exp(-left*.22)),m(side(nz),occ),m(side(-nz),1-.6*occ)])


def sheet():
    """→ (48, 6, 256, 256)。縦は1.25倍に縮めて入れる"""
    out=[]
    for x in splash():
        a=shade(x); a[2:]*=a[:1]; a=torch.nn.functional.interpolate(a[None],size=(256,256),mode='area')[0]; a[2:]/=a[:1].clamp(min=2e-3); out.append(a)
    a=torch.stack(out).clamp(0,1); n=256; f=torch.ones(n,device=DEV); k=torch.linspace(0,1,12,device=DEV); f[:12]=k; f[-12:]=k.flip(0); up=f.clone(); up[-12:]=1
    a[:,:2]*=f[None,:]*up[:,None]
    return a
