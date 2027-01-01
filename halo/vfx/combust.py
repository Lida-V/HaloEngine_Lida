# Copyright (c) 2026 Lida
"""写実の爆発・炎・煙の連番を、燃えて冷める流体の計算から作る。python -m halo.vfx.combust [名前 …]（CUDA版の PyTorch と、空き 7GB のGPUメモリ。全部で約3分）
水しぶき（splash）は splash.py。

出力 assets/vfx/real.npz・vapor.npz を maps.py が読む。使う側に PyTorch は要らない。
1つの素材は 2×2 コマの絵が12枚（48コマ、1コマ 256 画素）を3組。値は flow.py と同じ
  0 濃さ（すす）、発光の強さ　1 右から・左からの光の当たり　2 上から・下からの光の当たり
発光は温度のべき乗を、手前のすすに隠れる分を引いて積分した値。色は、描くときに発光の強さから決める。"""
import sys
import numpy as np
import torch
import torch.nn.functional as P

DEV, FR, CELL, SIZE = 'cuda', 48, 256, 512

class Sim:
    def __init__(s,shape,seed):
        X,Y,Z=shape; s.shape=shape; s.dx=2/X                                # 横幅が2。縦も同じ刻み
        s.g=torch.Generator(DEV).manual_seed(seed)
        ax=[(torch.arange(n,device=DEV)+.5)*s.dx-n*s.dx/2 for n in shape]
        s.x,s.y,s.z=torch.meshgrid(*ax,indexing='ij'); s.z=s.z+Z*s.dx/2       # 底が0
        g=[(torch.arange(n,device=DEV)+.5)/n*2-1 for n in shape]; a=torch.meshgrid(*g,indexing='ij')
        s.grid=torch.stack([a[2],a[1],a[0]],-1)[None]; s.scale=torch.tensor([2/(Z*s.dx),2/(Y*s.dx),2/(X*s.dx)],device=DEV)
        s.v=torch.zeros(3,*shape,device=DEV); s.T=torch.zeros(shape,device=DEV); s.d=torch.zeros(shape,device=DEV)
        f=lambda n:-4*torch.sin(np.pi*torch.fft.fftfreq(n,device=DEV))**2
        lap=f(X)[:,None,None]+f(Y)[None,:,None]+f(Z)[None,None,:Z//2+1]; lap[0,0,0]=1; s.inv=1/lap
        e=lambda q:(1-q.abs())*q.numel()**0
        m=torch.stack([1-a[0].abs(),1-a[1].abs()]).amin(0)*X/2/8
        s.edge=torch.minimum(m,torch.minimum((1-a[2])*Z/2/10,(1+a[2])*Z/2/2)).clamp(0,1)
    def noise(s,cell,octaves=4,fall=.55):
        """cell は最も大きいむらの大きさ"""
        out,amp=0,1.
        for k in range(octaves):
            n=[max(2,int(round(q*s.dx/cell*2**k))+1) for q in s.shape]
            out=out+amp*P.interpolate(torch.randn(1,1,*n,device=DEV,generator=s.g),size=s.shape,mode='trilinear',align_corners=True)[0,0]; amp*=fall
        return out/out.std()
    def curl(s,cell,octaves=4,fall=.6):
        """湧き出しの無い乱れ"""
        a=[s.noise(cell,octaves,fall) for _ in range(3)]; g=lambda q,i:(torch.roll(q,-1,i)-torch.roll(q,1,i))
        v=torch.stack([g(a[2],1)-g(a[1],2),g(a[0],2)-g(a[2],0),g(a[1],0)-g(a[0],1)]); return v/v.pow(2).sum(0).mean().sqrt()
    def move(s,dt):
        off=torch.stack([s.v[2],s.v[1],s.v[0]],-1)[None]*s.scale*dt
        a=torch.cat([s.v,s.T[None],s.d[None]])[None]; R=lambda q,g:P.grid_sample(q,g,align_corners=False,padding_mode='border')
        b=R(a,s.grid-off); f=b+.5*(a-R(b,s.grid+off))
        lo,hi=-P.max_pool3d(-b,3,1,1),P.max_pool3d(b,3,1,1); a=torch.minimum(torch.maximum(f,lo),hi)[0]*s.edge
        s.v,s.T,s.d=a[:3],a[3].clamp(min=0),a[4].clamp(min=0)
    def swirl(s,k,dt,where):
        g=lambda a,i:(torch.roll(a,-1,i)-torch.roll(a,1,i))/(2*s.dx)
        w=torch.stack([g(s.v[2],1)-g(s.v[1],2),g(s.v[0],2)-g(s.v[2],0),g(s.v[1],0)-g(s.v[0],1)]); m=w.norm(dim=0); n=torch.stack([g(m,i) for i in range(3)]); n=n/(n.norm(dim=0)+1e-3)
        s.v=s.v+k*dt*s.dx*torch.cross(n,w,dim=0)*where
    def solve(s,grow=None):
        div=sum(v-torch.roll(v,1,i) for i,v in enumerate(s.v))
        if grow is not None: q=grow*s.dx; div=div-(q-q.mean())
        p=torch.fft.irfftn(torch.fft.rfftn(div)*s.inv,s=s.shape); s.v=s.v-torch.stack([torch.roll(p,-1,i)-p for i in range(3)])
    def shot(s,thick,emit,lo,power,shade=1.6,rise=0):
        """正面（−y）から (6,Z,X)。濃さ、発光、左右上下の光"""
        a=s.d*thick*s.dx; see=torch.exp(-(torch.cumsum(a,1)-a)); w=see*(1-torch.exp(-a)); alpha=w.sum(1)
        dark=lambda i,f:torch.exp(-shade*((torch.cumsum(a.flip(i),i).flip(i) if f else torch.cumsum(a,i))-a))
        lit=[(w*dark(i,f)).sum(1)/alpha.clamp(min=1e-3) for i,f in ((0,True),(0,False),(2,True),(2,False))]
        hot=s.T if not rise else s.T*(.30+.70*((s.z-.06)/rise).clamp(0,1))     # 根元は燃える前の気体で、暗く青い
        E=(see*((hot-lo).clamp(min=0)/(1-lo)).clamp(max=1.6)**power).sum(1)*emit*s.dx
        return torch.stack([alpha,E,*lit]).transpose(1,2).flip(1)

def fire(shape=(224,224,336),seed=31,sub=6,pre=60,fps=30):
    b=Sim(shape,seed); dt=1/fps/sub; out=[]; r=(b.x**2+b.y**2).sqrt()
    n0,n1=b.noise(.22,3),b.noise(.22,3); per=16
    for i in range(-pre*sub,FR*sub):
        t=(i+pre*sub)*dt; k=(t*per)%1
        if int(t*per)!=int((t-dt)*per): n0,n1=n1,b.noise(.22,3)
        nz=n0*(1-k)+n1*k
        src=((.47+.12*nz-r)*9).clamp(0,1)*torch.exp(-((b.z-.11)/.06)**2)*(.35+.75*nz).clamp(0,1.5)
        c=min(1,30*dt); b.T=b.T+(1.25*src-b.T).clamp(min=0)*c; b.d=b.d+(src-b.d).clamp(min=0)*c
        b.v[2]+=dt*(30.*b.T); 
        if i%(2*sub)==0: ed=b.curl(.30,4)
        b.v=b.v+ed*dt*16.*(b.T*1.5).clamp(0,1)
        b.swirl(9.,dt,(b.T>.02))
        b.solve(1.1*b.T.clamp(0,1)); b.move(dt)
        b.T=b.T-dt*(.55+1.7*b.T**3+.22*b.z); b.T=b.T.clamp(min=0); b.d=b.d*np.exp(-dt*3.6); b.v=b.v*np.exp(-dt*.5)
        if i>=0 and i%sub==sub-1: out.append(b.shot(1.1,15.,.08,1.8,rise=.7))
    return torch.stack(out)

def burst(shape=(288,288,320),seed=12,sub=8,seconds=1.9):
    b=Sim(shape,seed); dt=seconds/FR/sub; out=[]; g=np.random.default_rng(seed)
    big=b.noise(.30,5); sml=b.noise(.12,4); R=0
    for k in range(24):
        h=(k+.5)/24; q0=2.39996*k+g.normal()*.35; w=np.array([np.sqrt(1-h*h)*np.cos(q0),np.sqrt(1-h*h)*np.sin(q0),h])+g.normal(size=3)*.12; c=w*.21*g.uniform(.3,1)*[1,1,1.25]+[0,0,.20]; q=.092*g.uniform(.6,1.3)
        dd=((b.x-c[0])**2+(b.y-c[1])**2+(b.z-c[2])**2).sqrt(); a=((q*(1+.22*big)-dd)*30).clamp(0,1); b.T=torch.maximum(b.T,a); b.v=b.v+torch.stack([a*float(x) for x in w*g.uniform(2.,6.5)])
    b.v-=(b.v*b.T).sum((1,2,3),keepdim=True)/b.T.sum()*b.T*torch.tensor([1.,1.,0.],device=DEV)[:,None,None,None]; b.d=b.T*1.; b.T=b.T*1.5; lump=(1+.55*sml+.4*big).clamp(.05,3)
    for i in range(FR*sub):
        t=i*dt; hot=(b.T/1.2).clamp(0,1)
        if i%(3*sub)==0: ed=b.curl(.26,5,.62)
        grow=(38*np.exp(-t/.05)+7*np.exp(-t/.25)+.5)*hot*(lump if t<.12 else 1)
        b.v=b.v+ed*dt*(22*np.exp(-t/.25)+2.2)*(b.d*2).clamp(0,1)
        b.v[2]+=dt*(5.2*b.T+.3*b.d); b.swirl(10.,dt,(b.d>.01)); b.solve(grow); b.move(dt)
        thin=P.avg_pool3d(b.d[None,None],9,1,4)[0,0]                              # まわりが薄い所（外側）ほど早く冷める
        b.T=b.T-dt*b.T*(.35+4.6*(1-thin.clamp(0,1))*min(1,t/.10)+.6*min(1,t/.4)); b.d=b.d*np.exp(dt*(2.4 if t<.25 else .2 if t<.8 else -1.1)); b.d=b.d.clamp(max=1.6); b.v=b.v*np.exp(-dt*1.5)
        if i%sub==0: out.append(b.shot(26.,30.,.22,2.2))
    return torch.stack(out)


def plume(shape=(256,256,384),seed=21,sub=6,pre=1,fps=15):
    """立ちのぼる煙。何も無い所から始まり、後ろの半分は立ちのぼり続ける"""
    b=Sim(shape,seed); dt=1/fps/sub; out=[]; r=(b.x**2+b.y**2).sqrt(); n0,n1=b.noise(.30,3),b.noise(.30,3); per=5; ed=b.curl(.34,4)
    for i in range(-pre*sub,FR*sub):
        t=(i+pre*sub)*dt; k=(t*per)%1
        if int(t*per)!=int((t-dt)*per): n0,n1=n1,b.noise(.30,3)
        nz=n0*(1-k)+n1*k; src=((.26+.08*nz-r)*9).clamp(0,1)*torch.exp(-((b.z-.12)/.08)**2)*(.55+.6*nz).clamp(0,1.6)
        c=min(1,14*dt); b.T=b.T+(src-b.T).clamp(min=0)*c; b.d=b.d+(1.1*src-b.d).clamp(min=0)*c
        b.v[2]+=dt*(7.5*b.T+1.2*b.d)
        if i%(3*sub)==0: ed=b.curl(.34,4)
        b.v=b.v+ed*dt*3.2*(b.d*3).clamp(0,1); b.swirl(9.,dt,(b.d>.01)); b.solve(); b.move(dt)
        m=b.d.sum((0,1))+1e-3                                                  # 片側へ流れて枠を出ないよう、高さごとに中央へ戻す
        for ax,q in ((0,b.x),(1,b.y)):
            c0=(b.d*q).sum((0,1))/m; u0=(b.d*b.v[ax]).sum((0,1))/m; b.v[ax]=b.v[ax]-dt*(1.5*c0+.7*u0)[None,None]*(b.d*4).clamp(0,1)
        b.T=b.T*np.exp(-dt*1.5); b.d=b.d*np.exp(-dt*(.22)); b.v=b.v*np.exp(-dt*.35)
        if i>=0 and i%sub==sub-1: out.append(b.shot(15.,0.,.5,1.))
    return torch.stack(out)


# 名前: (計算, 切り取る範囲 [左,右,上,下]（横の点数に対する割合）, 発光を0〜1へ直す強さ)
KIND = dict(fireball=(burst, (-.030, .975, .105, 1.111), 1.), blaze=(fire, (.054, .946, .446, 1.5), 1., .07), plume=(plume, (.0, .80, .32, 1.5), 1., .05, .2))


def fit(a, box, gain, foot=0, head=0):
    """→ (48, 6, 256, 256) 0〜1"""
    X=a.shape[3]; l,r,u,d=(q*X for q in box); n=CELL
    y=((torch.arange(n,device=DEV)+.5)/n*(d-u)+u)/a.shape[2]*2-1; x=((torch.arange(n,device=DEV)+.5)/n*(r-l)+l)/X*2-1
    y,x=torch.meshgrid(y,x,indexing='ij'); a=a.clone(); a[:,1]=1-torch.exp(-a[:,1]*gain)
    a[:,2:]*=a[:,:1]                                                     # 光の当たりは濃さで重み付けして縮める
    a=P.grid_sample(a,torch.stack([x,y],-1)[None].expand(len(a),-1,-1,-1),mode='bicubic',align_corners=False,padding_mode='zeros').clamp(0,1)
    a[:,2:]/=a[:,:1].clamp(min=2e-3)
    f=torch.ones(n,device=DEV); k=torch.linspace(0,1,14,device=DEV)**.8; f[:14]=k; f[-14:]=k.flip(0); side=f[None,:]; top=f.clone()[:,None]; top[-14:]=1
    a[:,:2]*=side*top                                                    # 枠で切れて見えないよう、端を薄くする
    if foot:                                                             # 炎の根元。まっすぐな切り口にせず、中央だけが下へ届く丸い底にする
        up=1-(torch.arange(n,device=DEV)+.5)/n; dx=(torch.arange(n,device=DEV)+.5)/n*2-1
        base=foot*(.25+2.6*dx**2+.22*torch.sin(9*dx+1)+.13*torch.sin(23*dx)); k=((up[:,None]-base[None])/(.8*foot)).clamp(0,1); a[:,:2]*=k*k*(3-2*k)
    if head:                                                             # 上へ行くほど、薄い所から消える（計算の天井で平らに見せない）
        k=((torch.arange(n,device=DEV)+.5)/n/head).clamp(0,1)[:,None]; k=k*k*(3-2*k); a[:,:2]=((a[:,:2]-.75*(1-k))/(1-.75*(1-k))).clamp(0,1)*k**.5
    return a.clamp(0,1)


def pack(a):
    out=np.zeros((3,FR//4,SIZE,SIZE,2),np.uint8)
    for i,f in enumerate(a):
        page,k=divmod(i,4); y,x=k//2*CELL,k%2*CELL
        for c in range(3): out[c,page,y:y+CELL,x:x+CELL]=np.rint(255*f[2*c:2*c+2].transpose(1,2,0))
    out[1:][:,out[0,...,0]==0]=0                                          # 何も無い所の光は書かない
    return out.reshape(-1,SIZE,SIZE,2)


def main(names=()):
    from .maps import REAL_FILES
    from . import splash
    from .edge import loosen
    from ..core.geom import ROOT
    for file,keys in REAL_FILES.items():
        if names and not set(names)&set(keys): continue
        path=ROOT/'assets/vfx'/file; old=np.load(path)['data'].reshape(-1,36,SIZE,SIZE,2) if path.is_file() else None; rows=[]
        for i,n in enumerate(keys):
            if names and n not in names: rows.append(old[i]); continue
            with torch.no_grad():
                if n=='splash': a=splash.sheet()
                else: make,*how=KIND[n]; a=fit(make(),*how)
                q=pack(a.cpu().numpy()); rows.append(loosen(q) if n=='fireball' else q); torch.cuda.empty_cache(); print(n,'完了',flush=True)
        np.savez_compressed(path,data=np.concatenate(rows))


if __name__=='__main__':
    main(sys.argv[1:])
