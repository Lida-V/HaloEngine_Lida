"""剛球の散乱から作る両耳の応答。音の読出し位相と畳み込みの尾は刻みをまたいで保持。"""
from functools import lru_cache
import numpy as np
from scipy.special import spherical_jn, spherical_yn, eval_legendre
from scipy.signal import fftconvolve
from scipy.fft import rfft, irfft
from ..sound import SR


@lru_cache(maxsize=4)
def sphere(radius):
    # 遠方からの平面波。表面の法線速度0から各次数の散乱係数を求める。
    n=512
    k=2*np.pi*np.fft.rfftfreq(n,1/SR)[1:]*radius/343.
    order=np.arange(int(k[-1]+20))[:,None]
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        derivative=spherical_jn(order,k,True)-1j*spherical_yn(order,k,True)
        harmonics=(2*order+1)*(1j**order)*(-1j)/(k*k*derivative)
    mu=np.linspace(-1,1,129)
    H=eval_legendre(order,mu).T@np.nan_to_num(harmonics)
    H=np.column_stack([np.ones(len(mu)),H])
    h=np.roll(np.fft.irfft(H,n),64,axis=1)[:,:256].copy()
    h[:,:12]*=np.linspace(0,1,12)
    h[:,-32:]*=np.linspace(1,0,32)
    h/=h.sum(axis=1,keepdims=True)
    return h.astype(np.float32)


def ears(radius,pan):
    table=sphere(radius)
    z=(1+np.clip(pan,-1,1))*64.
    i=min(127,int(z))
    w=z-i
    right=table[i]*(1-w)+table[i+1]*w
    left=table[128-i]*(1-w)+table[127-i]*w
    return np.stack([left,right],axis=1)*np.float32(2**-.5)


class Late:
    """残響を固定刻みに分割。現在と過去の入力のFFTを再利用する。"""
    def __init__(self,space,n):
        self.n=n
        count=(len(space.ir)+n-1)//n
        padded=np.zeros((count*n,2),np.float32)
        padded[:len(space.ir)]=space.ir*space.s["wet"]
        from .fast import library
        self.dll=library()
        self.filters=np.ascontiguousarray(rfft(padded.reshape(count,n,2),n=2*n,axis=1),np.complex64)
        self.spectrum=np.empty((n+1,2),np.complex64)
        self.history=np.zeros((2*count,n+1),np.complex64)
        self.overlap=np.zeros((n,2),np.float32)
        self.index=0
        self.left=0

    def process(self,x):
        count=len(self.filters)
        self.left=count if np.any(x) else max(0,self.left-1)
        i=self.index=(self.index-1)%count
        self.history[i]=self.history[i+count]=rfft(x.mean(1),n=2*self.n)
        if self.dll is None:
            z=np.einsum("kf,kfc->fc",self.history[i:i+count],self.filters)
        else:
            z=self.spectrum
            self.dll.ha_late_v1(count,self.n+1,self.history[i].ctypes.data,self.filters.ctypes.data,z.ctypes.data)
        y=irfft(z,n=2*self.n,axis=0)
        result=x+y[:self.n]+self.overlap
        self.overlap=y[self.n:]
        return result


class Voice:
    def __init__(self,x,event,space):
        self.x=x
        self.e=event
        self.space=space
        self.cursor=0.
        self.last_ratio=None
        self.last_ir=None
        self.tail=np.empty((0,2),np.float32)
        self.position=np.asarray(event.get("pos",[0,0,0]),float)
        self.velocity=np.asarray(event.get("velocity",[0,0,0]),float)
        self.clock=0.
        self.static=not (self.velocity.any() or space.moving or any(any(w["velocity"]) for w in space.walls))
        if any(p.get("keys") for p in space.s.get("portals",[])): self.static=False
        self.previous=None

    def pull(self,n,listener):
        y=np.zeros((n,2),np.float32)
        if self.cursor<len(self.x):
            state=tuple(np.asarray(v).tobytes() for v in listener) if self.static else None
            if self.static and self.previous==state:
                ir,r=self.last_ir,self.last_ratio
            else:
                event=dict(self.e,t=self.e["t"]+self.clock,pos=self.position+self.velocity*self.clock)
                gains,r,tr=self.space.factors(event,listener)
                if getattr(self,"simple",False):
                    ir=(gains*tr)[None,:].astype(np.float32)
                else:
                    ir=self.space.impulse(event,listener,gains,tr)
                self.previous=state
            if r==1 and self.last_ratio in (None,1.) and self.cursor.is_integer():
                i=int(self.cursor)
                dry=self.x[i:i+n]
                if len(dry)<n: dry=np.pad(dry,(0,n-len(dry)))
                self.cursor+=n
            else:
                ratio=np.linspace(self.last_ratio if self.last_ratio is not None else r,r,n,endpoint=False)
                at=self.cursor+np.cumsum(ratio)
                self.cursor=float(at[-1])
                q=at-ratio
                i=np.minimum(q.astype(int),len(self.x)-1)
                dry=np.where(q<len(self.x),self.x[i]+(q-i)*(self.x[np.minimum(i+1,len(self.x)-1)]-self.x[i]),0.)
            self.last_ratio=r
            # 振幅を滑らかに乗り換え、直前のブロックの遅延成分も重ねる。
            if self.last_ir is None or ir is self.last_ir or (ir.shape==self.last_ir.shape and np.array_equal(ir,self.last_ir)):
                parts=[(dry,ir)]
            else:
                w=np.linspace(0.,1.,n)
                parts=[(dry*(1-w),self.last_ir),(dry*w,ir)]
            self.last_ir=ir
            z=np.zeros((max(n+max(len(h) for _,h in parts)-1,len(self.tail)),2),np.float32)
            z[:len(self.tail)]=self.tail
            for data,h in parts:
                if len(h)==1: result=data[:,None]*h
                elif len(h)<320:
                    result=np.column_stack([np.convolve(data,h[:,k]) for k in (0,1)])
                else:
                    result=fftconvolve(data.astype(np.float32)[:,None],h,axes=0)
                z[:len(result)]+=result
            y[:]=z[:n]
            self.tail=z[n:].copy()
        else:
            m=min(n,len(self.tail))
            y[:m]=self.tail[:m]
            self.tail=self.tail[m:]
        self.clock+=n/SR
        return y

    @property
    def done(self):
        return self.cursor>=len(self.x) and not len(self.tail)


def follow(room,x,e,cams,limit):
    from .scene import listener
    voice=Voice(x,e,room)
    blocks=[]
    while not voice.done and limit>0:
        n=min(limit,800)
        blocks.append(voice.pull(n,listener(cams,e["t"]+voice.clock,room.measured)))
        limit-=n
    return np.concatenate(blocks) if blocks else np.empty((0,2),np.float32)
