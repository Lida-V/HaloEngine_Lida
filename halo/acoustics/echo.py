"""箱面の一次・二次反射。幾何と方向補間はDLL、声別の位相と余韻はVoiceで保持。"""
import ctypes as ct
import numpy as np
from weakref import finalize
from scipy.signal import fftconvolve
from .fast import library
from .paths import absorption
from .kemar import measurements
from ..sound import SR


def prepare(space,wide=False):
    fn=((wide and getattr(library(),"ha_echo_v8",None)) or getattr(library(),"ha_echo_v7",None) or getattr(library(),"ha_echo_v6",None)
        or getattr(library(),"ha_echo_v5",None))
    if fn is None or len(space.walls)>8 or not hasattr(library(),"ha_echo_input_v1"): return None
    return Echo(space,fn)


class Echo:
    def __init__(self,space,fn,shared=None):
        self.fn=fn
        from .obstacles import Obstacles
        # poses と回折結果の書き込み領域は組ごとに独立させる。
        self.wide=fn.__name__=="ha_echo_v8"
        self.capacity=128 if self.wide else 32
        self.mesh=Obstacles(space,self.capacity)
        self.native_walls=self.wide or fn.__name__=="ha_echo_v7"
        self.chain=self.native_walls or fn.__name__=="ha_echo_v6"
        if self.native_walls:
            from .obstacles import diffraction_table
            self.passing=np.array([w["transmission"] for w in space.walls],np.float64)
            self.mesh.table=diffraction_table()
            self.mesh.args[-1]=self.mesh.table.ctypes.data
        fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*8+[ct.c_int]+[ct.c_void_p]*(6+int(self.chain)+int(self.native_walls))
        self.read=library().ha_echo_input_v1
        self.read.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
        lib=library()
        self.priority=getattr(lib,"ha_audio_scope",None)
        if self.priority: self.priority.argtypes=[ct.c_int]
        allocate=lib.ha_fft_wide_new if self.wide else lib.ha_fft_new
        allocate.restype=ct.c_void_p
        lib.ha_fft_free.argtypes=[ct.c_void_p]
        lib.ha_fft_free.restype=None
        self.allocate=allocate
        self.fft=None
        self.open_fft()
        self.convolve=lib.ha_fft_mix
        self.convolve.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]+[ct.c_void_p]*3
        self.slots=np.empty(self.capacity,dtype=np.dtype([("now",np.uintp),("old",np.uintp),
                   ("length",np.int32),("prior",np.int32),("cached",np.int32)],align=True))
        self.saved=[None]*self.capacity
        self.blocks=np.empty((self.capacity,4608,2),np.float32)
        self.overlap=getattr(lib,"ha_echo_sum",None)
        if self.overlap:
            self.overlap.argtypes=[ct.c_int]+[ct.c_void_p]*5
            self.overlap.restype=None
            self.previous_blocks=np.empty_like(self.blocks)
            self.lengths=np.empty(self.capacity,np.int32)
        self.tail_cache=False
        self.dry=np.empty((2*self.capacity,400),np.float32)
        if self.wide: self.partial=np.empty_like(self.dry)
        self.pcm=np.empty(self.capacity,np.uintp)
        self.meta=np.empty((self.capacity,10),np.float64)
        self.stream=(ct.c_void_p*6)(self.slots.ctypes.data,self.dry.ctypes.data,None,None,
                                   self.pcm.ctypes.data,self.meta.ctypes.data)
        self.order=space.s["bounces"] if space.s["paths"] else 0
        # 32声ごとのFFTと余韻を独立させ、読み取り専用の吸音表は共用する。
        if shared:
            self.geom,self.rings=shared.geom,shared.rings
            self.filters,self.through=shared.filters,shared.through
            self.table,self.taps=shared.table,shared.taps
        else:
            self._tables(space)
        self._buffers(space)
        if self.wide:
            # 先頭の128声が一斉に書き込む領域は、ロード中に物理ページを確保する。
            for data in (self.dry,self.blocks,self.previous_blocks,self.ir,self.history,self.partial):
                data.fill(0)
        if self.wide:
            # 先頭の128声が一斉に書き込む領域は、ロード中に物理ページを確保する。
            for data in (self.dry,self.blocks,self.previous_blocks,self.ir,self.history,self.partial):
                data.fill(0)

    def open_fft(self):
        if self.fft: return
        self.fft=self.allocate()
        if not self.fft: raise MemoryError("音響FFTの準備に失敗しました")
        self.free_fft=finalize(self,library().ha_fft_free,self.fft)

    def close_fft(self):
        self.free_fft()
        self.fft=None
        self.group=[]
        self.clips=[]
        self.saved=[None]*self.capacity
        self.tail_cache=False

    def _tables(self,space):
        self.geom=np.array([[*w["min"],*w["max"],*w["velocity"],w["reflection"]]
                            for w in space.walls],np.float64)
        self.rings=np.zeros((14,42),np.float64)
        points=[]
        count=0
        for i,(el,(az,h)) in enumerate(sorted(measurements().items())):
            if el!=10*i-40 or not 1<=len(az)<=40 or h.shape!=(len(az),140,2):
                raise ValueError("実測両耳応答の配列が異なります")
            self.rings[i,:2+len(az)]=[count,len(az),*az]
            count+=len(az)
            points.append(h)
        if len(points)!=14: raise ValueError("実測仰角が不足しています")
        base=np.ascontiguousarray(np.concatenate(points),np.float32)
        # 畳み込みと方向補間は線形。測定点ごとに吸音を適用して壁の組で共有する。
        bands=[(0.,0.,0.)]+[tuple(w["absorption"]) for w in space.walls]
        self.filters={}
        self.table=np.zeros((len(bands),len(bands)),np.uintp)
        self.taps=np.zeros(self.table.shape,np.int32)
        for i,a in enumerate(bands):
            for j,b in enumerate(bands):
                if j and (not i or i==j or self.order<2): continue
                key=tuple(sorted((a,b)))
                if key not in self.filters:
                    h=np.convolve(absorption(a)[0],absorption(b)[0]).astype(np.float32)
                    data=base*h[0] if len(h)==1 else fftconvolve(base,h[None,:,None],axes=1)
                    self.filters[key]=np.ascontiguousarray(data,np.float32)
                data=self.filters[key]
                self.table[i,j]=data.ctypes.data
                self.taps[i,j]=data.shape[1]
        tr=space.s["transmission"]
        a=.08+.45*tr
        filt=a*(1-a)**np.arange(96)*tr
        self.through=np.ascontiguousarray(fftconvolve(base,filt[None,:,None],axes=1),np.float32)
        self.table=np.append(self.table,np.uintp(self.through.ctypes.data))
        self.taps=np.append(self.taps,np.int32(self.through.shape[1]))

    def _buffers(self,space):
        tr=space.s["transmission"]
        self.sources=np.empty((self.capacity,4),np.float64)
        self.ear=np.empty(16,np.float64)
        self.ear[12:]=space.s["ref"],space.s["doppler"],tr,space.s["mesh_edges"]
        self.ir=np.empty((self.capacity,4096,2),np.float32)
        self.history=np.empty_like(self.ir)
        self.group=[]
        self.clips=[]
        self.start=np.empty(self.capacity,np.float64)
        self.ir_address=self.ir.ctypes.data+np.arange(self.capacity,dtype=np.uintp)*self.ir.strides[0]
        self.prior_address=self.history.ctypes.data+np.arange(self.capacity,dtype=np.uintp)*self.history.strides[0]
        self.sizes=np.empty(self.capacity,np.int32)
        self.args=[x.ctypes.data for x in (self.geom,self.rings,self.table,self.taps,
                                           self.ear,self.sources,self.ir,self.sizes)]
        self.processed=self.fallback=0
        self.clear_direct=None
        self.clear_blocks=0
        self.borrowed=False
        self.continued=0
        self.stride=1
        self.phase=self.step=self.reused=0
        self.last_order=None
        self.last_state=None

    def _hold(self,voices,out):
        # 前回の応答を保持しても入力の位相と余韻は毎刻み進める。
        count=len(voices)
        if not self.read(count,400,False,self.pcm.ctypes.data,self.meta.ctypes.data,
                         self.ear.ctypes.data,self.dry.ctypes.data):
            raise ValueError("反射音の読み出し位置を確認してください")
        slots=self.slots[:count]
        slots["now"]=self.prior_address[:count]
        slots["old"]=self.prior_address[:count]
        slots["prior"]=slots["length"]
        slots["cached"]=1
        if not self.convolve(self.fft,count,False,self.slots.ctypes.data,self.dry.ctypes.data,
                             self.blocks.ctypes.data):
            raise ValueError("反射音の保持に失敗しました")
        self.overlap(count,self.slots.ctypes.data,self.previous_blocks.ctypes.data,
                     self.blocks.ctypes.data,self.lengths.ctypes.data,out.ctypes.data)
        self.previous_blocks,self.blocks=self.blocks,self.previous_blocks
        self.meta[:count,3]+=400/SR
        self.group=voices.copy()
        self.borrowed=True
        self.processed+=count
        self.reused+=1
        for i,v in enumerate(voices):
            v.tail=self.previous_blocks[i,400:self.lengths[i]]
            v.cursor=float(self.meta[i,1])
            v.last_ratio=float(self.meta[i,2])
            v.clock=float(self.meta[i,3])
        return out

    def _release(self):
        # 前回の配列を参照する声が他の組へ移っても書き戻さない。別組と並行でも安全。
        if self.borrowed:
            self.history=np.empty_like(self.history)
            self.previous_blocks=np.empty_like(self.previous_blocks)
            self.prior_address=self.history.ctypes.data+np.arange(self.capacity,dtype=np.uintp)*self.history.strides[0]
            self.borrowed=False

    def prepare_direct(self):
        if self.mesh.items or self.geom[:,6:9].any(): return
        from .fast import Direct
        self.clear_direct=Direct()

    def unobstructed(self,voices,eye):
        # 余韻の長い声は畳み込み側で消化する。壁との交差を否定できた組だけ切替。
        if not all(len(v.tail)<=139 and (v.last_ir is None or len(v.last_ir)<=140)
                   and v.x.dtype==np.float32 and v.x.ndim==1 and v.x.flags.c_contiguous for v in voices):
            return False
        points=np.array([v.position+v.velocity*v.clock for v in voices]+[eye])
        lo,hi=points.min(axis=0),points.max(axis=0)
        return np.all(np.any((hi<self.geom[:,:3]-1.e-6)|(lo>self.geom[:,3:6]+1.e-6),axis=1))

    def mix(self,voices,n,listener,*,order=None):
        if order is None: order=self.order
        order=min(order,self.order)
        for v in voices:
            if getattr(v,"echo_order",self.order)!=order: v.previous=None
            v.echo_order=order
        if not 1<=len(voices)<=self.capacity: raise ValueError(f"同時音数は1〜{self.capacity}")
        if not order and n==400 and self.clear_direct and self.unobstructed(voices,listener[0]):
            self._release()
            self.group=[]
            self.clips=[]
            self.tail_cache=False
            self.clear_blocks+=1
            return self.clear_direct.mix(voices,listener)
        self.ear[:12].reshape(4,3)[:]=listener
        state=self.ear[:12].tobytes()
        # 全声が続き、個別処理を挟まないときだけ位置・変速・音源の表を使い回す。
        count=len(voices)
        same=(n==400 and voices==self.group and
              all(v.last_ir is self.saved[i] and v.x is self.clips[i] and v.clock==self.meta[i,3]
                  for i,v in enumerate(voices)))
        self.group=[]
        if not same:
            self._release()
            self.clips=[]
        changed=[]
        valid=[]
        kernels=[]
        out=np.zeros((n,2),np.float32)
        self.step+=1
        if (self.stride>1 and same and self.tail_cache and self.native_walls
                and self.step%self.stride!=self.phase and order==self.last_order
                and self.last_state==state):
            return self._hold(voices,out)
        self.last_order,self.last_state=order,state
        # 初回も1回の呼び出しで処理する。前の応答や余韻が残る組は通常の切替処理へ。
        fresh=(self.wide and not same and n==400 and
               all(v.last_ir is None and not len(v.tail) and v.x.dtype==np.float32 and
                   v.x.ndim==1 and v.x.flags.c_contiguous for v in voices))
        if fresh:
            self.clips=[v.x for v in voices]
            for i,v in enumerate(voices):
                self._input(i,v)
            self.lengths[:count]=n
            self.tail_cache=True
        if same or fresh:
            meta=self.meta[:count]
            self.sources[:count,:3]=meta[:,4:7]+meta[:,7:]*meta[:,3:4]
            self.sources[:count,3]=self.start[:count]+meta[:,3]
            changed=voices
        for v in (() if same or fresh else voices):
            if ((n!=400 and not (self.wide and 0<n<400)) or v.x.dtype!=np.float32 or v.x.ndim!=1 or not v.x.flags.c_contiguous
                    or (v.last_ir is not None and (len(v.last_ir)>4096 or not v.last_ir.flags.c_contiguous))):
                out+=v.pull(n,listener)
                self.fallback+=1
                continue
            if v.static and v.previous==state and v.last_ir is not None:
                valid.append(v)
                kernels.append(v.last_ir)
            else:
                i=len(changed)
                self.sources[i,:3]=v.position+v.velocity*v.clock
                self.sources[i,3]=v.e["t"]+v.clock
                changed.append(v)
        combined=False
        if changed:
            self.mesh.update(self.sources[:len(changed),3])
            extra=()
            if self.chain:
                if same or fresh:
                    if not self.wide and not self.read(count,n,True,self.pcm.ctypes.data,self.meta.ctypes.data,
                                     self.ear.ctypes.data,self.dry.ctypes.data):
                        raise ValueError("反射音の読み出し位置を確認してください")
                    self.stream[2]=None if fresh else self.history.ctypes.data
                    self.stream[3]=self.blocks.ctypes.data
                extra=(self.stream if same or fresh else None,)
                if self.native_walls: extra+=(self.passing.ctypes.data,)
            status=self.fn(len(changed),len(self.geom),order,*self.args,*self.mesh.args,self.fft,*extra)
            if not status:
                raise ValueError("反射の計算条件を確認してください")
            combined=status==2
            if self.borrowed and not combined: self._release()
            if self.ear[15]:
                k=len(changed)
                self.mesh.occluded_edges+=int(np.count_nonzero((self.mesh.extra[:k]>=0)&(self.sizes[:k]>0)))
            if combined and self.tail_cache and self.native_walls:
                # 全声を一括で畳み込めたら、応答と余韻を二重バッファのまま引き渡す。
                self.overlap(count,self.slots.ctypes.data,self.previous_blocks.ctypes.data,
                             self.blocks.ctypes.data,self.lengths.ctypes.data,out.ctypes.data)
                self.history,self.ir=self.ir,self.history
                self.ir_address,self.prior_address=self.prior_address,self.ir_address
                self.args[-2]=self.ir.ctypes.data
                self.previous_blocks,self.blocks=self.blocks,self.previous_blocks
                self.meta[:count,3]+=n/SR
                self.group=voices.copy()
                self.borrowed=True
                self.continued+=int(same)
                self.processed+=count
                for i,v in enumerate(voices):
                    v.last_ir=self.saved[i]=self.history[i,:self.sizes[i]]
                    v.tail=self.previous_blocks[i,n:self.lengths[i]]
                    v.cursor=float(self.meta[i,1])
                    v.last_ratio=float(self.meta[i,2])
                    v.previous=state if v.static else None
                    v.clock=float(self.meta[i,3])
                return out
            for i,v in enumerate(changed):
                m=int(self.sizes[i])
                if m<=0:
                    # 遮蔽・回折・長い経路は丸めず従来の処理へ渡す。
                    out+=v.pull(n,listener)
                    self.fallback+=1
                    continue
                valid.append(v)
                kernels.append(self.ir[i,:m].copy())
        if not valid: return out
        self.processed+=len(valid)
        count=len(valid)
        fade=any(v.last_ir is not None and v.last_ir is not h for v,h in zip(valid,kernels))
        dry=self.dry
        contiguous=len(changed)==len(valid)==len(voices)
        if same and contiguous and not combined:
            slots=self.slots[:count]
            slots["old"]=self.prior_address[:count]
            slots["now"]=self.ir_address[:count]
            slots["prior"]=slots["length"]
            slots["length"]=self.sizes[:count]
            slots["cached"]=1
        for i,v in (() if same and contiguous else enumerate(valid)):
            h=kernels[i]
            old=h if v.last_ir is None else v.last_ir
            self.slots[i]=(h.ctypes.data,old.ctypes.data,len(h),len(old),self.saved[i] is old)
            self._input(i,v)
        # 端数は変速とフェードを実標本数で計算してからFFT入力だけを400に埋める。
        source=self.partial if n!=400 else dry
        if not combined and not self.read(count,n,fade,self.pcm.ctypes.data,self.meta.ctypes.data,self.ear.ctypes.data,source.ctypes.data):
            raise ValueError("反射音の読み出し位置を確認してください")
        if n!=400:
            rows=count*(2 if fade else 1)
            dry[:rows,:n]=source.ravel()[:rows*n].reshape(rows,n)
            dry[:rows,n:]=0
        if not combined and not self.convolve(self.fft,count,fade,self.slots.ctypes.data,dry.ctypes.data,self.blocks.ctypes.data):
            raise ValueError("音響FFTの長さを確認してください")
        blocks=self.blocks
        batched=same and contiguous and self.tail_cache
        self.tail_cache=False
        if batched:
            self.overlap(count,self.slots.ctypes.data,self.previous_blocks.ctypes.data,
                         blocks.ctypes.data,self.lengths.ctypes.data,out.ctypes.data)
        if n==400 and contiguous and (same or not all(v.static for v in valid)):
            self.group=valid
            if not same: self.clips=[v.x for v in valid]
            # 前回の連続領域を次回の畳み込みまで保持。個別処理に戻る声は自身のコピーを使う。
            self.history,self.ir=self.ir,self.history
            self.ir_address,self.prior_address=self.prior_address,self.ir_address
            self.args[-2]=self.ir.ctypes.data
            self.meta[:count,3]+=n/SR
            if self.overlap and (batched or all(len(v.tail)<=blocks.shape[1] for v in valid)):
                self.tail_cache=True
                self.previous_blocks,self.blocks=blocks,self.previous_blocks
        for i,v in enumerate(valid):
            if batched:
                block=blocks[i,:self.lengths[i]]
            else:
                length=n-1+max(len(kernels[i]),0 if v.last_ir is None else len(v.last_ir))
                total=max(length,len(v.tail))
                block=blocks[i,:total]
                if total>len(block): block=np.pad(block,((0,total-len(block)),(0,0)))
                block[length:]=0
                block[:len(v.tail)]+=v.tail
                out+=block[:n]
                if self.tail_cache: self.lengths[i]=total
            v.tail=block[n:].copy()
            v.cursor=float(self.meta[i,1])
            v.last_ir=kernels[i]
            self.saved[i]=kernels[i]
            v.last_ratio=float(self.meta[i,2])
            v.previous=state if v.static else None
            v.clock+=n/SR
        return out

    def _input(self,i,v):
        self.pcm[i]=v.x.ctypes.data
        self.meta[i,:4]=len(v.x),v.cursor,v.last_ratio or 0.,v.clock
        self.meta[i,4:7]=v.position
        self.meta[i,7:]=v.velocity
        self.start[i]=v.e["t"]
