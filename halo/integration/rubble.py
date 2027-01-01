"""EI05 1回の破断と、その後の破片・周囲の物との衝突。"""
import numpy as np

from ..physics.rapier import RapierWorld, ShardWorld
from ..physics.shapes import mat_to_quat, quat_to_mat
from ..vfx.fracture import Structure
from .events import Timeline


class Collapse:
    """接合判定をStructureで一度解き、以後はRapierだけで動かす。"""
    def __init__(self, design, hit, *, objects=(), portable=False, streaming=False, workers=0):
        wall = Structure(dict(design,hits=[hit]),release_only=streaming)
        self.start = next(iter(wall.hits))
        wall.hit(wall.hits[self.start][0])
        # 初速を渡す1回だけ丸める。破断の判定と各刻みの計算精度は変えない。
        if portable:
            wall.a[:wall.n,3:9]=np.round(wall.a[:wall.n,3:9],12)
        self.count = wall.n
        self.broken = wall.broken.copy()
        self.world = (ShardWorld if streaming else RapierWorld)(workers=workers)
        self.seed = wall.q["seed"]
        for i,row in enumerate(wall.a):
            moving = i<wall.n and wall.broken[i]
            self.world.add_box(row[18:21],pos=row[:3],rot=mat_to_quat(row[9:18].reshape(3,3)),
                vel=row[3:6],ang_vel=row[6:9],mass=wall.mass[i] if moving else 0.,
                restitution=wall.q["bounce"],friction=wall.q["friction"],
                name=f"shard{i}" if i<wall.n else f"ground{i-wall.n}")
        for b in objects:
            self.world.add_body(b)
        self.names = [b.name for b in self.world.bodies]
        self.timeline = Timeline(["wall",*self.names])
        self.previous = {}

    def step(self):
        tick = self.start + self.world.step_count
        self.world.step()
        current = {}
        for fraction,c in self.world.contact_samples:
            if c.jn<=0:
                continue
            i,j = c.a_idx,c.b_idx
            normal = c.normal
            if i>j:
                i,j,normal=j,i,-normal
            if (i,j) in current:
                current[i,j]["impulse_Ns"]+=float(c.jn)
                continue
            current[i,j] = dict(a=self.names[i],b=self.names[j],point_m=c.point.tolist(),
                normal=normal.tolist(),impulse_Ns=float(c.jn),fraction=fraction)
        rows=[]
        for seq,key in enumerate(sorted(current.keys() | self.previous.keys())):
            if key in current:
                data = current[key]
                kind = "stay" if key in self.previous else "begin"
            else:
                data = dict(self.previous[key],impulse_Ns=0.,fraction=0.)
                kind = "end"
            rows.append(dict(data,v=1,tick=tick,source="wall",seq=seq,
                             kind="contact."+kind,seed=self.seed))
        self.timeline.insert(rows)
        self.previous=current
        return rows

    def stream(self, *, lead=8, steps=None):
        """破断直後からの描画・効果用。通常のstepと混在させず、通知は返却配列から読む。"""
        if self.world.step_count:
            raise RuntimeError("先行計算は破断直後から開始してください")
        return ShardStream(self.world,lead=lead,count=self.count,steps=steps,start=self.start)

    def poses(self):
        if isinstance(self.world,ShardWorld):
            return self.world.transforms(self.count)
        return np.array([np.r_[b.pos,quat_to_mat(b.rot).ravel()]
                         for b in self.world.bodies[:self.count]])


class ContactFrames:
    """連続する正の力積を begin=1, stay=2, end=3 に分ける。
    列は物体番号2、点3、法線3、深さ、力積、刻み内の時刻、種類。順番は物体番号順。
    """
    def __init__(self):
        self.keys=np.empty(0,np.int64)
        self.previous=np.empty((0,11))

    def update(self, samples):
        x=samples[samples[:,9]>0]
        flip=x[:,0]>x[:,1]
        x[flip,:2]=x[flip,1::-1]
        x[flip,5:8]*=-1
        keys=(x[:,0].astype(np.int64)<<32) | x[:,1].astype(np.int64)
        order=np.argsort(keys,kind='stable')
        keys,x=keys[order],x[order]
        if len(keys)>1 and (keys[1:]==keys[:-1]).any():
            first=np.r_[True,keys[1:]!=keys[:-1]]
            total=np.zeros(int(first.sum()))
            # 同じ組の力積を刻み内の順に足す。位置と法線には先頭を使う。
            np.add.at(total,np.cumsum(first)-1,x[:,9])
            keys,x=keys[first],x[first]
            x[:,9]=total
        if np.array_equal(keys,self.keys):
            result=np.empty((len(keys),12))
            result[:,:11]=x
            result[:,11]=2
        else:
            # Both inputs are sorted and unique. Avoid numpy.unique's first-call
            # module loading on the input frame.
            both=np.concatenate((keys,self.keys))
            both.sort()
            union=both[np.r_[True,both[1:]!=both[:-1]]]
            result=np.zeros((len(union),12))
            gone=np.searchsorted(union,self.keys)
            result[gone,:9]=self.previous[:,:9]
            result[gone,11]=3
            current=np.searchsorted(union,keys)
            result[current,:11]=x
            result[current,11]=1+(result[current,11]==3)
        self.keys=keys
        self.previous=x
        return result


class ShardStream:
    """確定した初速から120 Hzを先行計算。stepと接触通知は省略せず、満杯時は待つ。
    開始後は終了までこのストリームだけがworldを進める。利用側は返された配列を読む。
    """
    def __init__(self,world,*,lead=8,count=None,steps=None,start=0):
        from queue import Queue
        from threading import Event,Thread
        if not isinstance(world,ShardWorld) or world.contact_listener is not None:
            raise ValueError("接触リスナーのないShardWorldを指定してください")
        if type(lead)!=int or not 0<=lead<=120:
            raise ValueError("先行数は0〜120刻みです")
        if steps is not None and (type(steps)!=int or steps<1):
            raise ValueError("刻み数は正の整数です")
        if count is not None and (type(count)!=int or not 0<=count<=len(world.bodies)):
            raise ValueError("出力する物体数が不正です")
        self.world=world
        self.count=count
        self.steps=steps
        self.start=start+world.step_count
        self._queue=Queue(lead) if lead else None
        self._direct=ContactFrames() if not lead else None
        self._stop=Event()
        self._ready=Event()
        self._thread=Thread(target=self._produce,daemon=True) if lead else None
        self._used=0
        self._entered=False
        self.waits=0

    def _put(self,frame):
        from queue import Full
        while not self._stop.is_set():
            try:
                self._queue.put(frame,timeout=.05)
                if self._queue.full(): self._ready.set()
                return
            except Full:
                continue

    def _produce(self):
        from time import perf_counter_ns
        try:
            events=ContactFrames()
            i=0
            while not self._stop.is_set() and (self.steps is None or i<self.steps):
                t=perf_counter_ns()
                self.world.step()
                poses=self.world.transforms(self.count)
                contacts=events.update(self.world.contact_rows)
                self._put((self.start+i,poses,contacts,(perf_counter_ns()-t)/1e6))
                i+=1
        except BaseException as exc:
            self._put(exc)
        finally:
            self._ready.set()

    def __enter__(self):
        if self._stop.is_set() or self._entered or getattr(self.world,'_stream_thread',None) is not None:
            raise RuntimeError("使用中または終了済みのストリームです")
        self.world.prepare()
        self._entered=True
        if self._direct is not None:
            # Queue(0) は無制限。同期時はワーカーもキューも作らない。
            self.world._stream_thread=self
            return self
        self.world._stream_thread=self._thread
        try:
            self._thread.start()
            self._ready.wait()
        except BaseException:
            self.close()
            raise
        return self

    def __iter__(self):
        return self

    def __next__(self):
        if not self._entered or self._stop.is_set() or self._used==self.steps:
            raise StopIteration
        if self._direct is not None:
            from threading import current_thread
            from time import perf_counter_ns
            if self.world._stream_thread is not self:
                raise RuntimeError("同期計算中です")
            self.world._stream_thread=current_thread()
            try:
                t=perf_counter_ns()
                self.world.step()
                pose=self.world.transforms(self.count)
                rows=self._direct.update(self.world.contact_rows)
                self._used+=1
                return self.start+self._used-1,pose,rows,(perf_counter_ns()-t)/1e6
            finally:
                self.world._stream_thread=self
        from queue import Empty
        try:
            result=self._queue.get_nowait()
        except Empty:
            self.waits+=1
            # close()後は生産側も投入をやめる。空のキューで永久に待たない。
            while not self._stop.is_set():
                try:
                    result=self._queue.get(timeout=.025)
                    break
                except Empty:
                    continue
            else:
                raise StopIteration
        if self._stop.is_set():
            raise StopIteration
        if isinstance(result,BaseException):
            self.close()
            raise result
        self._used+=1
        return result

    def close(self):
        if not self._stop.is_set():
            self._stop.set()
            if self._thread is not None and self._thread.ident is not None:
                self._thread.join()
            if self._entered:
                self.world._stream_thread=None

    def __exit__(self,*args):
        self.close()
