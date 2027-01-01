"""EI16 地上の箱壁用の固定カメラ。初期化では静止した壁だけを描く。"""
import ctypes as ct
from threading import get_ident
from time import perf_counter
import sys
import numpy as np
from ..core.render import Renderer,look_at,perspective
from ..core.geom import make,Material,ptr
from ..spec import normalize
from ..vfx.setting import floor
from .instant import frame_priority

_Tick=ct.CFUNCTYPE(ct.c_int)


class _FrameSettings:
    """Keep the second call's constant buffer locally, after the sky probe is ready."""
    def __init__(self,driver):
        self.driver=driver
        self.frame=None

    def __getattr__(self,key):
        return getattr(self.driver,key)

    def hr_render(self,params,*args):
        # geom.ptr keeps the numpy array alive. Never infer a buffer length from an address.
        values=getattr(params,'_arr',None)
        if isinstance(values,np.ndarray) and values.dtype==np.float32 and values.shape==(192,):
            self.frame=values.copy()
        return self.driver.hr_render(params,*args)


class SceneWall:
    """現在の姿勢を通常の場面へ送る。offsetは絵の配置だけに使う。"""
    def __init__(self,r,wall,*,name='wall',offset=None):
        self.renderer=r
        self.offset=None if offset is None else np.asarray(offset,np.float32)
        if self.offset is not None and (self.offset.shape!=(3,) or not np.isfinite(self.offset).all()):
            raise ValueError('壁の位置を確認してください')
        if name in r.mesh:raise ValueError('壁の名前が重複しています')
        n=self.n=wall.count
        pose=wall.poses()
        if wall.tick or not 1<=n<=1024 or not np.allclose(wall.wall.a[:n,18:21],[.15,.09,.11],rtol=0,atol=1e-10):
            raise ValueError('初期状態の標準壁を指定してください')
        v=self.corners=np.array([[x,y,z] for x in (-.147,.147) for y in (-.088,.088) for z in (-.108,.108)])
        f=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
        faces=(f[None,:,:]+np.arange(n)[:,None,None]*8).reshape(-1,4)
        mats=[Material('stone'+str(i),c,role='world',world=True,ink=.3) for i,c in enumerate(
            [(.65,.37,.2),(.49,.24,.105),(.44,.22,.12),(.53,.29,.14)])]
        part=self.part=make(name,(v+pose[:,None,:3]).reshape(-1,3),faces,mats,
                  np.repeat(np.random.default_rng(1).integers(4,size=n),6))
        r.add(part,skip_weld=True)
        self.mesh,self.data=r.mesh[part.name]
        self.normals=self.data['sn'].reshape(n,8,3).copy()
        if self.offset is not None:self.upload(pose)

    def upload(self,p):
        if p.shape!=(self.n,12) or not np.isfinite(p).all():
            raise ValueError('箱の姿勢を確認してください')
        r=self.renderer
        r._bind()
        rot=p[:,3:].reshape(-1,3,3).transpose(0,2,1)
        self.data['sn']=self.data['n']=(self.normals@rot).reshape(-1,3)
        self.data['p']=(self.corners@rot+p[:,None,:3]).reshape(-1,3)
        if self.offset is not None:self.data['p']+=self.offset
        r.d.hr_update(self.mesh,ptr(self.data))


class WallView:
    """Fixed EI16 test wall, visible RGB result at every input. No future poses."""
    def __init__(self,wall,size=(960,540),yaw=22,style='real',profile=False,*,notify=False):
        if sys.platform!='win32':
            raise RuntimeError("Direct3D 11の壁表示はWindows用です")
        if (len(size)!=2 or not all(type(i)==int and 16<=i<=4096 for i in size)
                or not np.isfinite(yaw) or style not in ('real','clay')):
            raise ValueError('表示寸法かカメラ・仕上げを確認してください')
        self.wall=wall
        n=self.n=wall.count
        pose=wall.poses()
        if (wall.tick or not 1<=n<=1024 or
                not np.allclose(wall.wall.a[:n,18:21],[.15,.09,.11],rtol=0,atol=1e-10)
                or not np.allclose(pose[:,3:].reshape(-1,3,3),np.eye(3))):
            raise ValueError('打撃前の標準の壁で表示を準備してください')
        self.size=tuple(size)
        r=self.renderer=Renderer()
        d=normalize({})
        r.add(floor(38,36))
        self.geometry=SceneWall(r,wall)
        part=self.geometry.part
        self.mesh,self.data=self.geometry.mesh,self.geometry.data
        v=self.corners=self.geometry.corners
        self.normals=self.geometry.normals
        a=np.deg2rad(yaw)
        distance=13 if n>512 else 10
        view=look_at([distance*np.sin(a),-distance*np.cos(a),5.2],[0,0,1.8 if n==512 else 3.15])
        self.inputs=(view,perspective(46,size[0]/size[1]),d['world']['sky'],dict(d['look'],preset=style),size)
        driver=r.d
        setup=_FrameSettings(driver)
        try:
            r.d=setup
            for _ in range(2):
                r.add(part,V=part.V,recalc_normals=False,skip_weld=True)
                r.frame(*self.inputs,ss=1,focus=[0,0,2],radius=10)
        finally:
            r.d=driver
        self.frame=setup.frame
        self.notify=notify
        self.notifications=[0,0,0]
        self.timings=np.zeros(8 if notify else 6) if profile else None
        self.stages=self.timings[:6] if profile else None
        self.native=getattr(driver,'ei_wall_draw',None) if self.frame is not None else None
        if self.native is not None:
            P,I=ct.c_void_p,ct.c_int
            self.native.argtypes=[I,I,I,P,P,P,P,I,P,I,I,P,P]
            self.native.restype=I
            self.static=(ptr(v),ptr(self.normals),ptr(self.data),self.data.itemsize,ptr(self.frame),*size)

        api='ei_wall_notify' if notify else 'ei_wall_overlap'
        self.overlap=getattr(driver,api,None) if self.native else None
        if notify and not self.overlap:raise ValueError('完了通知に対応する壁表示DLLが必要です')
        if self.overlap:
            self.overlap.argtypes=[*self.native.argtypes,_Tick]
            self.overlap.restype=I

    def draw(self,pose):
        w,h=self.size
        return self.draw_into(pose,np.empty((h,w,3),np.uint8))

    def stream(self):
        """One reusable destination. Copy the returned RGB frame before retaining it."""
        w,h=self.size
        target=np.empty((h,w,3),np.uint8)
        return lambda pose:self.draw_into(pose,target)

    def draw_into(self,pose,rgb,*,_tick=None):
        p=np.ascontiguousarray(pose,dtype=np.float64)
        if p.shape!=(self.n,12) or not np.isfinite(p).all():
            raise ValueError("不正な姿勢です")
        r=self.renderer
        w,h=self.size
        if (not isinstance(rgb,np.ndarray) or rgb.shape!=(h,w,3) or rgb.dtype!=np.uint8
                or not rgb.flags.c_contiguous or not rgb.flags.writeable):
            raise ValueError("書き込み可能な連続したRGB画像を指定してください")
        if self.native is not None:
            args=(r._sid,self.mesh,self.n,ptr(p),*self.static,ptr(rgb),
                  ptr(self.timings) if self.timings is not None else None)
            ok=self.native(*args) if _tick is None else self.overlap(*args,_tick)
            if self.notify and _tick is not None and ok:
                self.notifications[ok-1]+=1
            if not ok:
                raise RuntimeError("壁の描画に失敗しました "+r._err())
            return rgb
        self.geometry.upload(p)
        if self.frame is None:
            rgb[:]=r.frame(*self.inputs,ss=1,focus=[0,0,2],radius=10)
            return rgb
        if not r.d.hr_size(w,h,1) or not r.d.hr_render(ptr(self.frame),ptr(rgb),0):
            raise RuntimeError(r._err())
        return rgb


class WallFrames:
    """同じコマ内で転送と後半の物理を重ねる。画像は次のstepまで有効。"""
    def __init__(self,view,*,foreground=False):
        if not view.overlap:raise ValueError("専用の壁表示DLLが必要です")
        self.view=view
        w,h=view.size
        self.rgb=np.empty((h,w,3),np.uint8)
        self.foreground=foreground
        self.owner=None
        self.busy=False

    def __enter__(self):
        if self.owner is not None:raise RuntimeError("使用中の描画です")
        self.priority=frame_priority(self.foreground)
        self.priority.__enter__()
        self.owner=get_ident()
        self.tick=_Tick(self._second)
        return self

    def __exit__(self,*args):
        self.owner=self.tick=None
        self.priority.__exit__(*args)

    def _draw(self,pose,tick):
        return self.view.draw_into(pose,self.rgb,_tick=tick)

    def _second(self):
        # Pythonの例外をCの境界で失わずに呼び出し側へ返す。
        try:
            self.last=self.view.wall.step()
            return 1
        except BaseException as exc:
            self.error=exc
            return 0

    def step(self,hit=None):
        if self.owner!=get_ident() or self.busy:raise RuntimeError("描画スレッドと実行状態を確認してください")
        self.busy=True
        self.last=self.error=None
        try:
            first=self.view.wall.step(hit)
            try:
                image=self._draw(first[1],self.tick)
            finally:
                if self.error is not None:raise self.error from None
                # 発行前に描画に失敗しても、従来と同じ2刻みの境界まで進める。
                if self.last is None:self.last=self.view.wall.step()
            return first,self.last,image
        finally:
            self.last=self.error=None
            self.busy=False


class WindowClosed(Exception):
    """窓を閉じたときは次のコマの計算を始めない。"""


class WallScreen:
    """専用のDirect3D窓。表示用の経路ではRGBをCPUへ転送しない。"""
    _active=None

    def __init__(self,view,*,foreground=False,show=1,present_mode='immediate'):
        from ..window import choose,Input
        if not view.native or view.notify or not hasattr(view.renderer.d,'ei_wall_submit'):
            raise ValueError("専用の壁表示DLLと通常の写実表示が必要です")
        if show not in (0,1,2):raise ValueError("窓の表示方法を確認してください")
        self.view=view
        self.window=choose('native',view.renderer.d)
        if self.window.kind!='native':raise ValueError("壁の窓はDirect3D専用です")
        self.submit=view.renderer.d.ei_wall_submit
        self.submit.argtypes=view.native.argtypes[:-2]
        self.submit.restype=ct.c_int
        self.keys=Input()
        self.owner=None
        self.busy=False
        if present_mode not in ('immediate','vsync','adaptive'):
            raise ValueError('窓の同期方法を確認してください')
        self.present_mode=present_mode
        self.show=show
        self.foreground=foreground

    def __enter__(self):
        if WallScreen._active is not None:raise RuntimeError('壁の窓は使用中です')
        WallScreen._active=self
        self.priority=frame_priority(self.foreground)
        try:
            self.priority.__enter__()
            try:
                if not self.window.open(*self.view.size,'Halo |  Space: impact   Esc: close',self.show):
                    raise RuntimeError("壁の表示窓を作成できません")
            except BaseException:
                try:self.window.close()
                finally:self.priority.__exit__(*sys.exc_info())
                raise
        except BaseException:
            WallScreen._active=None
            raise
        self.owner=get_ident()
        self.presented=self.hits=self.synchronized=0
        return self

    def __exit__(self,*args):
        try:self.window.close()
        finally:
            self.owner=WallScreen._active=None
            self.priority.__exit__(*args)

    def step(self,hit=None,*,deadline=None):
        # 期限は呼び出し側の予定時刻から決める。処理が遅れても起点を動かさない。
        if self.present_mode=='adaptive' and (deadline is None or not np.isfinite(deadline)):
            raise ValueError('adaptive には perf_counter の秒単位で送信期限を指定してください')
        if self.owner!=get_ident() or self.busy:raise RuntimeError("描画スレッドと実行状態を確認してください")
        self.busy=True
        try:
            if not self.window.poll(self.keys) or self.keys.closed or self.keys.hit[27]:
                raise WindowClosed()
            if hit is None and self.keys.hit[32]:
                hit=dict(at=[-1.2 if self.hits%2 else 1.2,0.,-.35],radius=3.5,impulse=45.)
            v=self.view
            first=v.wall.step(hit)
            if hit is not None:self.hits+=1
            try:
                pose=first[1]
                if (pose.shape!=(v.n,12) or pose.dtype!=np.float64 or not pose.flags.c_contiguous
                        or not np.isfinite(pose).all()):
                    raise ValueError('不正な姿勢です')
                if not self.submit(v.renderer._sid,v.mesh,v.n,ptr(pose),*v.static):
                    raise RuntimeError('壁を描画できません '+v.renderer._err())
            finally:
                last=v.wall.step()
            # 期限を過ぎたときは垂直同期の待ちを追加しない。物理も描画も飛ばさない。
            sync=self.present_mode=='vsync' or (self.present_mode=='adaptive' and perf_counter()<deadline)
            ok,_=self.window.present(lambda read:None,sync)
            if not ok:raise RuntimeError('壁の画像を窓へ送れません')
            self.synchronized+=int(sync)
            self.presented+=1
            return first,last,None
        finally:self.busy=False
