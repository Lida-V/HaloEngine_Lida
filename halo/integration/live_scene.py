"""EI16 Windows用の壁と人物の統合。入力前の表示では物理を進めない。"""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor,wait
from time import perf_counter
import sys
import numpy as np
from ..vfx.light import Layers
from ..core.geom import dll
from ..core.render import Renderer,look_at,perspective
from ..spec import normalize
from ..vfx.setting import floor
from ..window import choose
from .wall_view import SceneWall

@contextmanager
def opening(wall,spec,size,show,*,capture=False):
    """同じ壁の初期状態を先に提示し、人物の準備後に同じ窓で切り替える。"""
    if sys.platform!='win32' or wall.tick:
        raise ValueError('Windowsの初期状態の壁を指定してください')
    d=dll(game=True)
    d.hr_backend(0)
    r=Renderer()
    window=choose('native',d)
    if not window.open(*size,'Halo | EI16   Loading',show):
        raise RuntimeError('EI16の窓を開けません')
    try:
        r.add(floor(38,36))
        SceneWall(r,wall)
        setup=normalize(spec)
        view=look_at([0.,-13.,3.9],[0,0,3.2])
        proj=perspective(38,size[0]/size[1])
        image=r.frame(view,proj,setup['world']['sky'],setup['look'],size,
                      ss=1,focus=[0,0,2],radius=10,read=capture)
        ok,_=window.present(lambda read:None,False)
        if not ok:raise RuntimeError('壁の初期表示に失敗しました')
        yield window,image
    finally:
        window.close()


def load_scene(window,create):
    """窓を作ったスレッドで応答を続ける。読込中は描画をワーカーだけに任せる。"""
    from ..window import Input
    keys=Input()
    cancelled=False
    with ThreadPoolExecutor(max_workers=1) as pool:
        job=pool.submit(create)
        while not wait([job],timeout=1/60).done:
            if not cancelled:
                cancelled=not window.poll(keys) or keys.closed or keys.hit[27]
        game=job.result()
    if cancelled:
        if game.bank:game.bank.close()
        raise InterruptedError('読込中に窓を閉じました')
    return game


def enable_skirt(game,*,bend=None):
    """接触設定で登録した裾の列を動かす。既に動いている鎖に重ねない。"""
    from ..move.contact import bindings
    from ..move.sway import Live
    if game.hang is not None or game.time!=0 or not game.ipc_guard:
        raise ValueError('IPCを有効にした初期状態の人物が必要です')
    base=game.st.base
    chains=[q for q in bindings(base)[0] if q['kind']=='skirt']
    if not chains or not game.ipc_guard.fabric:
        raise ValueError('裾の骨と布の層を登録してください')
    if bend is not None:
        if not 0<bend<=70:raise ValueError("裾の角度は0度超70度以下で指定してください")
        chains=[dict(q,feel={**q.get('feel',{}),'bend':bend}) for q in chains]
    game.hang=Live(game.st.rig,chains,game.st.scale,base,physics=game._physics)
    return len(chains)


def show_idle(game,window):
    """操作・衣装・音声の時刻を変えずに人物を含む静止姿勢を描く。"""
    if game.time or hasattr(game,'D'):
        raise ValueError('操作を始める前に初期表示を呼んでください')
    before=perf_counter()
    D,P=game.clips.at('idle',0.)
    game.D,game.P=D[:,None],P[:,None]
    try:
        game.draw(read=False)
        drawn=perf_counter()
        ok,_=window.present(lambda read:None,False)
        returned=perf_counter()
        if not ok:raise RuntimeError('初期姿勢を表示できません')
    finally:
        for name in ('cam_eye','cam_right','D','P'):
            if hasattr(game,name):delattr(game,name)
        game._cam_dist=None
        game.st.R.reset_history()
        # 初期画面の映り込みに入力前の壁を残さない。
        game.st.R._cube=None
    return dict(draw_ms=(drawn-before)*1000,present_ms=(returned-drawn)*1000)


def prepare_inputs(game):
    """準備時に固定の補正形と既定の金属の共鳴を用意する。時刻・種・打撃の入力は不要。"""
    if game.time:raise ValueError("操作を始める前に準備してください")
    from ..move import live_pose
    # 足裏補正が初回だけ読み込む骨の補助処理を、待機姿勢の写しで準備。
    D,P=game.clips.at('idle',0.)
    D=D.copy()
    live_pose._helpers(game.st.rig,D)
    game.clips.place(D,P.copy())
    r=game.st.R
    count=0
    for part in game.st.base.parts.values():
        if part.name not in r.mesh or not part.keys:continue
        keys=[k for k in part.keys if k.startswith('Pose.IPC.')]
        if keys:
            r._shape(part).register(keys)
            count+=len(keys)
    if game.audio:
        synth=game.audio.synth
        if 'metal' in synth.cfg['materials']:
            synth.ring(synth.cfg['materials']['metal'],.2,synth.device)
    return count


def settle(window,monitor,attempts=6):
    """静止した初期画面で送信列を立ち上げる。物理・入力・音響は進めない。"""
    from ..window import Input
    from time import sleep
    keys=Input()
    before=perf_counter()
    sent=[]
    for _ in range(attempts):
        if not window.poll(keys) or keys.closed or keys.hit[27]:raise InterruptedError
        ok,_=window.present(lambda read:None,True)
        if not ok:raise RuntimeError('初期画面の送信に失敗')
        sent.append(monitor.poll(post=True))
        sleep(.003)
        monitor.poll()
    return dict(seconds=perf_counter()-before,sent=len(sent),
                observed=sum(i in monitor.shown for i in sent),no_stat=monitor.disjoint,
                minimized=window.minimized(),focused=bool(keys.focused))


class Repeat:
    """EI16の固定設計・等速60Hz専用。局所形状を再利用し、配置と光の位置を毎回更新。"""
    def __init__(self,clip):
        self.sample=clip.sample
        self.frames={}
        self.bytes=self.used=0
        self.max_bytes=24*1024*1024
        if clip.cached:clip.sample=self.lookup

    def lookup(self,t,at,scale,gain=None):
        # This fixture uses constant playback, immutable designs, a 60 Hz clock and decimal offsets.
        # Keep the initial evaluation time; reject custom light dictionaries.
        if gain is not None or not np.isscalar(scale):return self.sample(t,at,scale,gain)
        # Do not alias opposite sides of a start/end or frame boundary.
        phase=round(t,9)
        key=phase,int(t>phase)-int(t<phase),scale
        if key not in self.frames:
            group=self.sample(t,np.zeros(3),scale,gain)
            size=sum(p.nbytes+d.nbytes for p,d in group)+len(group.lamps)*160
            if self.bytes+size<=self.max_bytes and len(self.frames)<600:
                self.frames[key]=group
                self.bytes+=size
        else:
            group=self.frames[key]
            self.used+=1
        # Only params[0,:3] is world-space. Recompute each current placement before light.limit().
        offset=np.asarray(at,dtype=np.float32).astype(float)
        result=Layers()
        for params,data in group:
            q=params.copy()
            q[0,:3]=offset
            result.append((q,data))
        result.lamps=[(*(offset+lamp[:3]),*lamp[3:]) for lamp in group.lamps]
        return result
