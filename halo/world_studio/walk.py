"""編集した作品の人物操作。制作出力と別に、操作中だけ60fpsを目標とする。"""
from ..graphics import Display,Resolution
from dataclasses import replace
from time import perf_counter


class WalkBudget(Resolution):
    """GPUが遅い時だけ解像度を下げる。CPUの処理待ちと表示同期は区別する。"""
    def __init__(self,g):
        super().__init__(g.display)
        self.game=g
        self.normal=g.display
        self.scaled=replace(g.display,upscale="fsr1",target=60)
        self.hot=self.cool=self.pressure=0

    def update(self,ms,wall=False):
        if self.game.display not in (self.normal,self.scaled) or ms<=0:return
        # 画面同期間隔だけではGPU負荷を確定できない。
        if wall:return
        self.hot=self.hot+1 if ms>13.8 else 0
        self.cool=self.cool+1 if ms<10.5 else 0
        if self.hot>=3 or (ms>23 and self.hot>=2):
            self.percent=max(70,self.percent-10)
            self.game.display=self.scaled
            self.hot=0
        if self.cool>=45 and self.percent<100:
            self.percent+=10
            if self.percent==100:self.game.display=self.normal
            self.cool=0

    def record(self,elapsed):
        if elapsed>.014:self.pressure=20
        elif self.pressure:self.pressure-=1


def settings(size=(1280,720)):
    # 二重解像度を操作中だけ解除。影、接地、揺れの計算は残す。
    # 距離制限を指定すると樹木・岩が1個ずつの描画に分かれる。通常の一括描画を保つ。
    return Display(size=size,quality="custom",ss=1,upscale="native",scale=100,target=0,
                   vsync=False,limit=60)


def interact(g):
    """手の届く扉を一枚だけ切り替える。カメラの遮蔽も再登録する。"""
    for room in getattr(g.st.world,"interiors",()):
        others=[q.pos for q in getattr(g,"guests",()) if abs(q.z-room.floor)<1.5]
        part=room.toggle(g.pos,others=others)
        if part is not None:
            g.st.R.add(part,V=part.V)
            g._build_cam_tree()
            return True
    return False


def connect(g):
    # player.opened はゲーム用ウィンドウを作った直後に一度だけ呼ばれる。
    from .party import Companion,attach,FACES,bind
    rows=getattr(g.st.world,"party",())
    g.guests=[Companion(g,row) for row in rows]
    g.guest_index=0
    from .native import batch,accelerate
    bind(g,g.guests)
    batch(g)
    if rows:attach(g,g.guests)
    budget=WalkBudget(g)
    g.resolution=budget
    draw=g.draw
    def timed_draw(*args,**kw):
        image=draw(*args,**kw)
        if hasattr(g,"_studio_start"):
            budget.record(perf_counter()-g._studio_start)
        return image
    g.draw=timed_draw
    restart=g.restart
    def reset(spawn=None):
        for room in getattr(g.st.world,"interiors",()):
            room.level,room.on=0,None
        g._floor_key=None
        result=restart(spawn)
        g.guests[:]=[Companion(g,row,old) for row,old in zip(rows,g.guests)]
        for p in g.guests:accelerate(p.clips)
        return result
    g.restart=reset
    step=g.step
    def tick(keys,dt):
        g._studio_start=perf_counter()
        if keys.hit[ord("O")]:
            interact(g)
        ok=step(keys,dt)
        if ok and g.guests:
            if keys.hit[ord("N")]:g.guest_index=(g.guest_index+1)%len(g.guests)
            p=g.guests[g.guest_index]
            if keys.hit[ord("G")]:p.face=FACES[(FACES.index(p.face)+1)%len(FACES)]
            direction="".join(c for c,k in zip("WASD","IJKL") if keys.down[ord(k)])
            for other in g.guests:
                other.step(g,direction if other is p else "",min(.05,dt),thin=budget.pressure>0)
        return ok
    g.step=tick


def start(ed):
    from .. import play
    if ed.dirty:
        raise ValueError("歩行テストの前に保存してください")
    if not ed.raw.get("character") or not ed.raw.get("game"):
        raise ValueError("人物操作付きで作成した作品を開いてください")
    cfg = settings()
    return play.run(ed.folder,display=cfg,stats=True,
                    player=dict(title="World Studio    WASD 移動   O 扉   IJKL 同行者   N 切替   G 表情",opened=connect))
