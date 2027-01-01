"""ゲームの明示的な採用範囲だけを初期化。描画される主役の局所変形に限定。"""
from contextlib import ExitStack
from time import perf_counter
import sys
import numpy as np

from .elastic import transition
from .live import Cast, Contacts, Link, Surface, center
from .settings import MAX_WEAR, approved, worn


class Sway:
    """移動速度の差をばねへ伝える。ノイズの多い加速度の二階差分は保存しない。"""
    def __init__(self,part,stage,gain):
        self.part = part
        self.gain = gain*.40
        self.omega = 2*np.pi*dict(chest=4.6,seat=4.5,thigh=5,skin=8,upper_arm=6)[part.area]
        self.limit = .006
        r = part.rest
        extent = np.maximum(np.ptp(r,axis=0)*.6,.01)
        self.weight = np.maximum(0,1-np.sum(((r-r.mean(0))/extent)**2,axis=1))**2
        self.start = None
        self.scale = stage.scale
        self.layers = [(part,self.weight)]

    def follow(self,cloth):
        # 静止姿勢の肌の最近三角形から動きの重みを転写する。実行中の最近面探索は不要。
        from .contact import bind
        p = self.part
        ids,_,_,influence = bind(p.rest,p.faces,cloth.rest,self.weight,.045)
        if not len(ids):
            raise ValueError("肌と衣装の揺れの対応がありません "+cloth.part)
        weight = np.zeros(len(cloth.ids))
        weight[ids] = influence
        self.layers.append((cloth,weight))


    def step(self,M,dt):
        p = self.part
        mat = M[p.anchor[0]]
        origin = center(M,p)
        if self.start is None or dt>.1 or np.linalg.norm(origin-self.start)>.25:
            self.start = origin
            self.speed = None
            self.x = self.mid_x = np.zeros(3)
            self.mid_v = np.zeros(3)
            self.first = True
            return
        speed = (origin-self.start)/dt
        self.start = origin
        if self.speed is None:
            # 読込直後は移動中か静止中か不明。最初の2姿勢で速度だけを決める。
            self.speed,self.previous_dt = speed,dt
            return
        # 区間平均速度は区間の中央時刻で比較する。不等間隔でも等加速度を再現。
        span = (self.previous_dt+dt)*.5
        force = (self.speed-speed)*(self.gain/span)
        if self.first:
            span += .5*self.previous_dt
            self.first = False
        self.speed,self.previous_dt = speed,dt
        a,b,c,d,e,f = transition(self.omega,.65,round(span,10))
        x,v = self.mid_x,self.mid_v
        self.mid_x = a*x+b*v+c*force
        self.mid_v = d*x+e*v+f*force
        # 残り半区間だけ表示時刻まで予測し、次回は確定した中央時刻から再開。
        a,b,c,_,_,_ = transition(self.omega,.65,round(.5*dt,10))
        self.x = a*self.mid_x+b*self.mid_v+c*force
        size = np.linalg.norm(self.x)
        if size>self.limit:
            self.x *= self.limit/size
            self.mid_x = self.x.copy()
            self.mid_v.fill(0.)
        if size<1e-6:
            return
        local = self.x@mat[:,:3]/self.scale**2
        for p,weight in self.layers:
            # 衣服も含め、押されている面の3点は慣性で指へ押し戻さない。
            if p.active:
                move = weight*np.clip(1-p.strength/.002,0.,1.)
                move[p.held] = 0.
                p.vectors += move[:,None]*local
                np.maximum(p.strength,move*min(size,self.limit),out=p.strength)
            else:
                np.multiply(weight[:,None],local,out=p.vectors)
                np.multiply(weight,min(size,self.limit),out=p.strength)
            p.active = True


class Motion(Contacts):
    """明示した人物だけに接触と慣性を適用。場面中は同じばねと衣装の対応を使う。"""
    def __init__(self,cast,links,**options):
        super().__init__(cast,links,**options)
        self.springs = []
        self.shared = set()
        self.samples = self.touched = 0
        self._contact = {}
        self._last = None

    def add_sway(self,name,area,gain=1.,garments=()):
        from .settings import SWAY, number
        if (name not in self.cast.stages or area not in SWAY or self.busy or self.samples
                or not isinstance(garments,(list,tuple)) or len(garments)>MAX_WEAR):
            raise ValueError("人物・揺れの部位・衣装を登録前に確認してください")
        number(gain,.1,2.)
        if any(s.part is self.surfaces.get((name,area,"L")) for s in self.springs):
            raise ValueError("揺れの重複")
        new,shared,springs = {},set(),[]
        def part(key,garment=""):
            if key in self.surfaces:
                shared.add(self.surfaces[key])
                return self.surfaces[key]
            new[key] = Surface(self.cast,name,area,key[2],garment,contact=False)
            return new[key]
        for side in "LR":
            key = name,area,side
            spring = Sway(part(key),self.cast.stages[name],gain)
            for pattern in garments:
                garment = pattern.replace("{side}",side)
                layer = key+(garment,)
                if (garment not in self.cast.parts[name] or garment==spring.part.part
                        or layer in new or self.surfaces.get(layer) in shared):
                    raise ValueError("揺れに追従する衣装を確認してください "+garment)
                spring.follow(part(layer,garment))
            springs.append(spring)
        self.springs.extend(springs)
        self.shared.update(shared)
        self.surfaces.update(new)

    def reset(self):
        super().reset()
        for spring in self.springs:
            spring.start = None
        self._contact.clear()
        self._last = None

    def step(self,M,dt):
        if dt<=0:
            return []
        # 慣性を接触の緩和状態に混ぜると、押していない時間にも変位が蓄積する。
        for p,(v,s,active) in self._contact.items():
            p.vectors,p.strength,p.active = v,s,active
        for spring in self.springs:
            for p,_ in spring.layers:
                if p not in self.shared:
                    # 慣性専用面の位置と強さは毎回全点上書き。休止時は古い値を消す。
                    p.active = False
        hits = super().step(M,dt)
        self._contact.clear()
        for spring in self.springs:
            for p,_ in spring.layers:
                if p in self.shared:
                    self._contact[p] = (p.vectors.copy(),p.strength.copy(),p.active)
            spring.step(M,dt)
            for p,_ in spring.layers:
                if not p.active and p not in self.shared:
                    p.strength.fill(0.)
                    p.vectors.fill(0.)
        self.samples += 1
        self.touched += bool(hits)
        return hits


WARM = 30        # 読み込み直後は配列と描画側の準備で遅い。この回数までは数えない
PAUSE = 120      # 遅くて休むコマ数。続けて遅いときは倍に延ばす
LONGEST = 1920


class Runtime(Motion):
    rest = good = warm = 0
    pause = PAUSE
    def __init__(self,stage,profile,gate):
        cast = Cast(stage,"player")
        routes = []
        self.budget = gate["budget_ms"]
        self.slow = 0
        self.warm = WARM
        self.stopped = None
        for feature in gate["allow"]:
            kind,area = feature.split(".")
            if kind!="touch":
                continue
            layer = profile["layers"].get(area,"")
            for side in "LR":
                for hand in "LR":
                    if area=="upper_arm" and hand==side:
                        continue
                    routes.append(Link("player",hand,"player",area,side,layer.replace("{side}",side)))
        super().__init__(cast,routes,max_mm=profile["depth_mm"],release_ms=profile["release_ms"])
        for feature in gate["allow"]:
            kind,area = feature.split(".")
            if kind=="sway":
                follow = "follow."+area in gate["allow"]
                clothes = worn(profile["layers"][area]) if follow else []
                self.add_sway("player",area,profile["inertia"],clothes)
        self.allow = tuple(gate["allow"])
        self._pending = {}

    def flush(self):
        for part,row in self._pending.values():
            self._upload(part,row)
        self._pending.clear()

    def reset(self):
        self.flush()
        super().reset()

    def suspend(self):
        """遠景と負荷休止中は、最後の変形を一度だけ元に戻す。"""
        if self._last is not None or self._pending:
            self.reset()

    def account(self,elapsed):
        """3回続けて上限を超えたら休み、しばらくして試し直す。一時の混雑で、場面の終わりまで切れたままにしない。"""
        if self.warm:
            self.warm -= 1
            return
        late = elapsed>self.budget
        self.slow = self.slow+1 if late else 0
        self.good = 0 if late else self.good+1
        if self.good>=PAUSE*5:
            self.pause = PAUSE
        if self.slow>=3:
            self.stopped = "接触・揺れの時間が3回連続で予算を超過"
            self.rest,self.slow,self.good = self.pause,0,0
            self.pause = min(self.pause*2,LONGEST)
            self.reset()
            print(f"{self.stopped}。{self.rest}コマ休んで試し直します",file=sys.stderr)

    def render(self,game,ordinary,read):
        if self.rest:
            self.rest -= 1
            if not self.rest:
                self.stopped = None
        if self.stopped or getattr(game,"network",None) is not None:
            self.flush()
            return ordinary(read=read)
        now = game.time
        if self._last is not None and now<self._last:
            self.reset()
        dt = game._last_dt if self._last is None else now-self._last
        self._last = now
        with ExitStack() as stack:
            def deform(matrices):
                start = perf_counter()
                try:
                    self.step(self.cast.pose(matrices,{}),dt)
                    stack.enter_context(self.applied())
                except (np.linalg.LinAlgError,FloatingPointError,ValueError) as exc:
                    self.stopped = str(exc)
                    self.reset()
                    print("人物物理を停止しました",exc,file=sys.stderr)
                self.last_ms = (perf_counter()-start)*1000
            try:
                frame = ordinary(read=read,deform=deform)
            except BaseException:
                stack.close()
                self.flush()
                raise
            start = perf_counter()
        self.last_ms += (perf_counter()-start)*1000
        self.account(self.last_ms)
        return frame


def prepare(folder,raw,stage):
    config = approved(folder,raw["character"],raw)
    if config is None:
        return None
    return Runtime(stage,*config)
