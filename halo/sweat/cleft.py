# Copyright (c) 2027 Lida
"""肌の対向面が閉じると保水し、開くと同じ部位の膜・滴に戻す。"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Settings:
    press: float = 0.
    release: float = -1.
    shadow: float = .8
    water: float = 0.

    def __post_init__(self):
        for name,lo,hi in (("press",0,1),("release",-1,3600),("shadow",0,1),("water",0,50)):
            x = getattr(self,name)
            if type(x) not in (int,float) or not lo<=x<=hi: raise ValueError(f"chest_{name} は {lo}〜{hi}")
        if -1<self.release<0: raise ValueError("解放秒は0以上、保持は -1")
        if self.water and not self.press: raise ValueError("接触部への給水には正の寄せ量が必要です")


def arguments(parser):
    for key,help_text in [("press","左右から寄せる強さ 0〜1"),("release","押す力を抜く秒数（-1は保持）"),
                          ("shadow","胸部の近接陰影 0〜1"),("water","初回の接触に加える試験水 μL")]:
        parser.add_argument("--chest-"+key,type=float,help=help_text)


def settings(p,args,config):
    raw = config.pop("chest",{})
    if not isinstance(raw,dict): p.error("chest は設定オブジェクトです")
    for key in Settings.__annotations__:
        value = getattr(args,"chest_"+key)
        if value is not None: raw[key] = value
    try: opt = Settings(**raw)
    except (ValueError,TypeError) as e: p.error(str(e))
    if opt.press:
        if not args.project or args.swatch: p.error("胸の接触には人物の作品を指定してください")
        if args.wetting=="legacy": args.wetting = "live"
    return opt


def deposit(d,face,kg):
    """出せる枠がないときも同じ面の水膜として返す。"""
    if kg<=0.: return
    f = d.film
    ok = (d.region==f.regions[face])&(d.mass==0)&(d.free<=0)&(d.cool<=0)
    if d.tears: ok[d.tears.ids] = False
    if d.pendant:
        ok[d.pendant.j] = False
        if hasattr(d.pendant,"sat"): ok[d.pendant.sat] = False
    slots = np.flatnonzero(ok)
    if len(slots) and kg>1.e-8:
        j = slots[0]
        d.clear_interface([j])
        d.face[j],d.weights[j] = face,1/3
        d.mass[j] = min(.88*kg,16.e-6)
        kg -= d.mass[j]
    f.kg[face] += kg


class Bridge:
    def __init__(self,opt):
        self.opt = opt
        self.input = self.caught = self.released = 0.
        self.face = None
        self.closed = False

    def step(self,d,patch,dt):
        film = d.film
        hit = patch.valid_rows & (patch.gap<=.00045)
        self.closed = bool(hit.any())
        if self.closed:
            # 断面を通る近傍の面だけから回収。広がりは閉じた高さの範囲に限る。
            x = patch.local[patch.tri].mean(1)
            z = np.linspace(-.001,.040,len(hit))*patch.scale
            strip = np.any(abs(x[:,2,None]-z[hit])<.0035*patch.scale,axis=1)
            near = patch.faces[strip&(abs(x[:,1])<.0018*patch.scale)]
            if not len(near): return
            # 閉じた帯の中心。開き際の最後の1列へ貯留分を飛ばさない。
            if not film.held:
                rows = np.flatnonzero(hit)
                self.face = film.held_face = int(patch.bottom[rows[len(rows)//2]])
            if not self.input and self.opt.water:
                self.input = self.opt.water*1.e-6
                film.kg[self.face] += self.input
                film.incoming += self.input
            near = np.union1d(near,[self.face])
            if film.hidden_faces is not None: near = near[~film.hidden_faces[near]]
            # 小さくなった保持域から溢れる分は、下端から膜へ逃がす。
            cap = min(24.,2.+2.*hit.sum())*1.e-6
            if film.held>cap:
                excess = (film.held-cap)*(-np.expm1(-24.*dt))
                film.held -= excess
                self.released += excess
                film.kg[patch.bottom[np.flatnonzero(hit)[0]]] += excess
            take = min(max(0.,cap-film.held),film.kg[near].sum())
            if take:
                film.kg[near] *= max(0.,1.-take/film.kg[near].sum())
                film.held += take
                self.caught += take
            active = np.isin(d.face,near)&(d.free<=0)&(d.mass>0)
            if d.tears: active[d.tears.ids] = False
            if d.pendant:
                active[d.pendant.j] = False
                if hasattr(d.pendant,"sat"): active[d.pendant.sat] = False
            for j in np.flatnonzero(active):
                k = min(d.mass[j],max(0.,cap-film.held))
                film.held += k
                self.caught += k
                # 入り切らない滴は表面に戻す。薄い間に球のままで残さない。
                film.kg[d.face[j]] += d.mass[j]-k
                d.mass[j] = 0.
                d.clear_interface([j])
                d.face[j],d.weights[j] = d.original[j],d.home[j]
        if not film.held: return
        # 接触解除後も短い液橋は残り得る。保持量に相当する球の直径で切る演出近似。
        limit = max(.0008,2*np.cbrt(.75*film.held/(np.pi*997.)))
        if not self.closed and patch.gap.min()>=limit:
            mass = film.held
            film.held = 0.
            self.released += mass
            deposit(d,self.face,mass)

    def report(self,d,p):
        return dict(chest_press=p.level,chest_gap_mm=p.gap.min()*1000 if p.valid_rows.any() else -1.,
                    chest_rows=int(p.valid_rows.sum()),chest_closed=int(self.closed),
                    chest_constraint_mm=1000*p.reaction,chest_shadow=p.dark,
                    chest_input_mg=self.input*1e6,chest_held_mg=d.film.held*1e6,
                    chest_caught_mg=self.caught*1e6,chest_released_mg=self.released*1e6)
