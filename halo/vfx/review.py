# Copyright (c) 2026 Lida
"""VX29 効果の検査。よくある不具合を、層の名前・時刻・理由・直し方つきで返す。

  check(設計) → dict(issues=[…], ok=…)      repair(設計) → (直した設計, 直した内容, 残り)
直し方が値で書ける物は fix に [層, 項目, 値] で入る（層が None なら作品全体の項目）。見た目の好みは判定しない。"""
from copy import deepcopy
import json
import math
import numpy as np
from . import recipes, stack, validate
from .catalog import lock_particles
from .sim import Simulation

SIZE = (208, 176)
WHITE = .4
EDGE = 16                                               # 枠の画素の明るさの差（255段階）。これより濃いと切れ目が見える
KINDS = {"edge": "枠で切れる", "left": "最後に残る", "white": "白く飛ぶ", "thin": "横から線に見える", "block": "塊のまま動く", "day": "明るい背景で薄い",
         "unseen": "見えない", "buried": "ほかに埋もれる", "pop": "急に消える"}
MUST = {"edge", "left"}                                     # 残すと必ず困る物。ほかは注意


def _solo(d, name):
    return {k: v for k, v in d.items() if k != "parts"} | dict(layers=[q if q["name"] == name else q | dict(muted=True) for q in d["layers"]])


def _rest(d, name):
    return {k: v for k, v in d.items() if k != "parts"} | dict(layers=[q | dict(muted=True) if q["name"] == name else q for q in d["layers"]])


POLISH = dict(beat="山場がない", hue="1色だけ", even="大きさがそろいすぎ", bare="要素が少ない", after="余韻がない")


def polish(d):
    """見栄えの弱さ。不具合ではないので合否には入れず、何を足すと良くなるかを返す"""
    from .scene import Clip
    import cv2
    d = {k: v for k, v in validate(d).items() if k != "parts"}
    room, clip, n = Room(d), Clip(d), 28
    T = d["frames"]/d["fps"]
    times = [(i+.5)/n*T for i in range(n)]
    empty, out = room(None, 0), []
    shots = [room(clip, t) for t in times]
    power = np.array([np.abs(a-empty).max(-1).mean() for a in shots])
    def say(kind, text, how):
        out.append(dict(kind=kind, title=POLISH[kind], text=text, how=how))
    k = int(power.argmax())
    live = power[power > power.max()*.03]
    rise = np.diff(np.r_[0, power]).max()/max(power.max(), 1e-6)
    if rise < .22 and len(live) > 6:
        say("beat", f"いちばん急に強くなる所でも、1コマ区間で最大の {rise:.0%} しか変わりません", "主役の出だしに、短い閃光・針の光・衝撃の輪を同じ時刻で重ねる（仕上げを付けると入る）")
    far = []                                             # 見せ場の前後で、いちばん色が分かれているコマ
    for a in (shots[i] for i in range(n) if power[i] > power.max()*.3):
        hsv = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(float)
        lit = (np.abs(a-empty).max(-1) > 40) & (hsv[..., 1] > 70)
        if lit.sum() > 60:
            h, w = hsv[..., 0][lit]*np.pi/90, hsv[..., 1][lit]
            mean = np.arctan2((np.sin(h)*w).sum(), (np.cos(h)*w).sum())
            far.append(float(w[np.abs(np.angle(np.exp(1j*(h-mean)))) > np.radians(28)].sum()/w.sum()))
    if far and max(far) < .015:
        say("hue", f"見せ場の色が、ほぼ1つの色みだけです（違う色みは {max(far):.1%}）", "差し色を1つ決めて、当たりの針や帯の一部に使う（差し色=紫 など）")
    shown = [q for q in d["layers"] if _shown(q) and q["type"] != "body"]
    if not shown:
        return out
    size = [q["width"]*(max(v for _, v in stack.get(q, "material.size")) if isinstance(stack.get(q, "material.size"), list) else 1) if q["type"] == "particles" else q.get("radius", 1)+q.get("width", 0) if q["type"] in ("arc", "shell") else q.get("width", .1)*2 for q in shown if q["type"] != "gas"]
    if len(size) > 1 and max(size)/max(min(size), 1e-6) < 6:
        say("even", f"いちばん大きい物と小さい物の差が {max(size)/min(size):.1f} 倍しかありません", "大きな形・中くらいの物・細かい粒の3段にする")
    if len(shown) < 8 and not any(q["type"] == "gas" for q in shown):
        say("bare", f"層が {len(shown)} つで、主役だけが見えています", "予兆・当たり・余韻・空気を足す。ひな形なら 仕上げ=標準")
    tail = power[k+1:]
    if len(tail) < 3 or (tail > power.max()*.04).sum() < 3:
        say("after", "見せ場のすぐ後に、何も残らず終わります", "破片・漂う粒・床の跡を、主役より0.5秒ほど長く残す")
    return out


def _shown(q):
    return q.get("enabled", True) and not q.get("muted") and (q.get("opacity", 1) > 0 or "opacity" in q.get("curves", {}))


_born = {}


def _children(d):
    """子の粒の層が出ている時間。生まれる時刻は親が決めるので、最後まで解いて測る"""
    key = json.dumps(d["layers"], sort_keys=True, ensure_ascii=False)
    if key not in _born:
        s = Simulation(d).seek(d["frames"]/d["fps"])
        _born.clear()
        _born[key] = {}
        for i, c in s.clouds.items():
            ok = c.birth < 2**39
            _born[key][d["layers"][i]["name"]] = (float(c.birth[ok].min()/120), float((c.birth+c.lifetime)[ok].max()/120)) if ok.any() else None
    return _born[key]


def _span(q, d):
    if any(x["layer"] == q["name"] for p in d["layers"] for x in p.get("children", [])):
        got = _children(d).get(q["name"])
        if got:
            return got
    a = q.get("start", 0)
    return a, a+q.get("life", 1)+(q.get("emit", 0) if q["type"] == "particles" else 0)


def _clock(d, t):
    """効果の中の時刻 → 再生の時刻"""
    if "clock" not in d:
        return t
    x, y = zip(*d["clock"])
    return float(np.interp(t, y, x))


def _strong(a, share=1000):
    """小さくて強い光も拾うため、いちばん変わった画素の側で測る"""
    x = a.max(-1).ravel()
    k = max(1, len(x)//share)
    return float(np.partition(x, -k)[-k:].mean())/255


def _border(a):
    return max(a[0].max(), a[-1].max(), a[:, 0].max(), a[:, -1].max())


def _scaled(q, path, k):
    v = stack.get(q, path)
    if isinstance(v, list):
        return [[t, round(x*k, 4)] for t, x in v]
    return round((1. if v is None else v)*k, 4)


class Room:
    """同じ効果を、暗い部屋の正面・横と、昼の明るさの部屋で描く"""
    def __init__(s, d):
        from .parts import View
        from ..core.render import orbit
        s.d = d
        wide = d | dict(height=d["height"]*1.08)
        s.dark, s.day = View(wide, "#161a24", "#161a24", "#161a24"), View(wide, "#dfe5ec", "#dfe5ec", "#dfe5ec")
        s.front = s.dark.V
        s.side = orbit(d["target"], d["yaw"]+90, d["pitch"], wide["height"]/(2*math.tan(math.radians(18))))[1]
        s.empty = {}

    def __call__(s, clip, t, day=False, side=False, size=None):
        v = s.day if day else s.dark
        v.V = s.side if side else s.front
        parts = clip.sample(t, np.zeros(3), 1., sky=v.sky) if clip else []
        return v.R.frame(v.V, v.P(size or SIZE), v.sky, v.look, size or SIZE, ss=1, time=t, vfx=parts).astype(float)

    def square(s, clip, t, height=None):
        """透過シートと同じ正方形・平行投影で、背景との差を1枚に"""
        from ..core.render import orbit, ortho
        h = height or s.d["height"]
        c = [*s.d["target"][:2], s.d["target"][2]*(1+(h/s.d["height"]-1)*.6)] if s.d["target"][2] > 0 else s.d["target"]
        V, P = orbit(c, s.d["yaw"], s.d["pitch"], 60)[1], ortho(h, 1.)
        def shot(parts):
            return s.dark.R.frame(V, P, s.dark.sky, s.dark.look | dict(bloom=0), (128, 128), ss=1, time=t, vfx=parts).astype(float)
        if "square" not in s.empty:
            s.empty["square"] = shot([])
        return np.abs(shot(clip.sample(t, np.zeros(3), 1.))-s.empty["square"]).max(-1)

    def white(s, clip, t):
        """光っている所のうち、真っ白な割合。まわりのにじみは面積に数えない → (割合, 真っ白な所)"""
        def shot(parts):
            return s.dark.R.frame(s.front, s.dark.P(SIZE), s.dark.sky, s.dark.look | dict(bloom=0), SIZE, ss=1, time=t, vfx=parts).astype(float)
        if "plain" not in s.empty:
            s.empty["plain"] = shot([])
        a = shot(clip.sample(t, np.zeros(3), 1.))
        lit = np.abs(a-s.empty["plain"]).max(-1) > 24
        mask = (a.min(-1) > 246) & lit
        return (mask.sum()/lit.sum() if lit.mean() > .015 else 0.), mask

    def diff(s, clip, t, day=False, side=False):
        key = (day, side)
        if key not in s.empty:
            s.empty[key] = s(None, 0, day, side)
        return np.abs(s(clip, t, day, side)-s.empty[key])

    def close(s, clip, t):
        """見えにくい層の念押し。墨のように暗い物は明るい部屋で、広い絵の小さな粒は2倍の大きさで見る → 濃さの差"""
        big, out = (2*SIZE[0], 2*SIZE[1]), []
        for day in (False, True):
            if (key := ("close", day)) not in s.empty:
                s.empty[key] = s(None, 0, day, size=big)
            out.append(_strong(np.abs(s(clip, t, day, size=big)-s.empty[key]), 4000))     # 画素の数は、ふつうの大きさのときと同じ
        return max(out)


def spinning(d, name, t, step=.08):
    """粒の動きのうち、1つの塊の移動と回転で説明できる割合、回転が占める割合、塊の平均の速度"""
    from .sim import Simulation
    i = [q["name"] for q in d["layers"]].index(name)
    s = Simulation(d).seek(t)
    c = s.clouds[i]
    p, live = c.p.copy(), (s.tick >= c.birth) & (s.tick < c.birth+c.lifetime)
    s.seek(t+step)
    ok = live & (s.tick < c.birth+c.lifetime)
    if ok.sum() < 8:
        return 0., 0., np.zeros(3)
    V, P = (c.p[ok]-p[ok])/step, p[ok]
    x, A = P-P.mean(0), np.zeros((3*len(P), 6))
    for k in range(3):
        A[k::3, k] = 1
        A[:, 3+k] = np.cross(np.eye(3)[k], x).ravel()
    w = np.linalg.lstsq(A, V.ravel(), rcond=None)[0]
    power = max((V**2).sum(), 1e-9)
    return 1-((V.ravel()-A@w)**2).sum()/power, (np.cross(w[3:], x)**2).sum()/power, V.mean(0)


def check(d, pictures=False, advice=False):
    from .scene import Clip
    d = {k: v for k, v in lock_particles(validate(d))[0].items() if k != "parts"}
    seconds, rows, shots = d["frames"]/d["fps"], [], {}
    def say(kind, layer, at, text, how, *fix):
        rows.append(dict(kind=kind, title=KINDS[kind], must=kind in MUST, layer=layer, at=round(float(at), 3), text=text, how=how, fix=[list(f) for f in fix]))
    shown = [q for q in d["layers"] if _shown(q) and q["type"] != "body"]      # 体の効果は、人物のいる絵（--look --on）で見る

    # ---- 透過シートの枠と、最後の消え残り
    room, full = Room(d), Clip(d)
    times = np.arange(d["frames"])/d["fps"]              # 1コマだけ切れることもあるので、全部のコマで見る
    bad = [t for t in times if _border(room.square(full, t)) > EDGE]
    if bad:
        h = d["height"]
        for _ in range(16):                              # 切れなくなる広さを、実際に描いて探す
            h *= 1.12
            if all(_border(room.square(full, t, h)) <= EDGE for t in bad):
                break
        h = math.ceil(h*20)/20
        say("edge", None, bad[0], f"{len(times)} 枚中 {len(bad)} 枚で、絵がシートの枠にかかって切れます", f"写す高さを {d['height']} → {h} m に広げる", (None, "height", h))
    if room.square(full, (d["frames"]-1)/d["fps"]).max() > 22:
        late = [q for q in shown if _span(q, d)[1] > seconds-1e-6]
        who = max(late, key=lambda q: _span(q, d)[1])["name"] if late else None
        say("left", who, seconds, "最後のコマに絵が残り、終わりで急に消えます", "最後の層が消えるまで全体の長さを延ばす", (None, "frames", None))

    peak, flat, solid = {}, [], []
    for q in shown:
        name, clip = q["name"], Clip(_solo(d, q["name"]))
        a, b = _span(q, d)
        T = [_clock(d, a+(b-a)*u) for u in (.05, .18, .4, .65, .85)]
        if q.get("refract") and not q.get("opacity", 1):
            continue                                     # 歪みだけの層は、無地の部屋では見えない
        D = [room.diff(clip, t) for t in T]
        power = [x.max(-1).mean() for x in D]
        k = int(np.argmax(power))
        see = max(map(_strong, D))
        peak[name] = (T[k], power[k], D[k])
        if see < .05 and (see := room.close(clip, T[k])) < .05:
            say("unseen", name, T[k], f"単独で描いても、ほとんど見えません（濃さの差 {see:.0%}）", "大きさ・明るさ・色を見直すか、要らなければ消す")
            continue
        area = (D[k].max(-1) > 14).mean()
        # 急に消える：寿命の終わり直前の強さ
        tail = _clock(d, b-1.2/d["fps"])
        left = room.diff(clip, tail).max(-1).mean() if b <= seconds and b-a > .22 else 0           # 0.2秒ほどの光は、途切れて見えるのが普通
        if left > power[k]*.45 and power[k] > .25:
            if q["type"] == "particles":
                key = "material.fade" if "material" in q else None
                fix = [(name, key, [[0, 1], [.7, 1], [1, 0]])] if key and "model" not in q else []
            else:
                fix = [(name, "curves.opacity", [[0, 1], [recipes.r4(.6*q.get("life", 1)), 1], [recipes.r4(q.get("life", 1)), 0]])]
            say("pop", name, tail, f"消える直前まで {left/power[k]:.0%} の強さが残り、ぷつっと消えます", "終わりに向けて薄くする", *fix)
        # 横から見て線になる
        if q["type"] == "arc" and area > .02:
            side = (room.diff(clip, T[k], side=True).max(-1) > 14).mean()
            (flat if side < area*.14 else solid).append((name, T[k], area, side/area))
        elif area > .02:
            solid.append((name, T[k], area, 1.))
        # 粒が塊のまま回る
        big = "model" in q or stack.get(q, "material.map") in ("petal", "leaf", "flake", "star", "shard")
        if big and q["type"] == "particles" and q.get("count", 0) >= 8 and b-a > .8:
            rows_ = [spinning(d, name, a+(b-a)*u) for u in (.2, .35, .5, .65)]
            near = [r for r in rows_ if r[0] > .85]
            way = [r[2]/np.linalg.norm(r[2]) for r in near if np.linalg.norm(r[2]) > .15]
            bent = max((np.degrees(np.arccos(np.clip(p @ q_, -1, 1))) for p in way for q_ in way), default=0.)
            if len(near) > 1 and (bent > 40 or max(r[1] for r in near) > .3):      # まっすぐ流れる雨や煙は数えない
                same = np.mean([r[0] for r in near])
                cure = [(name, "turbulence", dict(power=4., span=.6, rate=1.))]
                if q.get("follow"):
                    cure.append((name, "follow", recipes.r4(q["follow"]*.25)))
                if q.get("swirl"):
                    cure.append((name, "swirl", recipes.r4(q["swirl"]*.4)))
                say("block", name, a+(b-a)*.5, f"動きの {same:.0%} が1つの塊の動きで説明でき、全体が貼り付いたまま回って見えます", "道への付き方を弱め、風の乱れを足して1粒ずつ動かす", *cure)

    if flat and sum(x[2] for x in flat) > sum(x[2] for x in solid):       # 主な面が、どれも同じ向きの1枚
        name, t, area, k = max(flat, key=lambda x: x[2])
        say("thin", name, t, f"横から見ると、正面の {k:.0%} の広さしかなく線に見えます（{len(flat)} 層）", "カメラが回るカットでは、傾きの違う同じ層を1枚足す")

    # ---- 重ねた絵
    probe = sorted({round(t, 3) for t, _, _ in peak.values()} | {round(_clock(d, seconds*u), 3) for u in (.15, .35, .6)})
    whole = {t: room(full, t) for t in probe}
    room.diff(full, 0.)
    dim = {t: np.abs(a-room.empty[False, False]) for t, a in whole.items()}
    whites = [(*room.white(full, t), t) for t in probe]
    share, mask, t = max(whites, key=lambda x: x[0])
    if share > WHITE and min(room.white(full, t+k)[0] for k in (.09, .17)) > WHITE*.75:      # 当たりの一瞬の白は、狙った強調として数えない
        by = []
        for q in shown:
            if q["name"] in peak and stack.get(q, "material.blend", "add") == "add":
                x = room.diff(Clip(_solo(d, q["name"])), t).max(-1)[mask].mean()
                by.append((x, q))
        by = [q for x, q in sorted(by, key=lambda r: -r[0])[:3] if x > 30]
        fix = [(q["name"], "material.gain" if "material" in q else "glow", _scaled(q, "material.gain" if "material" in q else "glow", .62)) for q in by]
        say("white", by[0]["name"] if by else None, t, f"光っている所の {share:.0%} が真っ白のまま続き、色と模様が消えています", "強く重なっている層の明るさを下げる", *fix)
    for q in shown:
        name = q["name"]
        if name not in peak or any(r["layer"] == name and r["kind"] == "unseen" for r in rows):
            continue
        t = round(peak[name][0], 3)
        gone = _strong(np.abs(room(Clip(_rest(d, name)), t)-whole[t]))
        if gone < .02:
            say("buried", name, t, f"外しても絵がほとんど変わりません（濃さの差 {gone:.0%}）", "ほかの層の後ろに隠れています。順番を手前へ動かすか、要らなければ消す")
    if peak:
        t = max(dim, key=lambda k: dim[k].mean())
        night, noon = _strong(dim[t]), _strong(room.diff(full, t, day=True))
        if night > .3 and noon < max(.16, night*.2):
            level = 1. if d.get("backdrop") else "auto"
            say("day", None, t, f"明るい背景では、いちばん濃い所の差が {night:.0%} から {noon:.0%} に落ち、ほとんど見えません", "背景の明るさに合わせて濃い下地を敷く設定（backdrop）を入れる" if level == "auto" else "いまの下地では足りません。色を濃くするか、混ぜて描く層（material.blend=over）を足す", *([(None, "backdrop", level)] if level == "auto" else []))
    rows.sort(key=lambda r: (not r["must"], r["at"]))
    out = dict(ok=not any(r["must"] for r in rows), issues=rows, checked=[KINDS[k] for k in KINDS],
               not_checked=["色の好み", "動きの気持ちよさ", "物や人物との前後", "再生の重さ"])
    if advice:
        out["polish"] = polish(d)
    if pictures:
        for r in rows:
            r_t = min(r["at"], seconds-1/d["fps"])
            shots[id(r)] = room(full, r_t, day=r["kind"] == "day", side=r["kind"] == "thin").astype(np.uint8)
        out["pictures"] = [shots[id(r)] for r in rows]
    return out


def fix(d, issue):
    """1件の直し方を設計に入れる。値で書けない物は None"""
    if not issue["fix"]:
        return None
    d = deepcopy(d)
    for name, path, value in issue["fix"]:
        if name is None and path == "frames":
            d = recipes.fit(d | dict(frames=1, columns=1)) if recipes.length(d["layers"]) > d["frames"]/d["fps"] else recipes.fit(d, spare=.4)
        elif name is None:
            k = value/d[path] if path == "height" else 1
            d = d | {path: value}
            if path == "height" and d["target"][2] > 0:   # 床の位置を保ったまま上へ広げる
                d["target"] = [*d["target"][:2], recipes.r4(d["target"][2]*(1+(k-1)*.6))]
        else:
            stack._put(stack.layer(d, name), path, value)
    return validate(d)


def repair(d, rounds=3):
    """値で直せる物を入れて測り直す。直したつもりで別の不具合が増えた直しは捨てる"""
    done, skip = [], set()
    now = check(d)
    for _ in range(rounds):
        todo = [r for r in now["issues"] if r["fix"] and (r["kind"], r["layer"]) not in skip]
        if not todo:
            break
        for r in todo:
            key = (r["kind"], r["layer"])
            trial = fix(d, r)
            new = check(trial)
            same = [x for x in new["issues"] if (x["kind"], x["layer"]) == key]
            if len(new["issues"]) < len(now["issues"]) or (not same and sum(x["must"] for x in new["issues"]) <= sum(x["must"] for x in now["issues"])):
                d, now = trial, new
                done.append(dict(kind=r["title"], layer=r["layer"], how=r["how"]))
                break
            skip.add(key)
        else:
            break
    return d, done, now


def frame(d):
    """中身に合わせて、写す中心・高さと、全体の長さを決め直す。カメラの向きは変えない"""
    from .scene import Clip
    from ..core.render import orbit
    d = {k: v for k, v in validate(d).items()}
    n = math.ceil((recipes.length(d["layers"])+.1)*d["fps"])
    d = recipes.grid(d, max(n, 2)) if "clock" not in d else d
    probe = {k: v for k, v in d.items() if k != "parts"}
    h = max(d["height"], 1.)
    for _ in range(6):                                   # まず全部が入る広さを探し、そこで外枠を測る
        room, clip = Room(probe | dict(height=h)), Clip(probe)
        every = np.array([room.square(clip, i/d["fps"]) for i in range(d["frames"])])
        a = every.max(axis=0)
        if _border(a) <= EDGE or h > 60:
            break
        h *= 1.6
    y, x = np.nonzero(a > EDGE)
    if not len(x):
        return validate(d)
    N = len(a)
    V = orbit(d["target"], d["yaw"], d["pitch"], 60)[1][:3, :3]
    cx, cy = ((x.min()+x.max()+1)/2/N-.5)*h, (.5-(y.min()+y.max()+1)/2/N)*h
    to = np.asarray(d["target"], float)+V[0]*cx+V[1]*cy
    size = max(np.ptp(x)+1, np.ptp(y)+1)/N*h*1.12+.05
    d = d | dict(target=[recipes.r4(c) for c in to], height=math.ceil(min(max(size, .3), 100)*20)/20)
    clip = Clip({k: v for k, v in d.items() if k != "parts"})
    for _ in range(8):                                   # 広い絵で見落とした小さい物が、端に残っていないか
        room = Room(d)
        if max(_border(room.square(clip, i/d["fps"])) for i in range(d["frames"])) <= EDGE:
            break
        d = d | dict(height=math.ceil(d["height"]*1.07*20)/20)
    if "clock" not in d:                                 # 見えなくなった後の空のコマを詰める。広さを決めた後の濃さで見る
        seen = [i for i in range(d["frames"]) if room.square(clip, i/d["fps"]).max() > 6]
        if seen:
            d = recipes.grid(d, max(seen[-1]+3, 2))
    return validate(d)


def look(d, out, against=None, steps=8):
    """AIや人がすぐ見るための一覧。上2段は正面を大きく、下は横と昼。against を渡すと、前の版をその上に並べる"""
    from pathlib import Path
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    from .scene import Clip
    d = {k: v for k, v in validate(d).items() if k != "parts"}
    T = d["frames"]/d["fps"]
    times = [round(((i+.35)/steps)**1.35*T, 3) for i in range(steps)]      # 出だしほど細かく見る
    room, clip, half = Room(d), Clip(d), steps//2
    big, small = (SIZE[0]*2-4, SIZE[1]*2-4), SIZE
    a = Image.new("RGB", (SIZE[0]*steps, (2 if not against else 4)*(big[1]+26)+2*(small[1]+4)), "#14161c")
    p, y, seen = ImageDraw.Draw(a), 0, []
    label = lambda x, y, text, c="#dfe8ff": p.text((x+6, y+3), text, font=font(15), fill=c)
    versions = [("正面", clip)]
    if against:
        versions.insert(0, ("前の版", Clip({k: v for k, v in validate(against).items() if k != "parts"})))
    for name, c in versions:
        plain = room(None, 0, size=big)
        for i, t in enumerate(times):
            x = room(c, t, size=big)
            at = (i % half)*(big[0]+4), y+(i//half)*(big[1]+26)
            a.paste(Image.fromarray(x.astype(np.uint8)), (at[0], at[1]+22))
            label(*at, f"{name}　{t:.2f}秒", "#ffd98a" if name == "前の版" else "#dfe8ff")
            if c is clip:
                x = np.abs(x-plain).max(-1)
                seen.append(dict(time=t, area=round(float((x > 14).mean()), 3), strength=round(float(np.partition(x.ravel(), -160)[-160:].mean())/255, 2)))
        y += 2*(big[1]+26)
    for name, k, ink in (("横から", dict(side=True), "#dfe8ff"), ("昼", dict(day=True), "#5a3a08")):
        for i, t in enumerate(times):
            a.paste(Image.fromarray(room(clip, t, **k).astype(np.uint8)), (SIZE[0]*i, y))
            label(SIZE[0]*i, y, f"{name}　{t:.2f}秒", ink)
        y += small[1]+4
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    a.save(out, quality=90)
    return dict(image=str(out), seconds=round(T, 3), frames=seen,
                layers=[dict(name=q["name"], group=q.get("group", ""), type=q["type"], shown=_shown(q), start=round(float(_clock(d, _span(q, d)[0])), 3), end=round(float(_clock(d, _span(q, d)[1])), 3)) for q in d["layers"]])


def sheet(d, out, found=None):
    """見つけた物を、場所の絵と直し方つきで1枚に並べる"""
    from pathlib import Path
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    r = found or check(d, pictures=True)
    W, H = SIZE
    rows = r["issues"]
    a = Image.new("RGB", (1180, 64+max(1, len(rows))*(H+12)), "#14161c")
    p = ImageDraw.Draw(a)
    p.text((16, 14), "検査  "+("不具合は見つかりませんでした" if not rows else f"直す {sum(x['must'] for x in rows)} 件  ・  注意 {sum(not x['must'] for x in rows)} 件"), font=font(24), fill="#dfe8ff")
    for i, (x, shot) in enumerate(zip(rows, r.get("pictures", []))):
        y = 64+i*(H+12)
        a.paste(Image.fromarray(shot), (16, y))
        p.text((W+36, y+6), ("● " if x["must"] else "○ ")+x["title"]+(f"　{x['layer']}" if x["layer"] else "　全体")+f"　{x['at']:.2f}秒", font=font(22), fill="#ff9c8a" if x["must"] else "#ffd98a")
        p.text((W+36, y+48), x["text"], font=font(18), fill="#ffffff")
        p.text((W+36, y+84), "直し方　"+x["how"], font=font(18), fill="#9db4e6")
        p.text((W+36, y+118), "自動で直せます（--repair）" if x["fix"] else "手で直してください", font=font(16), fill="#7c879c")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    a.save(out, quality=90)
    return r
