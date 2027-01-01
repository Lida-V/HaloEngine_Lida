# Copyright (c) 2026 Lida
"""戦闘の音（AU112）。解いた動きから、風切り・打ち合い・打撃・足音をシミュレーションで作る。録音は使わない。

風切りは刃（こぶし）の実際の通り道と速さから、打ち合いは2本の刃の当たった所と相対の速さから、打撃はこぶしの速さから決まる。
指示の "音" に {"演出": 0〜1, "音量": 0〜2, "靴": "下駄"} を書く。靴は、書かなければ人物の靴のメッシュを測る。鳴らさないときは "音": false
"布": "絹" で服の布の種類を決める（書かなければ作品の cloth.json、無ければ綿。羽は羽）。"衣ずれ"・"環境音" は大きさ 0〜2。
環境音は、場面の木と風、無ければ「聞こえ方」の場所（森・野原・谷・雪原・街）から作る。
"聞こえ方": "大広間 演出" と書くと、鳴った場所・距離・部屋の響きまで計算する（docs/立体音響.md の書き方）。書かなければ左右の寄りだけ。
"""
import numpy as np
from . import body, check, weapon
from ..core.coords import skel_to_world

# 演出では、動作の音を前へ、足音を後ろへ下げる（素手の風切りは、計算どおりだと足音に埋もれる）。リアル（0）では計算のまま
DEFAULT = dict(演出=.7, 音量=1., 靴=None, 聞こえ方=None, 布=None, 衣ずれ=1., 環境音=1.)
FIST_KG = 3.2


def settle(d):
    """指示の "音" を確かめる → {"演出", "音量"} か None（鳴らさない）"""
    from .score import bad, num, only
    if d is False:
        return None
    if d is True or d is None:
        return dict(DEFAULT)
    if not isinstance(d, dict):
        bad("音", "{\"演出\": 0〜1, \"音量\": 0〜2, \"靴\": \"下駄\"} か false です")
    only(d, tuple(DEFAULT), "音")
    from ..sfx import shoe as wearing
    shoe = d.get("靴")
    if shoe is not None:
        try:
            wearing.settle(shoe)
        except ValueError as e:
            bad("音", f"靴 {e}")
    fabric = d.get("布")
    if fabric is not None:
        from ..sfx.cloth import FABRICS
        if fabric not in FABRICS:
            bad("音", f"布 {fabric!r} がありません。使えるのは {'、'.join(FABRICS)}")
    place = d.get("聞こえ方")
    if place is not None:
        from ..acoustics.hearing import resolve
        try:
            if resolve(place)["simulate"] is not None:
                raise ValueError("戦闘では場所の名前で書いてください（シミュレーションは作品の sound.json で使います）")
        except (ValueError, TypeError) as e:
            bad("音", f"聞こえ方 {e}")
    return dict(靴=shoe, 聞こえ方=place, 布=fabric, 衣ずれ=num(d, "衣ずれ", 1., 0, 2, "音"), 環境音=num(d, "環境音", 1., 0, 2, "音"),
                演出=num(d, "演出", DEFAULT["演出"], 0, 1, "音"), 音量=num(d, "音量", DEFAULT["音量"], 0, 2, "音"))


def ear(p, sec):
    """その時刻のカメラの (場所, 右の向き)"""
    f = int(np.clip(round(sec*p.fps), 0, p.F-1))
    c = next((c for c in p.cams if f < c.start+c.n), p.cams[-1])
    return c.eye[f-c.start], c.view[f-c.start][0, :3]


def side(p, at, sec):
    eye, right = ear(p, sec)
    v = np.asarray(at)-eye
    return float(np.clip(v@right/max(np.linalg.norm(v), .1), -.8, .8))


def line(s, name, h):
    """当てに行く物の、根元と先の通り道（世界 m、細かい解の刻み）"""
    if h["道"] == "剣":
        return check.blade_of(s, name)
    q, D, P = s.exact(name)
    a, b = (s.rig.i[n+"."+h["道"]] for n in ("Forearm", "Hand"))
    return skel_to_world(P[a]*s.scale), skel_to_world(P[b]*s.scale)


def blade_body(s):
    """持っている剣の形 → 響き。モデルの見た目のまま、決めた重さ（weapon.KG）になる太さとみなす"""
    from ..sfx import form
    part = s.base.parts[weapon.PART]
    return form.study([(part.V*s.scale, part.T, "鋼")], kind="棒", kg=weapon.KG*(weapon.size(s.rig)*s.scale)**3)


def blade_shape(s):
    """刃の根元から切先までの幅と厚み → 風切りへ渡す形。flat は、休止姿勢での平らな面の向き（骨格軸）"""
    from ..move.sword import hand
    from ..sfx import form
    part, k, g = s.base.parts[weapon.PART], weapon.size(s.rig), hand(s.rig, "R")
    at, along = s.rig.H[s.rig.i[weapon.BONE]], g["th"]/np.linalg.norm(g["th"])
    m = s.scale
    return form.profile([(part.V*m, part.T, "鋼")], ((at+along*weapon.BLADE[0]*k)*m, (at+along*weapon.BLADE[1]*k)*m), g["f"], kg=weapon.KG*.7*(k*m)**3)      # 重さの7割が刃


def tilt(tip, face):
    """速く動いている間の、刃の傾き（度）。0 は刃筋がまっすぐ、90 は平で打つ"""
    v = np.gradient(tip, axis=0)
    n = np.linalg.norm(v, axis=1)
    k = n > .6*n.max()
    return round(float(np.median(np.degrees(np.arcsin(np.clip(np.abs((v*face).sum(1)[k]/n[k]), 0, 1))))))


def cues(s, plans, p):
    """→ [dict(t 映像の秒, sound 効果音の設計, gain, pan, 名前, 人物)]。時刻は当たり・山の瞬間"""
    look = s.d["音"]
    how, rows, seed, shape = look["演出"], [], 1, None
    for n, f in s.fighters.items():
        q, D, P = s.exact(n)
        m = s.M[n]
        for h in f.hits:
            seed += 7
            A, B = line(s, n, h)
            i = int(round(h["t"]*q.rate))
            met = h["結果"] != "空振り"
            a = max(0, int((h["予備"][1]-.06)*q.rate))
            b = min(len(q.t)-1, i if met else int(np.ceil((h["終わり"]+.05)*q.rate)))
            eye, right = ear(p, body.shown(m, h["t"]))
            sword = h["道"] == "剣"
            length = float(np.linalg.norm(B[i]-A[i]))
            lean = None
            if b-a > 4:
                path = dict(t=q.t[a:b+1]-q.t[a], root=A[a:b+1], tip=B[a:b+1], ear=eye, right=right)
                fast = a+int(np.argmax(np.linalg.norm(np.diff(B[a:b+1], axis=0), axis=1)))
                design = dict(kind="剣を振る" if sword else "拳を振る", style=how, seed=seed, length=length, path=path)
                if h["型"] == "突き" and sword:
                    design["thick"] = .012                            # 突きは切先だけが空気を割るので、刃の向きは効かない
                elif sword:
                    shape = shape or blade_shape(s)
                    design["blade"] = shape
                    # 今の動きは、刃の向きを振る向きへそろえていない。斬る音として聞こえるよう、刃筋は立っているとみなし、実際の傾きは報告に出す
                    face = skel_to_world(np.einsum("fij,j->fi", D[s.rig.i[weapon.BONE], a:b+1], shape["flat"]))
                    lean = tilt(B[a:b+1], face)
                rows.append(dict(sound=design, start=float(q.t[a]), when=m, gain=.9*(1+.6*how) if sword else .8*(1+1.5*how), pan=0., 名前="風切り", 人物=n, pos=(A[fast]+3*B[fast])/4, 刃の傾き=lean))
            if not met:
                continue
            t, who = body.shown(m, h["t"]), h["相手"]
            j = max(1, i-2)
            if h["結果"] == "受けられる":
                C, E = check.blade_of(s, who)
                gap, u, v = check.segments(A, B, C, E)
                X, Y = A+(B-A)*u[i], C+(E-C)*v[i]
                V = (X[i]-X[j]-(Y[i]-Y[j]))*q.rate/(i-j)
                e = min(len(q.t)-1, i+int(.25*q.rate))
                slide = float(np.abs(np.diff(u[i:e+1])).sum()*length/max(.05, (e-i)/q.rate))
                body_ = blade_body(s)
                blade = lambda at: dict(form=body_, at=float(np.clip(.22+.78*at, .05, .97)))
                design = dict(kind="剣の打ち合い", style=how, seed=seed, speed=float(np.clip(np.linalg.norm(V), 1.5, 40)), a=blade(u[i]), b=blade(v[i]))
                if slide > .15:
                    design["slide"] = min(6., slide)
                at, name = X[i], "打ち合い"
            else:
                pt = skel_to_world(body.strike_point(s.rig, D, P, s.scale, h))
                V = float(np.linalg.norm(pt[i]-pt[j])*q.rate/(i-j))
                design = dict(kind="殴る" if not sword else "重い一撃", style=how, seed=seed, speed=float(np.clip(V, 2, 40)))
                if not sword:
                    design["mass"] = FIST_KG
                at, name = pt[i], "打撃"
            rows.append(dict(t=t, sound=design, gain=1., pan=side(p, at, t), 名前=name, 人物=n, pos=at))
    return rows


def steps(s, plans, p):
    """足音。履いている靴の形と材質、足が着く速さ・滑り・着いている長さから、1歩ずつ計算する"""
    from ..acoustics.scene import footsteps
    from ..sfx import shoe
    look, out = s.d["音"], []
    for k, (n, q) in enumerate(plans.items()):
        for j, e in enumerate(r for r in footsteps(s, q, dict(cloth_motion=1, contacts=[], gear=0)) if "foot" in r):
            design = dict(e["foot"], style=look["演出"]*.7, seed=101+k*50+j)
            if look["靴"]:
                design["shoe"] = shoe.settle(look["靴"])
            out.append(dict(t=e["t"], sound=design, gain=.75*(1-.3*look["演出"]), pan=side(p, e["pos"], e["t"]), 名前="足音", 人物=n, pos=e["pos"]))
    return out


def clothes(s, plans, p):
    """衣ずれ。2人とも同じ服なので、面の選び方は使い回し、動きだけを測る → ([(人物, 切った音)], 要約)"""
    from ..sfx import garment
    look, out, info = s.d["音"], [], {}
    if not look["衣ずれ"]:
        return out, info
    d = garment.settings(getattr(s, "folder", None), look["布"])
    made = garment.places(s.base, d, s.scale)
    for k, (n, q) in enumerate(plans.items()):
        rows, info[n] = garment.voices(garment.measured(s.base, s.scale, q, d, made), p.F/p.fps, look["演出"], 7+k, look["衣ずれ"])
        out += [(n, r) for r in rows]
    return out, info


def outdoors(s, p, seconds):
    """場面の環境音 → (音 (N,2) か None, 要約)"""
    from ..sfx import ambience
    look, place = s.d["音"], None
    if not look["環境音"]:
        return None, None
    if look["聞こえ方"]:
        from ..acoustics.hearing import resolve
        place = resolve(look["聞こえ方"])["place"]
    x, info = ambience.scene(getattr(s, "world", None), s.spec.get("world"), place, p, seconds)
    return (None if x is None else ambience.level(x, look["環境音"])), info


def track(s, plans, p):
    """→ (音 (N,2), 一覧)"""
    from .. import sfx
    from ..sfx.common import put
    from ..sound import SR
    look = s.d["音"]
    out = np.zeros((int(np.ceil(p.F/p.fps*SR)), 2))
    rows, events = [], []
    place = look["聞こえ方"]
    for r in cues(s, plans, p)+steps(s, plans, p):
        d = r["sound"] if place is None else dict(r["sound"], look=dict(tail=0.))      # 場所の響きを通すときは、音そのものの余韻を重ねない
        got = sfx.make(d)
        t = r["t"] if "t" in r else body.shown(r["when"], r["start"]+got.mark)        # 風切りは、いちばん速い瞬間を合わせる
        if place is None:
            put(out, got.x.astype(float), t-got.mark, r["pan"], r["gain"]*.8)
        else:
            events.append(event(r, got, t-got.mark, p))
        rows.append(dict(名前=r["名前"], 人物=r["人物"], 秒=round(t, 3), コマ=round(t*p.fps, 2), 左右=round(r["pan"], 2),
                         値={k: v for k, v in got.info.items() if k in ("spl", "top_speed", "pitch", "force", "touches", "floor", "make_seconds")}
                             | ({"刃の傾き": r["刃の傾き"]} if r.get("刃の傾き") is not None else {})))
    worn, info = clothes(s, plans, p)
    for n, r in worn:
        if place is None:
            put(out, r["wave"].astype(float), r["t"], side(p, r["pos"], r["t"]), .8)
        else:
            events.append(dict(kind="cloth", t=r["t"], pos=r["pos"], 波形=r["wave"]*.8, priority=1))
    for n, v in info.items():
        rows.append(dict(名前="衣ずれ", 人物=n, 秒=0., コマ=0., 左右=0., 値=v))
    air, wind = outdoors(s, p, len(out)/SR)
    if air is not None:
        rows.append(dict(名前="環境音", 人物="", 秒=0., コマ=0., 左右=0., 値=wind))
    if place is not None:
        out = around(events, place, p, len(out), air)
        return np.clip(out*look["音量"], -1, 1).astype(np.float32), sorted(rows, key=lambda r: r["秒"])
    if air is not None:
        out += air[:len(out)]
    return sfx.limit(out*look["音量"]).astype(np.float32), sorted(rows, key=lambda r: r["秒"])


KIND = {"足音": "step", "風切り": "clip", "打ち合い": "hit", "打撃": "hit"}


def event(r, got, t, p):
    """計算した音 → 立体音響へ渡す合図と、1本にまとめた波形。左右の寄りは場所から付け直すので、ここでは捨てる"""
    x = got.x.astype(np.float32)
    x = (x.mean(1) if x.ndim == 2 else x)*float(r["gain"]*.8)
    n = 0
    if t < 0:                       # 映像の始まりより前に鳴り始める分は切る
        n, t = min(len(x), int(round(-t*48000))), 0.
    return dict(kind=KIND[r["名前"]], t=float(t), pos=np.asarray(r["pos"], float).tolist(), 波形=x[n:], priority=2 if r["名前"] in ("打ち合い", "打撃") else 1)


def around(events, place, p, n, air=None):
    """場所・距離・部屋の響き・耳の聞こえ方を通す（halo/acoustics/hearing）→ (N,2)。air はまわりの音なので、響きを通さずに足す"""
    from ..acoustics import BUSES, load
    from ..acoustics.hearing import offline, resolve
    from ..acoustics.scene import group
    cfg = load(".", design=dict(hearing=place))
    events = sorted(events, key=lambda e: e["t"])
    tracks = offline.mixdown(cfg, events, lambda e: e["波形"], group, n, lambda t: offline.ears_at(p.cams, t))
    mix = sum(tracks[k] for k in BUSES)
    if air is not None:
        mix = mix+air[:n].astype(np.float32)
    return offline.master(mix, resolve(place))[0]


def write(s, plans, p, path):
    """動画へ入れる WAV を書く → (場所, 一覧)。鳴らさない指示なら (None, [])"""
    if s.d.get("音") is None:
        return None, []
    from ..sfx.command import save
    x, rows = track(s, plans, p)
    save(path, x)
    return path, rows
