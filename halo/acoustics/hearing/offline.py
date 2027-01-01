"""動画の書き出し。系統ごとに同じ1系統で混ぜ、最後に音量をそろえる。"""
import numpy as np
from .. import BUSES
from ...sound import SR
from .engine import MAXN, Engine
from .loudness import Night, normalize
from .presets import resolve, tuned


def ears_at(cams, t):
    """→ (位置, 右, 前), カットの番号。コマの間は直線でつなぐ（コマごとに止めると、音の高さが細かく揺れる）。"""
    k = next((k for k, c in enumerate(cams) if t < (c.start+c.n)/c.fps), len(cams)-1)
    c = cams[k]
    u = float(np.clip(t*c.fps-c.start, 0, c.n-1))
    i = int(u)
    j, w = min(i+1, c.n-1), u-i
    eye = c.eye[i]*(1-w)+c.eye[j]*w
    view = c.view[i, :3, :3]*(1-w)+c.view[j, :3, :3]*w
    front = -view[2]/np.linalg.norm(view[2])
    right = view[0]-(view[0]@front)*front
    return (eye, right/np.linalg.norm(right), front), k


def run(engine, events, n, ear, bed=None, music=None, curve=None, keep=None):
    """events: [(波形, 合図)] 時刻順。ear(秒) → (向き, カット)。→ (n,2)。keep に下げ幅の列を残せる。"""
    engine.reset()
    engine.share = 0
    out, k, last = np.zeros((n, 2), np.float32), 0, None
    for b, start in enumerate(range(0, n, MAXN)):
        m = min(MAXN, n-start)
        while k < len(events) and round(events[k][1]["t"]*SR) < start+m:
            engine.add(*events[k])
            k += 1
        where, shot = ear((start+m)/SR)
        quiet = not engine.active and not engine.voices and bed is None and music is None and not np.any(engine.past)
        duck = None if curve is None else (curve[b], curve[b+1])
        if quiet and keep is None:
            last = shot
            continue
        out[start:start+m] = engine.mix(m, start, where, None if bed is None else bed[start:start+m],
                                        None if music is None else music[start:start+m], duck, cut=last is not None and shot != last)
        if keep is not None: keep.append(engine.duck)
        last = shot
    return out


def mixdown(cfg, events, render, group, n, ear, walls=None, bed=None, music=None, river=None, native=True, probes=None):
    """→ 系統名: (n,2)。events は時刻順の合図、render(合図) は乾いた音。"""
    h = resolve(cfg["hearing"])
    engine = Engine(h, cfg["space"], cfg["seed"], walls, native=native, probes=probes)
    rows = {name: [] for name in BUSES}
    keys = []
    for e in events:
        if round(e["t"]*SR) >= n: continue
        item = (render(e), e)
        rows[group(e)].append(item)
        if e.get("priority", 1) >= h["important"] or tuned(h, e, group(e)).get("important"): keys.append(item)
    curve = None
    if keys and h["duck"]:                    # 大事な音は系統をまたいで効くので、先に下げ幅だけ求める
        curve = [1.]
        run(engine, keys, n, ear, keep=curve)
    tracks = {}
    for name in BUSES:
        b, m = (bed, river) if name == "environment" else (None, music) if name == "bgm" else (None, None)
        if not rows[name] and b is None and m is None:
            tracks[name] = np.zeros((n, 2), np.float32)
        else:
            tracks[name] = run(engine, rows[name], n, ear, b, m, curve)
    return tracks


def listen(cfg, events, render, start, seconds, where, walls=None, probes=None):
    """固定した耳で短く確かめる（Sound Studio の試聴）。"""
    from ..scene import group
    rows = sorted((dict(e, t=e["t"]-start) for e in events), key=lambda e: e["t"])
    n = min(12*SR, int(seconds*SR))
    tracks = mixdown(cfg, rows, render, group, n, lambda t: (where, 0), walls, probes=probes)
    y = sum(x*cfg["mix"].get(k, 1.) for k, x in tracks.items())*cfg["mix"].get("master", 1.)
    return master(y, resolve(cfg["hearing"]))[0]


def master(y, h):
    """小音量向けの圧縮 → 音量のそろえ → 真のピークの制限。→ 波形, 測定値"""
    if h["night"]:
        night = Night(h["night"])
        y = np.concatenate([night.process(y[i:i+MAXN].astype(float)) for i in range(0, len(y), MAXN)])
    return normalize(y, h["loudness"], h["ceiling"])


def report(h, levels, probes=None):
    """audio.json に残す要約。"""
    from .room import Room
    rooms = []
    if probes:
        from .simulate import Spot
        for p in probes["probes"]:
            r = Spot(p, h)
            rooms.append(dict(place="simulate", eye=p["eye"], rt_seconds=[round(float(v), 3) for v in r.rt], level=round(float(r.level), 4),
                              open=round(r.open, 3), planes=len(p["planes"])))
    for p in h["rooms"][bool(probes):]:
        r = Room(p, h)
        rooms.append(dict(place=p["key"], size=[round(float(v), 3) for v in r.size], rt_seconds=[round(float(v), 3) for v in r.rt],
                          critical_distance_m=None if r.distance is None else round(r.distance, 3)))
    keep = ("style", "output", "night", "loudness", "ceiling", "duck", "important", "delay", "doppler", "fall")
    out = dict({k: h[k] for k in keep}, rooms=rooms, **levels)
    if h["adjust"]: out["adjust"] = h["adjust"]
    if probes: out["materials"] = probes["materials"]
    return out
