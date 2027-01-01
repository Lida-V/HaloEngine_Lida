# Copyright (c) 2026 Lida
"""MP32。視線をそらす・泳がせる・見直す・伏せる動きと、まばたき・表情を加える。

そらす長さと間隔は Andrist ほか（2013・2014）の会話の実測を出発点にし、短いカットで読めるよう詰めた【仮】。
  聞いている間の軽いそらし  長さ 1.14 秒、間隔 7.21 秒、横が多い
  答える前の考えるそらし    答えの 1.32 秒前から、上が多い
"""
from copy import copy
import numpy as np
from ..film import face
from ..film.dims import strength
from ..move.tools import smooth, ss5

LISTEN_S, LISTEN_GAP = 1.14, 7.21
LID = .034               # 伏せ 1 度につれて下りる上まぶたの割合【仮】
HEAD = .4                # そらす角度のうち頭が受け持つ割合。残りが目


def decode(w, F, A):
    g = lambda k: np.broadcast_to(np.asarray(w.get(k, 0.), float), (F,))
    return (g("eyeLookOutLeft")*A["Out"]-g("eyeLookInLeft")*A["In"],
            g("eyeLookUpLeft")*A["Up"]-g("eyeLookDownLeft")*A["Down"])


def schedule(fx, side, seed, free, replies, checks):
    """そらす区間の一覧。free: 視線を動かしてよいコマ、replies: 返事のコマ、checks: 見直すコマ。"""
    fps, F = fx.fps, fx.F
    rng = np.random.default_rng(seed)
    a = fx("そらし")
    out = []
    for f in replies:
        i, j = f-round(.55*fps), f+round(.1*fps)
        if i >= 0 and a[f] >= .3 and free[i:j].all():
            out.append(dict(kind="答える前", first=i, last=j, yaw=side*20., pitch=9.))
    edges = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
    for i, j in zip(edges[::2], edges[1::2]):
        f = i+round((.35+.3*rng.random())*fps)
        while f < j:
            amount = a[f]
            n = round(LISTEN_S*min(1., .5+.3*amount)*fps)
            if amount > .15 and f+n <= j and not any(q["first"]-3 < f+n and f < q["last"]+3 for q in out):
                out.append(dict(kind="そらす", first=int(f), last=int(f+n), yaw=side*(17.+4*rng.random()), pitch=-5.))
            f += max(n, 1)+round(LISTEN_GAP/(1+3.*max(amount, 0.))*(.8+.4*rng.random())*fps)-n
    for f, yaw, pitch in checks:
        n = round(.62*fps)
        if f+n <= F and fx("見直し")[f] >= .3 and not any(q["first"]-2 < f+n and f < q["last"]+2 for q in out):
            out.append(dict(kind="見直す", first=int(f), last=int(f+n), yaw=yaw, pitch=pitch))
    return sorted(out, key=lambda q: q["first"])


def offsets(fx, rows, seed, free):
    """(目と頭を合わせた横, 縦, 頭の横, 頭の縦) 度。"""
    F, fps = fx.F, fx.fps
    t = np.arange(F)
    yaw, pitch = np.zeros(F), -fx("伏せ")*smooth(free.astype(float), .12*fps)
    hy, hp = np.zeros(F), np.zeros(F)
    quick, slow = max(2, round(.09*fps)), max(4, round(.26*fps))
    for q in rows:
        a, b = q["first"], q["last"]
        if q["kind"] == "見直す":
            size = np.minimum(fx("見直し"), 1.)
        else:
            size = np.minimum(1., .6+.4*fx("そらし"))
        eye = ss5(a, a+quick, t)*(1-ss5(b-quick, b, t))
        head = ss5(a, min(a+slow, b), t)*(1-ss5(max(a, b-slow), b, t))
        yaw += q["yaw"]*size*eye
        pitch += q["pitch"]*size*eye
        hy += HEAD*q["yaw"]*size*head
        hp += HEAD*q["pitch"]*size*head
    if "泳ぎ" in fx.x:
        rng = np.random.default_rng(seed+11)
        jump = np.zeros((2, F))
        f = 0
        while f < F:
            n = max(3, round(rng.uniform(.22, .6)*fps))
            jump[:, f:f+n] = rng.uniform(-1, 1, 2)[:, None]*[[1.], [.45]]
            f += n
        jump = np.stack([smooth(v, .035*fps) for v in jump])*fx("泳ぎ")*free
        yaw += jump[0]
        pitch += jump[1]
    return yaw, pitch, hy, hp


def turn(rig, p, hy, hp):
    if not (hy.any() or hp.any()):
        return p
    out = copy(p)
    out.D, out.P = face.turn_head(rig, p.D, p.P, hy, hp)
    same = (hy == 0) & (hp == 0)
    out.D[:, same], out.P[:, same] = p.D[:, same], p.P[:, same]
    return out


def eyes(w, fx, off, marks, quiet):
    """視線・まばたきの項目を書き替えた写し。quiet: まばたきを足さないコマ。"""
    lim = strength(marks)
    F = fx.F
    yaw, pitch, hy, hp = off
    w = dict(w)
    moved = (np.abs(yaw) > 1e-9) | (np.abs(pitch) > 1e-9) | (np.abs(hy) > 1e-9) | (np.abs(hp) > 1e-9)
    if moved.any():
        y, z = decode(w, F, lim.look)
        keys = face.look_keys(np.clip(y+yaw-hy, -lim.eye_yaw, lim.eye_yaw),
                              np.clip(z+pitch-hp, -lim.eye_pitch, lim.eye_pitch), marks)
        for k, v in keys.items():
            w[k] = np.where(moved, np.clip(v, 0, 1), np.broadcast_to(w.get(k, 0.), (F,)))
    lid = LID*np.maximum(fx("伏せ"), 0)
    if lid.any():
        for k in ("eyeBlinkLeft", "eyeBlinkRight"):
            old = np.broadcast_to(w.get(k, 0.), (F,))
            w[k] = np.where(lid > 0, np.maximum(old, lid), old)
    rate = fx("まばたき")
    if rate.any():
        shut = np.broadcast_to(w.get("eyeBlinkLeft", 0.), (F,))
        if rate.max() > .05:
            times, x = [], .7/max(rate.max(), .2)
            while x < F/fx.fps-.25:
                f = round(x*fx.fps)
                if rate[f] > .05 and not quiet[max(0, f-3):f+6].any() and shut[max(0, f-6):f+8].max() < .3:
                    times.append(x)
                x += 3.6/max(rate[f], .2)
            more = face._blink_at(times, F, fx.fps)
            for k in ("eyeBlinkLeft", "eyeBlinkRight"):
                old = np.broadcast_to(w.get(k, 0.), (F,))
                w[k] = np.where(more > old, more, old)
        else:
            # 自然なまばたきを、指定した割合だけ間引く。
            edges = np.flatnonzero(np.diff(np.r_[0, (shut > .45).astype(int), 0]))
            keep, owed = np.ones(F), 0.
            for a, b in zip(edges[::2], edges[1::2]):
                owed -= rate[a]
                if owed >= .5 and shut[a:b].max() > .8:
                    keep[max(0, a-3):b+6] = 0
                    owed -= 1
            for k in ("eyeBlinkLeft", "eyeBlinkRight"):
                if k in w and not keep.all():
                    w[k] = np.where(keep > 0, w[k], np.minimum(w[k], lid))
    return w


def expression(w, fx, marks):
    """表情を足す。視線とまばたきはここでは変えない。閉じた目へ、細める・見開く動きを重ねない。"""
    if not fx.face:
        return w
    lim = strength(marks)
    w = dict(w)
    add = face.solve(fx.face, marks=marks)
    for k, v in add.items():
        side = "Left" if k.endswith("Left") else "Right"
        if k.startswith(("eyeLook", "eyeBlink")) and not (lim.happy_eye and k.startswith(lim.happy_eye)):
            continue
        if k.startswith(face.SQUEEZE):
            v = v*(1-np.clip(w.get("eyeBlink"+side, 0.), 0, 1))
        old = np.broadcast_to(w.get(k, 0.), (fx.F,))
        w[k] = np.where(v != 0, np.clip(old+v, 0, max(lim.top(k), old.max())), old)
    return w
