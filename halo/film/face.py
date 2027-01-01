# Copyright (c) 2026 Lida
"""表情・まばたき・視線・口。spec.EXPR の名前と時刻から、素体の ARKit 項目の値（コマごと）を作る。"""
import numpy as np
from pathlib import Path
from ..core.geom import ss
from ..face import tongue
from . import speech
from .camera import shot_frames, smooth
from .effects import hits
from . import dims as M
from .dims import strength
from .view import angles
# どの顔でも同じ：表情の組み立て。値は、顔ごとの強さ（dims.Limits）を掛ける前の割合（0〜1）
LR = lambda n, v: {n + "Left": v, n + "Right": v}
TABLE = {
    "smile": {**LR("mouthSmile", 1.45 / 1.5), **LR("cheekSquint", .4), **LR("eyeSquint", .2), "browInnerUp": .15},
    "joy": {**LR("mouthSmile", 1.), **LR("eyeBlink", 1.), "jawOpen": .80, "browInnerUp": .35, **LR("browOuterUp", .25)},
    "angry": {**LR("browDown", 1.), **LR("browOuterUp", .15), **LR("eyeLidAngry", .8), **LR("eyeSquint", .2), "mouthGrit": 1., **LR("noseSneer", .3)},
    "sad": {"browInnerUp": 1., **LR("mouthFrown", .55), **LR("eyeLidSad", .8), "mouthShrugLower": .25},
    "surprised": {"browInnerUp": .9, **LR("browOuterUp", 1.), **LR("eyeWide", 1.), "jawOpen": 1., "mouthFunnel": .62, "mouthClose": .12, **LR("mouthLowerDown", .3)},
    "shy": {"cheekBlush": 1., "browInnerUp": .75, **LR("mouthSmile", .5 / 1.5), **LR("eyeLidSad", .45), **LR("eyeLookDown", .45)},
    "blink": LR("eyeBlink", 1.), "wink_l": {"cheekBlush": .51, "eyeBlinkLeft": 1., "mouthSmileLeft": 1.3 / 1.5, "mouthSmileRight": .6, "browOuterUpRight": .3}, "wink_r": {"cheekBlush": .51, "eyeBlinkRight": 1., "mouthSmileRight": 1.3 / 1.5, "mouthSmileLeft": .6, "browOuterUpLeft": .3},
    "a": {"jawOpen": 1., **LR("mouthLowerDown", .4), **LR("mouthUpperUp", .25), **LR("mouthStretch", .45)}, "i": {**LR("mouthStretch", .55), "jawOpen": .16, **LR("mouthSmile", .1), **LR("mouthLowerDown", .3)}, "u": {"mouthPucker": .9, "jawOpen": .40, "mouthClose": .52},
    "e": {"jawOpen": .46, **LR("mouthStretch", .45), **LR("mouthLowerDown", .35), **LR("mouthUpperUp", .12)}, "o": {"jawOpen": 1., "mouthFunnel": .62, "mouthClose": .12, **LR("mouthLowerDown", .3)},
    "tehe": {**LR("mouthSmile", .55), "tongueOut": .75, "tongueDown": .5, "tongueNarrow": .1, "browInnerUp": .5, "cheekBlush": .5}, "beh": {"tongueOut": .85, "tongueDown": .9, **LR("browDown", .35), **LR("eyeSquint", .35)}, "n": {"jawOpen": .05, **LR("mouthPress", .1)}}
NOGRIT = {"angry": {**LR("browDown", 1.), **LR("browOuterUp", .15), **LR("mouthFrown", .30), **LR("eyeLidAngry", .8), **LR("eyeSquint", .2), **LR("mouthUpperUp", .90), **LR("mouthLowerDown", 1.), **LR("mouthStretch", .5), **LR("noseSneer", .3)}}      # 食いしばる口（mouthGrit）を持たない素体の怒り
DRAWN = {      # tehe てへぺろ、beh べー（舌の動きは face/tongue.py）
    "tehe": {**LR("mouthSmile", .42), **LR("mouthStretch", .45), **LR("mouthUpperUp", .7), "tongueOut": .75, "tongueDown": .5, "tongueNarrow": .1, "browInnerUp": .5, "cheekBlush": .5},
    "beh": {"tongueOut": .85, "tongueDown": .9, **LR("mouthUpperUp", .5), **LR("browDown", .35), **LR("eyeSquint", .35)},      # 絵の口（dims.Limits.drawn）の組み合わせ。上唇を上げて、まん中が上へふくらんだ口にし、薄い歯の帯をのぞかせる。1 を超える値は、上唇を標準の動きより大きく上げる
    "joy": {**LR("mouthSmile", 1.), **LR("eyeBlink", 1.), "jawOpen": .50, **LR("mouthUpperUp", 1.3), **LR("mouthLowerDown", .2), "browInnerUp": .35, **LR("browOuterUp", .25)},
    "a": {"jawOpen": .75, **LR("mouthLowerDown", .4), **LR("mouthUpperUp", 1.6), **LR("mouthStretch", .35)},
    "sad": {"browInnerUp": 1., **LR("mouthFrown", .75), **LR("eyeLidSad", .8), "mouthShrugLower": .25},
    "wink_l": {"cheekBlush": .51, "eyeBlinkLeft": .5, "eyeBlinkSmileLeft": .5, "mouthSmileLeft": .30, "mouthSmileRight": .20, **LR("mouthStretch", .8), "browInnerUp": .9, **LR("browOuterUp", .7)},
    "wink_r": {"cheekBlush": .51, "eyeBlinkRight": .5, "eyeBlinkSmileRight": .5, "mouthSmileRight": .30, "mouthSmileLeft": .20, **LR("mouthStretch", .8), "browInnerUp": .9, **LR("browOuterUp", .7)},
    "i": {**LR("mouthStretch", .55), "jawOpen": .07, **LR("mouthSmile", .1), **LR("mouthLowerDown", .25), **LR("mouthUpperUp", 1.)},
    "e": {"jawOpen": .38, **LR("mouthStretch", .45), **LR("mouthLowerDown", .35), **LR("mouthUpperUp", 1.)}}
PLAIN = {      # 新しい目と口の動き（dims.Limits.mood）を持たない素体の組み合わせ
    "joy": {**LR("mouthSmile", 1.), **LR("eyeBlink", 1.), "jawOpen": .45, "browInnerUp": .35, **LR("browOuterUp", .25)},
    "angry": {**LR("browDown", 1.), **LR("mouthFrown", .65), **LR("eyeSquint", .4), **LR("mouthPress", .25), **LR("noseSneer", .3)},
    "sad": {"browInnerUp": 1., **LR("mouthFrown", .8), **LR("eyeBlink", .22), "mouthShrugLower": .25},
    "surprised": {"browInnerUp": .9, **LR("browOuterUp", 1.), **LR("eyeWide", 1.), "jawOpen": .68, "mouthFunnel": .35},
    "shy": {"browInnerUp": .75, **LR("mouthSmile", .7 / 1.5), **LR("eyeBlink", .2), **LR("eyeLookDown", .45), "mouthPucker": .05},
    "a": {"jawOpen": .85, **LR("mouthLowerDown", .15)}, "e": {"jawOpen": .38, **LR("mouthStretch", .4), **LR("mouthLowerDown", .2)}, "u": {"mouthPucker": .75, "jawOpen": .13}, "o": {"jawOpen": .80, "mouthFunnel": .65}}
VOWELS = "aiueon"
SIDES = ("Left", "Right"); SQUEEZE = ("eyeSquint", "eyeWide", "cheekSquint", "eyeLidAngry", "eyeLidSad"); BITE = ("mouthUpperUp", "mouthLowerDown", "mouthStretch", "mouthGrit"); CORNER = ("mouthSmile", "mouthFrown", "mouthDimple", "mouthStretch", "mouthPress")


def solve(mix, look=None, marks=None):
    """{"smile": .5, "a": .8} → {"mouthSmileLeft": …}。数でも (F,) でもよい。look は {項目: 値}（視線）、marks: 素体か film.marks(素体)、film.limits()（顔ごとの強さ）。
    ぶつかる項目は合計が 1 を超えないように抑える"""
    lim = strength(marks); top, happy = lim.top, lim.happy_eye; r = {}; table = (TABLE if lim.mood else TABLE | PLAIN) | ({} if lim.grit or not lim.mood else NOGRIT) | (DRAWN if lim.drawn else {}); over = {"mouthUpperUp"} if lim.drawn else set()
    bite = 1 - np.clip(1.4 * sum(np.clip(np.asarray(w, float), 0, 1) * table[n].get("jawOpen", 0.) for n, w in mix.items() if n in table), 0, 1)      # 怒りの、歯を食いしばって唇を開く量。話して口が開くほど減らす（母音の口の形をそのまま使う）
    for n, w in mix.items():
        if n not in TABLE: raise ValueError(f"表情 {n!r} はありません。使えるのは {', '.join(TABLE)}")
        w = np.clip(np.asarray(w, float), 0, 1)
        for k, v in table[n].items(): k = k.replace("eyeBlink", happy) if happy and n in ("joy", "wink_l", "wink_r") and not any(x.startswith(happy) for x in table[n]) else k; v = v * top(k); r[k] = np.maximum(r.get(k, 0.), v * w) if k.startswith("eyeBlink") else r.get(k, 0.) + v * w * (bite if n == "angry" and k.startswith(BITE) else 1.)
    for k, v in (look or {}).items(): r[k] = r.get(k, 0.) + np.asarray(v, float)
    r = {k: np.clip(v, 0, top(k) * (1.8 if k.startswith(tuple(over)) and over else 1.)) for k, v in r.items()}; g = lambda k: r.get(k, 0.); part = lambda k: g(k) / max(top(k), 1e-9)   # part: 強さを掛ける前の割合。ほかの項目を抑える量はこれで決める
    def cap(keys, m=1.):
        t = sum(part(k) for k in keys); f = np.where(t > m, m / np.maximum(t, 1e-9), 1.)
        for k in keys:
            if k in r: r[k] = r[k] * f
    pucker = np.clip(part("mouthPucker"), 0, 1); talk = np.clip(part("mouthPucker") + part("mouthFunnel"), 0, 1); jaw = np.clip(part("jawOpen") * 1.4, 0, 1)
    for s in ("Left", "Right"):
        if happy and "eyeBlink" + s in r: r["eyeBlink" + s] = np.minimum(r["eyeBlink" + s], np.maximum(1 - part(happy + s), 0) * max(top("eyeBlink" + s), 1e-9))   # 笑って閉じた目と、まばたきは、合わせて 1 まで（混ぜると、弧のゆるい閉じ目になる）
        shut = np.clip(part("eyeBlink" + s) + (part(happy + s) if happy else 0.), 0, 1)
        for k in SQUEEZE:   # 閉じた目と、細める・見開くは同時に効かせない
            if k + s in r: r[k + s] = r[k + s] * (1 - shut)
        if "mouthPress" + s in r: r["mouthPress" + s] = r["mouthPress" + s] * (1 - jaw) * (1 - talk * lim.mood)
        for k in ("mouthSmile", "mouthStretch", "mouthFrown"):   # すぼめる口と、横に引く口
            if k + s in r: r[k + s] = r[k + s] * (1 - (np.clip(1.1 * pucker + .6 * part("mouthFunnel"), 0, 1) if lim.mood else .6 * talk))
        if "mouthSmile" + s in r and "mouthFrown" + s in r: a, b = g("mouthSmile" + s), g("mouthFrown" + s); r["mouthSmile" + s], r["mouthFrown" + s] = np.maximum(a - b, 0), np.maximum(b - a, 0)
        if lim.mood and "mouthStretch" + s in r: r["mouthStretch" + s] = r["mouthStretch" + s] * (1 - np.clip(part("mouthSmile" + s) + part("mouthFrown" + s), 0, 1))      # 笑い・への字の口角を優先する（口の形の「横へ引く」と取り合うと、話すたびに口角が跳ねる）
        cap([k + s for k in SQUEEZE]); cap([k + s for k in CORNER]); cap([f"eyeLook{k}{s}" for k in ("In", "Out")]); cap([f"eyeLook{k}{s}" for k in ("Up", "Down")])   # 左右と上下は別の向きなので、別々に抑える
    cap(["mouthPucker", "mouthFunnel"])
    if lim.mood and "jawOpen" in r and "mouthPucker" in r: r["jawOpen"] = np.minimum(r["jawOpen"], 1 - .65 * pucker)      # すぼめた口は、大きくは開かない
    if "mouthClose" in r: r["mouthClose"] = r["mouthClose"] * np.minimum(1., .55 / np.maximum(g("jawOpen"), 1e-6))      # 大きく開いた口を、すぼめる動きが閉じすぎない
    if lim.drawn:      # 口角を下げる・すぼめる口では、上唇を大きく上げない（まん中だけがとがった、テントの形になる）
        for s in SIDES:
            if "mouthUpperUp" + s in r: r["mouthUpperUp" + s] = r["mouthUpperUp" + s] * (1 - np.clip(1.5 * part("mouthFrown" + s) + 1.2 * (part("mouthFunnel") + part("mouthPucker")), 0, .92))
    if "jawOpen" in r: r["jawOpen"] = r["jawOpen"] * (1 - .4 * part("mouthFunnel")); r["AFXF_Seal"] = r["jawOpen"] * g("mouthClose")
    return tongue.weights(r)


def _curve(shots, fr, T, fps):
    """表情のキー → {名前: (F,)}。キーの時刻から over 秒で変わり、次のキーまで保つ。書かれていないカットは前のカットのまま"""
    names = [k for k in TABLE if k != "n"]; X = np.zeros((len(T), len(names))); now = np.zeros(len(names)); f = np.arange(len(T))
    for s, (a, n) in zip(shots, fr):
        m = (f >= a) & (f < a + n); t = np.clip(T[m] - a / fps, 0, n / fps); v = np.repeat(now[None], len(t), 0)
        for q, e in enumerate(sorted(s.get("expression") or [], key=lambda e: e.get("t", 0))):
            to = np.array([float(e.get(k, 0)) for k in names]); t0, d = float(e.get("t", 0)), float(e.get("over", .28))
            w = np.ones(len(t)) if t0 <= 0 and q == 0 else ss(t0, t0 + max(d, 1e-3), t); v = v * (1 - w[:, None]) + to * w[:, None]; now = to
        X[m] = v
    return {k: X[:, i] for i, k in enumerate(names) if X[:, i].any()}


def blinks(n, fps, seed=1, every=3.6):
    """自然なまばたき (n,)。間隔はばらつき、ときどき 2 回続ける"""
    r = np.random.default_rng(seed); t = r.uniform(.8, 2.4); C = []
    while t < n / fps: C.append(t); C += [t + r.uniform(.24, .32)] if r.random() < .16 else []; t = C[-1] + float(np.clip(r.lognormal(np.log(every), .42), 1.1, 9))
    return _blink_at(C, n, fps)


def _blink_at(C, n, fps):
    f = np.arange(n) / fps; v = np.zeros(n)
    for c in C: c = round(c * fps) / fps; v = np.maximum(v, np.where(f <= c, ss(c - .10, c - .01, f), 1 - ss(c + .03, c + .22, f)))   # 閉じるのは速く、開くのはゆっくり
    return v


def mouth(events, n, fps):
    """[(始まり, 終わり, 形, 強さ, 唇を閉じるか)] → {母音: (n,)}。前後の音とつながり、唇の音の直前は1コマ閉じる"""
    q = 8; m = n * q; X = np.zeros((m, len(VOWELS))); shut = np.ones(n); hz = fps * q
    for a, b, v, p, lip in events:
        if v in VOWELS: X[max(0, int(a * hz)):max(0, int(np.ceil(b * hz))), VOWELS.index(v)] = p
        if lip:
            c = int(round(a * fps))
            if 0 <= c < n: shut[c] = .06; shut[max(c - 1, 0)] = min(shut[max(c - 1, 0)], .55)
    X = smooth(X, .034 * hz).reshape(n, q, -1)[:, q // 2] * shut[:, None]; return {v: X[:, i] for i, v in enumerate(VOWELS) if X[:, i].max() > .01}


def says(shots, fps, folder="."):
    """カットの say → 口の動きの列（通しの秒）。say は かなの文字列、または {"kana", "t", "seconds", "wav"}（列でもよい）"""
    E = []
    for s, (a, n) in zip(shots, shot_frames(shots, fps)):
        say = s.get("say"); say = [] if not say else say if isinstance(say, list) else [say]
        for q in say:
            q = dict(kana=q) if isinstance(q, str) else q; t = a / fps + float(q.get("t", .15)); kana = q.get("kana")
            e = speech.from_wav(Path(folder) / q["wav"], kana, t) if q.get("wav") else speech.from_kana(kana, t, q.get("seconds")); E += [x for x in e if x[0] < (a + n) / fps]
    return E


def _follow(target, starts, fps, w, delay=0.):
    """なめらかに追う（行き過ぎない2次のばね）。カットの頭では追いついた所から始める"""
    d = int(round(delay * fps)); y = np.empty(len(target)); sub = 8; h = 1 / fps / sub; v = 0.
    for i in range(len(target)):
        if i in starts: y[i] = target[i]; v = 0.; s0 = i; continue
        x, g = y[i - 1], target[max(s0, i - d)]
        for _ in range(sub): v += h * (w * w * (g - x) - 2 * w * v); x += h * v
        y[i] = x
    return y


def gaze(shots, fps, rig, D, P, root, cams, seed=1, marks=None):
    """視線。目が先に、少し遅れて頭が追う。カットの look_at_camera（true か 0〜1）、look（[{"t", "yaw", "pitch"} か {"t", "at": [x,y,z] か "camera"}]）を見る。
    → {"eye_yaw","eye_pitch","head_yaw","head_pitch"} 度 (F,)。頭のぶんは turn_head() か、動きの担当へ渡す。marks: 素体か film.marks(素体)（目の位置と、目だけで動かす範囲）"""
    m = M.of(marks); lim = strength(m); EYE_YAW, EYE_PITCH = lim.eye_yaw, lim.eye_pitch; eyes = m.eyes if m else M.OLD_EYES
    fr = shot_frames(shots, fps); F = fr[-1][0] + fr[-1][1]; root = np.broadcast_to(root, (F, 4, 4)); Y, X, W = np.zeros(F), np.zeros(F), np.zeros(F); E = np.full((F, 3), np.nan); D, P = D[:, :F], P[:, :F]; r = np.random.default_rng(seed)
    for s, c, (a, n) in zip(shots, cams, fr):
        look = s.get("look"); k = s.get("look_at_camera", 0); look = sorted(look, key=lambda q: q.get("t", 0)) if look else [dict(t=0, at="camera", weight=float(k))] if k else []
        for q in look:
            i = a + int(round(float(q.get("t", 0)) * fps)); j = a + n
            if i >= j: continue
            at = q.get("at")
            if at is None or at == "front": Y[i:j], X[i:j], W[i:j], E[i:j] = float(q.get("yaw", 0)), float(q.get("pitch", 0)), 1., np.nan; continue
            e = c.eye[i - a:] if at == "camera" else np.broadcast_to(np.asarray(at, float), (j - i, 3)); y, p = angles(rig, D[:, i:j], P[:, i:j], root[i:j], e, eyes); Y[i:j], X[i:j], W[i:j] = y, p, float(q.get("weight", 1.)) * (1 - ss(75, 110, np.abs(y))); E[i:j] = e[:j - i]   # 真後ろへは振り向かない
        if not look:   # 指定が無いときの、小さな目の泳ぎ
            t = 0.
            while t < n / fps: d = r.uniform(.7, 2.2); i = slice(a + int(t * fps), min(a + n, a + int((t + d) * fps) + 1)); Y[i], X[i], W[i] = r.normal(0, 1.6), r.normal(0, .9), 1.; t += d
    Y, X = Y * W, X * W; st = {a for a, _ in fr}; share = lambda v, m: np.sign(v) * np.maximum(np.abs(v) * .5, np.abs(v) - m); hy = _follow(np.clip(share(Y, EYE_YAW * .75), -65, 65), st, fps, 8., .08); hp = _follow(np.clip(share(X, EYE_PITCH * .75), -32, 28), st, fps, 8., .08)
    m = np.isfinite(E[:, 0])
    if m.any():   # 頭を回すと目の位置も動くので、回したあとの目から測り直す
        D2, P2 = turn_head(rig, D, P, hy, hp); y, p = angles(rig, D2, P2, root, np.where(m[:, None], E, 0.), eyes); Y, X = np.where(m, (y + hy) * W, Y), np.where(m, (p + hp) * W, X)
    fy, fp = _follow(Y, st, fps, 45.), _follow(X, st, fps, 45.); return dict(eye_yaw=np.clip(fy - hy, -EYE_YAW, EYE_YAW), eye_pitch=np.clip(fp - hp, -EYE_PITCH, EYE_PITCH), head_yaw=hy, head_pitch=hp)


def look_keys(yaw, pitch, marks=None):
    """目の角度 → 視線の項目。yaw は本人の左、pitch は上が正。marks: 素体か film.marks(素体)（項目が 1 のときの角度）"""
    A = strength(marks).look; p = lambda v: np.maximum(v, 0); return {"eyeLookOutLeft": p(yaw) / A["Out"], "eyeLookInRight": p(yaw) / A["In"], "eyeLookInLeft": p(-yaw) / A["In"], "eyeLookOutRight": p(-yaw) / A["Out"], **{f"eyeLookUp{s}": p(pitch) / A["Up"] for s in ("Left", "Right")}, **{f"eyeLookDown{s}": p(-pitch) / A["Down"] for s in ("Left", "Right")}}


def turn_head(rig, D, P, yaw, pitch, neck=.4):
    """首と頭を、今の向きから yaw（左）・pitch（上）度まわす → 新しい (D, P)。首が neck の割合を受け持つ"""
    D, P = D.copy(), P.copy()
    def rot(y, p): y, p = np.radians(y), np.radians(p); c, s, a, b, z = np.cos(y), np.sin(y), np.cos(p), np.sin(p), 0 * y; return np.stack([np.stack([c * a, -s, -c * b], -1), np.stack([s * a, c, -s * b], -1), np.stack([b, z, a], -1)], -2)
    want = D[rig.i["Head"]] @ rot(yaw, pitch)
    for n, new in (("Neck", D[rig.i["Neck"]] @ rot(yaw * neck, pitch * neck)), ("Head", want)):
        i = rig.i[n]; Q = np.einsum("fij,fkj->fik", new, D[i]); own = {i}
        for b in range(len(rig.names)):
            if rig.p[b] in own: own.add(b)
        c = P[i].copy()
        for b in own: P[b] = c + np.einsum("fij,fj->fi", Q, P[b] - c); D[b] = Q @ D[b]
    return D, P


def face_weights(shots, fps, look=None, seed=1, folder=".", blink=True, marks=None):
    """movie.shots → {項目: (F,)}。look は gaze() の結果。眉は少し先に、口は少し遅れて動く。marks は solve() と同じ（顔ごとの強さ）"""
    marks = strength(marks); fr = shot_frames(shots, fps); F = fr[-1][0] + fr[-1][1]; T = np.arange(F) / fps; ev = says(shots, fps, folder); talk = mouth(ev, F, fps) if ev else {}
    A = [_curve(shots, fr, T + d, fps) for d in (.045, 0., -.03)]; bl = np.zeros(F)
    if blink:
        bl = blinks(F, fps, seed)
        if look is not None:   # 視線が大きく動くときは、まばたきを挟む
            v = np.abs(np.diff(look["eye_yaw"] + look["head_yaw"], prepend=look["eye_yaw"][0] + look["head_yaw"][0])) * fps; st = {a for a, _ in fr}; hit = [i for i in np.flatnonzero(v > 140) if not any(abs(i - a) <= 2 for a in st)]; C = []
            for i in hit: C += [i / fps] if not C or i / fps - C[-1] > .8 else []
            bl = np.maximum(bl, _blink_at(C, F, fps))
        for s, (a, n) in zip(shots, fr):   # 衝撃の前後では目を閉じない
            for t0, _ in hits(s): i = a + int(t0 * fps); bl[max(a, i - int(.4 * fps)):min(a + n, i + int(.5 * fps))] = 0
        for a, _ in fr[1:]: bl[max(a - 1, 0):a + max(2, fps // 8)] = 0   # 切り替わりの瞬間に閉じた目を見せない
    lk = look_keys(look["eye_yaw"], look["eye_pitch"], marks) if look is not None else None; tg = tongue.track(shots, fr, fps); lk = (lk or {}) | tg if tg else lk; R = []
    speak = np.clip(sum(talk.values()), 0, 1) if talk else np.zeros(F)
    for m in A:
        m = {k: v.copy() for k, v in m.items()}
        for k in VOWELS:
            if k in talk: m[k] = np.maximum(m.get(k, 0.), talk[k])
        m["blink"] = np.maximum(m.get("blink", 0.), bl); R.append(solve(m, lk, marks))
    out = {}
    for k in sorted(set().union(*R)): out[k] = np.broadcast_to(np.asarray(R[0 if k.startswith("brow") else 1 if k.startswith("eye") else 2].get(k, 0.), float), (F,)).copy()
    if talk:   # 話している間は、表情が持つ口の開きを弱めて、母音の動きを読めるようにする
        base = solve({k: v for k, v in A[2].items() if k not in VOWELS}, marks=marks).get("jawOpen")
        if base is not None: out["jawOpen"] = np.clip(out["jawOpen"] - .75 * base * speak, 0, marks.top("jawOpen"))
    return {k: v for k, v in out.items() if np.abs(v).max() > 1e-4}


def apply(part, w, V=None):
    """部品の表情つきの点。w は {項目: 値}（1コマぶん）"""
    V = part.V.copy() if V is None else V
    for k, d in part.keys.items():
        x = float(w.get(k, 0.))
        if abs(x) > 1e-4: V += x * d
    return V


def frame_of(weights, f): return {k: float(v[f]) for k, v in weights.items()}
