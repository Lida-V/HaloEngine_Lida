# Copyright (c) 2026 Lida
"""体の線が見える絵（水着・レオタードの立ち絵や回転動画）へ、服の下の体の線を自動で合わせる。

  python -m halo bodyfit <作品>                 合わせた値と、前後の差・重ねた図を出す（作品は変えない）
  python -m halo bodyfit <作品> --write         <作品>/outline.json に書く。次の組み立てから、服もこの体に合わせて仕立てられる
  python -m halo bodyfit <作品> --only 胴       胴だけ・脚だけを合わせる
  python -m halo bodyfit <作品> --only 足       足先（甲・土踏まず・かかと・指・爪）を、裸足の写った動画へ合わせる（halo/footfit.py）
  python -m halo bodyfit <作品> --out フォルダ   図と値の置き場所（省くと work/bodyfit/<作品名>）

絵は <作品>/design/body_line.json に書く（halo/bodyline.py と同じファイル）
  {"file": "turn/swim_turn.mp4", "side": 120, "back": 204, "front": 36, "side2": 288, "chin": 154, "sole": 695}
  side は体が左を向いた真横、back は真後ろ。front（正面）と side2（反対の真横）は、書けば平均に入れる。1枚絵なら、番号の代わりにファイル名
  chin・sole は、あごの先と足の裏の画素の高さ。背景は無地、腕は体から離れていること

合わせ方
  縮尺はあご〜足の裏の長さ、高さは股、前後はすねの中心でそろえる。足の裏ではそろえない（動画では、つま先とかかとで 2.5cm 変わる）
  外・前・後ろの線は、胸の下から足首まで切らずに合わせる。お尻と ももの境目の折れ目が絵とずれていれば、線の量で埋めずに、折れ目ごと上下へずらす（fold）
  正面・真横・真後ろ・反対の真横が等間隔で並ぶ動画なら、その間の斜め4枚も読み、腰とお尻の斜めの丸みを合わせる。コマの本当の向きは、丸い ももと両脚のずれから測る
  服を着せる前の体（form.json のある作品）には、足の付け根の線（groin）も入れる。もう書いてある groin・seat（お尻の下側の丸みとふくらみ）・knee（曲げたひざ）・elbow（曲げたひじ）・foot（足先）はそのまま残す
  立ち方（骨の曲がり）は変えない。前後・左右のずれのうち 5mm を超える分だけを立ち方の違いとみなして残す
  ひざの皿の前は、作り込んだ丸みを残すため、絵へは3分の1だけ寄せる
  胴は股の上から胸のふくらみの下まで。胸は、ふくらみの形を bust（form.json）が決めるので、前の線の差を知らせるだけにする
  動かす量は両端で 0 にするので、表の端に段が残らない。1か所 40mm を超えるずれは、寸法（body.json）から直すように知らせる
曲げたときの食い込み・裏返りは `python -m halo bends <作品>` で見る。試験は tests/bodyfit_check.py"""
import copy, json
from pathlib import Path
import numpy as np
from .body import outline as O

LIDA = 137.                   # 幅や範囲を決めたときの体の、あごの高さ cm。ほかの体では比で伸び縮みさせる
POSE = .5                     # 立ち方の違いとみなす、前後・左右のずれの下限 cm。これより小さいずれは、体の形として合わせる
FLAT = .15                    # 脚の斜めの線が、輪切りを楕円とみた線より内へ入ってよい量 cm
CREASE = .35                  # これより浅い折れ目（後ろの線の曲がり方、1/cm）は、付け根の線と数えない
KNEE = .35                    # ひざの皿の前を、絵へ寄せる割合
ARMS = ("Shoulder", "UpperArm", "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
NAME = {"width": "幅（片側）", "front": "前", "back": "後ろ", "out": "外", "in": "内", "front_out": "斜め前", "back_out": "斜め後ろ"}
SLANT, R2 = ("front_out", "back_out"), .5 ** .5


def smooth(v, n=1):
    v = np.asarray(v, float)
    for _ in range(n): v = np.convolve(np.pad(v, 1, "edge"), [.25, .5, .25], "valid")
    return v


def fill(v):
    """読めなかった高さを、上下からつなぐ"""
    v = np.asarray(v, float); k = np.isfinite(v)
    if k.sum() < 4: raise ValueError("体の輪郭を読めた高さが少なすぎます。背景が無地か、腕が体から離れているかを見てください")
    return np.interp(np.arange(len(v)), np.flatnonzero(k), v[k])


def spike(v, most):
    """隣と most より大きく違う所（腕や手を拾った高さ）を外す"""
    v = np.asarray(v, float).copy(); m = np.array([np.nanmedian(v[max(0, i - 4):i + 5]) if np.isfinite(v[max(0, i - 4):i + 5]).any() else np.nan for i in range(len(v))]); v[np.abs(v - m) > most] = np.nan; return v


# ── 絵

def _gap(m, mid):
    """正面・真後ろの絵の、両ももの間のすき間が始まる行"""
    y = np.flatnonzero(m.any(1)); h = y[-1] - y[0]; c = next((i for i in range(int(y[0] + .46 * h), int(y[0] + .75 * h)) if not m[i, mid - 1:mid + 2].any()), None)
    if c is None: raise ValueError("両ももの間のすき間（股の高さ）が見つかりません。脚が離れた正面か真後ろの絵を使ってください")
    return c


def _middle(m):
    """正面・真後ろの絵の、体のまん中の列（両すねの間）"""
    from .bodyline import _runs
    y = np.flatnonzero(m.any(1)); h = y[-1] - y[0]; o = []
    for i in np.linspace(y[0] + .72 * h, y[0] + .9 * h, 12).astype(int):
        r = [x for x in _runs(m[i]) if np.ptp(x) > .02 * h]
        if len(r) == 2: o.append((r[0][1] + r[1][0]) / 2)
    if len(o) < 4: raise ValueError("両脚が離れて写っていません（正面・真後ろの絵で、ひざから下が2本に見えるようにしてください）")
    return float(np.median(o))


def _twist(a, m, rows, far, K, pen_px=60):
    """真横の絵で、手前と奥の脚の線がどれだけずれているか cm（rows の行ごと。奥の脚が前へ見えていれば正、後ろへ見えていれば負、読めなければ nan）。far は前が左なら 1、右なら -1"""
    from .bodyline import _runs
    n = int(2.8 / K); g = np.median(a[:8, :8].astype(float)); o = np.full(len(rows), np.nan)
    for i, y in enumerate(rows):
        if not 0 <= y < len(m) or not len(r := _runs(m[y])): continue
        r = max(r, key=np.ptp)
        for sg in (1, -1):      # 前の縁・後ろの縁から内へ、濃い線を2本探す
            left = far * sg > 0; e = int(r[0] if left else r[1] - 1); v = (g - a[y].astype(float).mean(1))[e:: 1 if left else -1][:n]; k = [j for j in range(1, len(v) - 1) if v[j] >= v[j - 1] and v[j] > v[j + 1] and v[j] > pen_px]
            if len(k) > 1 and v[k[0]:k[1]].min() < .8 * min(v[k[0]], v[k[1]]): o[i] = sg * (k[1] - k[0]) * K; break
    return o


def art(folder, q, tall, Z, have=None, now=None):
    """絵の線。Z は股からの高さ cm（大きい順）→ {胴: {width, front, back}, 脚: {out, in, front, back}}（cm。width は片側、前後はすねの中心から）と、図に使う位置"""
    import warnings
    from .bodyline import _runs, frame, mask
    K = tall / (q["sole"] - q["chin"]); pen = float(q.get("pen", .12)); s = tall / LIDA; two, leg, see, foot = [], [], {}, {}
    for k in ("back", "front"):
        if k not in q: continue
        a = frame(folder, q, k); m = mask(a); mid = _middle(m); c = _gap(m, int(round(mid))); w, l = [], []
        for z in Z:
            i = int(round(c - z / K)); r = _runs(m[i]) if 0 <= i < len(m) else np.zeros((0, 2)); near = [x for x in r if x[0] <= mid <= x[1]]; w.append((near[0][1] - near[0][0]) * K / 2 - pen if near and z > 0 else np.nan); r = sorted(sorted([x for x in r if (x[1] - x[0]) * K > 2 * s], key=lambda x: abs(x.mean() - mid))[:2], key=lambda x: x[0]); l.append([(mid - r[0][0]) * K - pen, (mid - r[0][1]) * K + pen, (r[1][1] - mid) * K - pen, (r[1][0] - mid) * K + pen] if z < 0 and len(r) == 2 else [np.nan] * 4)
        l = np.array(l); two.append(spike(w, 2.5 * s)); leg += [l[:, :2], l[:, 2:]]; see[k] = dict(a=a, x=mid, y=c); foot[k] = np.flatnonzero(m.any(1))[-1]
    fb, off = [], []; low = (Z < -40 * s) & (Z > -58 * s)
    def crotch(k, m, turn=.5):
        """向きの違う絵の、股の行。同じ動画なら足の裏ではそろえない（つま先とかかとで、向きによって 2.5cm 変わる）。別々の1枚絵は、足の裏でそろえる"""
        if isinstance(q[k], str) or isinstance(q["back"], str): return see["back"]["y"] + np.flatnonzero(m.any(1))[-1] - foot["back"]
        return see["back"]["y"] + (see["front"]["y"] - see["back"]["y"]) * turn if "front" in see else see["back"]["y"]
    for k, g in (("side", -1), ("side2", 1)):
        if k not in q: continue
        a = frame(folder, q, k); m = mask(a); c = crotch(k, m); o = []
        for z in Z:
            i = int(round(c - z / K)); r = _runs(m[i]) if 0 <= i < len(m) else []
            if not len(r): o.append([np.nan] * 2); continue
            r = max(r, key=np.ptp); r = sorted((g * r[0] * K, g * r[1] * K)); o.append([r[1] - pen, r[0] + pen])
        o = np.array(o); x = np.nanmean(o[low]); v = np.stack([spike(o[:, j] - x, 2.5 * s) for j in (0, 1)], 1); fb.append(v); see[k] = dict(a=a, x=g * x / K, y=c, turn=g)
        if have is not None:      # 真横から数度それたコマは、手前と奥の脚・お尻がずれて厚く見える。脚の間隔とずれから本当の向きを出し、体もその向きで測って比べる
            d = _twist(a, m, [int(round(c - z / K)) for z in Z], -g, K); y = np.nanmean(leg, 0).mean(1); i = np.isfinite(d) & (Z < -4 * s) & (Z > -52 * s) & (y > 2 * s); e = float(np.arcsin(np.clip(np.median(d[i] / (2 * y[i])), -.25, .25))) if i.sum() > 12 else 0.; r = np.pi / 2 - e if g < 0 else 1.5 * np.pi + e; w_ = have(Z, r); w_ = np.stack([-w_[:, 0], -w_[:, 1]], 1) if g < 0 else np.stack([w_[:, 1], w_[:, 0]], 1); w_ = w_ - np.nanmean(w_[low]); off.append(v - w_); see[k]["yaw"] = r
    with np.errstate(all="ignore"):
        with warnings.catch_warnings(): warnings.simplefilter("ignore", RuntimeWarning); w = np.nanmean(two, 0); f = np.nanmean(fb, 0); l = np.nanmean(leg, 0); f = f if have is None else np.stack([now["胴"]["front"], now["胴"]["back"]], 1) + np.nanmean(off, 0)
    out = np.where(Z > 0, w, l[:, 0]); near = np.clip(1.6 - np.abs(Z) / (6 * s), 0, 1); on = lambda v: _fit(v, np.ones(len(Z), bool), 5) * (1 - near) + _fit(v, np.ones(len(Z), bool), 1) * near      # お尻と ももの境目は急に折れるので、そこだけ弱くならす
    out, f, back = on(out), on(f[:, 0]), on(f[:, 1]); same = lambda: dict(front=f.copy(), back=back.copy()); L = dict(胴=dict(width=out, **same()), 脚=dict(out=out.copy(), **same(), **{"in": _fit(l[:, 1], Z < -1.5 * s, 5)}))
    if have is not None:
        got = {n: [] for n in SLANT}; thigh = (Z < -12 * s) & (Z > -36 * s)
        for k, turn in slants(q):
            a = frame(folder, q, k); m = mask(a); c = crotch(k, m, (1 + np.cos(turn)) / 2); E = [_runs(m[i]) if 0 <= (i := int(round(c - z / K))) < len(m) else np.zeros((0, 2)) for z in Z]; E = [np.array([x for x in r if (x[1] - x[0]) * K > 2 * s]).reshape(-1, 2) for r in E]; x = np.nanmean([(r.min() + r.max()) / 2 for r, d in zip(E, low) if d and len(r)])
            def read(x, line, most):      # 線 line にいちばん近い縁。腕が重なる高さは、most より離れるので読まない
                o = np.full((len(Z), 2), np.nan)
                for n, r in enumerate(E):
                    for j, g in ((0, 1), (1, -1)):
                        v = (r[:, j] - x) * K + g * pen
                        if len(v) and np.abs(v - line[n, j]).min() < most * s: o[n, j] = v[np.abs(v - line[n, j]).argmin()]
                return o
            # 動画の回る速さは一定でないので、コマの本当の向きと中心を、丸い ももで測る（楕円から外れる分は、今の体の ももと同じとみる）
            own = have(Z, turn) - oval(now["脚"], turn)
            for most in (4., 2.5, 1.5):
                best = None
                for d in np.radians(np.arange(-20, 20.1, 1.)):
                    g = oval(L["脚"], turn + d) + own; v = (read(x, g, most) - g)[thigh]; v = v[np.isfinite(v).all(1)]
                    if len(v) > 8 and (best is None or np.std(v) < best[0]): best = float(np.std(v)), turn + d, float(v.mean())
                if best is None: break
                x += best[2] / K
            if best is None or best[0] > .5 * s: continue
            r = best[1]; line = have(Z, r); v = np.abs(read(x, line, 2.5)) - np.abs(line); names = SLANT[int(np.sin(r) < 0)], SLANT[int(np.sin(r) > 0)]; see[k] = dict(a=a, x=x, y=c, turn=r, line=line)
            for j, n in enumerate(names): got[n].append(v[:, j])
        for n in SLANT if got["back_out"] else ():
            with warnings.catch_warnings(): warnings.simplefilter("ignore", RuntimeWarning); d = np.nanmean(got[n], 0)
            for x in L.values(): x[n] = on(spike(d, 1.2 * s))      # ここでは「今の体との差」。fit で今の線を足す
    return L, dict(K=K, see=see)


def oval(leg, turn):
    """脚の輪切りを楕円とみて、向き turn（正面から）の絵に写る左右の縁 → (高さ, [左, 右]) cm。すねの中心が 0"""
    x, y = -np.sin(turn), np.cos(turn); a, c = (leg["front"] - leg["back"]) / 2, (leg["front"] + leg["back"]) / 2; o, i = leg["out"], leg["in"]; r = (o + i) / 2 * abs(y) + np.sqrt((a * x) ** 2 + ((o - i) / 2 * y) ** 2); return np.stack([c * x - r, c * x + r], 1)


def slants(q):
    """斜め45度のコマ [(名前, 正面からの向き)]。正面・真横・真後ろ・反対の真横が同じ間隔で並ぶ動画なら、その間のコマを使う"""
    if not all(isinstance(q.get(k), int) and not isinstance(q[k], bool) for k in ("front", "side", "back")): return []
    a, c = q["side"] - q["front"], q["back"] - q["side"]
    if abs(a) < 8 or abs(a - c) > .06 * abs(a): return []
    o = []
    for i in range(4 if "side2" in q else 2): k = f"slant{i}"; q[k] = int(round(q["front"] + (i + .5) * a)); o.append((k, np.radians(45 + 90 * i)))
    return [x for x in o if q[x[0]] >= 0]


def _fit(v, k, n):
    o = np.full(len(v), np.nan); o[k] = smooth(fill(np.asarray(v)[k]), n); return o


# ── 体

def _shin(x):
    if np.isfinite(x).mean() < .5: raise ValueError("すねの肌の面がありません（靴や服の下の肌を外した素体です）。肌が全部そろった素体で使ってください")
    return float(np.nanmean(x))


def _between(e, hip, s, deep):
    """股の近くで、体のまん中（左右の境）をまたぐ辺"""
    return e[(np.abs(e[:, :, 2] - hip[2] + .06 * s) < .09 * s).all(1) & (e[:, 0, 1] * e[:, 1, 1] <= 0) & (np.abs(e[:, :, 0] - hip[0]) < deep * s).all(1)]


class Body:
    """体の線を測る。figure（体つきの比率）は組み立ての最後に当たるので、当てた後の線で測る"""
    def __init__(s, b, figure=None):
        s.b = b; p = b.face; s.fig = {k: v for k, v in (figure or {}).items() if k not in ("tone", "legline")}; arm = O.weight(p, ARMS); s.trunk = O.edges(p, arm < .5); s.leg = O.edges(p, (sum((np.asarray(w, float) for n, w in p.W.items() if n.endswith(".L") and n.startswith(("UpperLeg", "LowerLeg", "Foot")) or n == "Pelvis"), np.zeros(len(p.V))) > .3) & (p.V[:, 1] > -5e-4)); n = s.light(); s.tall = float(np.asarray(n.landmarks["chin"])[2]) * 100; s.s = s.tall / LIDA; V = n.face.V; hip = n.rig.H[n.rig.i["UpperLeg.L"]]; e = _between(V[s.trunk], hip, s.s, 1.)
        if not len(e): e = np.concatenate([np.zeros((0, 2, 3))] + [_between(c.V.astype(float)[O.edges(c, np.ones(len(c.V), bool))], hip, s.s, .04) for c in O.around(b)])      # 下着の下の肌が無い素体は、下着で測る（脚の間だけ。スカートの前後は見ない）
        m = np.abs(e[:, 0, 1]) / np.maximum(np.abs(e[:, 0, 1]) + np.abs(e[:, 1, 1]), 1e-12)
        if not len(e): raise ValueError("体の股の高さを測れません（左右のまん中で面がつながった体で使ってください）")
        s.shin = None; s.crotch = float((e[:, 0, 2] + (e[:, 1, 2] - e[:, 0, 2]) * m).min()) * 100; s.knee = float(n.rig.H[n.rig.i["LowerLeg.L"]][2]) * 100; s.hand = float(n.rig.H[n.rig.i["UpperArm.L"]][2]) * 100

    def light(s, q=None):
        """肌の休止の形だけの写し。q の線と、体つきの比率を当てる"""
        b = copy.copy(s.b); p = copy.copy(s.b.face); p.V = s.b.face.V.astype(float).copy(); p.keys = {}; p.nkeys = {} if getattr(p, "nkeys", None) is not None else None; p.N = None; b.parts = {p.name: p}; b.rig = copy.deepcopy(s.b.rig); b.landmarks = {k: np.array(v, float) for k, v in s.b.landmarks.items()}
        if q: O.push(b, q)
        if s.fig:
            from .body import figure
            figure.apply(b, dict(s.fig))
        return b

    def edge(s, Z, turn, q=None, V=None):
        """向き turn（正面から）の絵に写る左右の縁 → (高さ, [左, 右]) cm。すねの中心が 0"""
        V = s.light(q).face.V if V is None else V; U = np.stack([V[:, 1] * np.cos(turn) - V[:, 0] * np.sin(turn), V[:, 1], V[:, 2]], 1); r = O.cuts(U, s.trunk, (s.crotch + Z) / 100) * 100; return r[:, [3, 2]] + s.shin * np.sin(turn)

    def lines(s, Z, q=None):
        """→ {胴, 脚}。Z は股からの高さ cm。art と同じ形"""
        V = s.light(q).face.V; h = (s.crotch + Z) / 100; t, l = O.cuts(V, s.trunk, h) * 100, O.cuts(V, s.leg, h) * 100; low = (Z < -40 * s.s) & (Z > -58 * s.s)
        if s.shin is None: s.shin = _shin(l[low][:, 2:])      # 前後の基準は、最初に測ったすねの中心のまま動かさない。脚を合わせるたびに測り直すと、胴まで前後へずれる
        out, f, k = (t[:, 0] - t[:, 1]) / 2, t[:, 2] - s.shin, t[:, 3] - s.shin; e = (s.edge(Z, np.pi / 4, V=V) + s.edge(Z, 3 * np.pi / 4, V=V)) / 2; fo, bo = -e[:, 0], e[:, 1]      # 45度の縁
        return dict(胴=dict(width=out, front=f, back=k, front_out=fo, back_out=bo), 脚=dict(out=out.copy(), front=f.copy(), back=k.copy(), front_out=fo, back_out=bo, **{"in": l[:, 1]}))


def ledges(v, Z, least=.12, span=8.):
    """線の棚・段：同じ向きに進む線の傾きが、span cm の中で一度ゆるんで、またきつくなる所 → [(高さ, 傾きの戻り)]。絵の線にも同じ高さにある物は、体の丸みなので数えない（fit）"""
    v = smooth(fill(v), 1); d = np.diff(v) / np.diff(Z); z = (Z[1:] + Z[:-1]) / 2; k = [i for i in range(1, len(d) - 1) if (d[i] - d[i - 1]) * (d[i + 1] - d[i]) < 0]; o = []
    for a, c, e in zip(k, k[1:], k[2:]):
        r = min(abs(d[c] - d[a]), abs(d[e] - d[c]))
        if r > least and abs(z[e] - z[a]) < 2 * span and d[a] * d[e] > 0 and abs(d[c]) < min(abs(d[a]), abs(d[e])): o.append((float(z[c]), float(r)))
    return o


# ── 合わせる

def _stance(want, have, pair, k, slow, s, line=None, mix=0.):
    """立ち方の違い（2本の線のまん中のずれ）を、手本の側から引く。want を書き換える。line の高さではまっすぐな傾きだけを立ち方とみなし、mix で脚の側（ゆっくりした変化）とつなぐ"""
    a, c = pair; d = (have[a] + have[c] - want[a] - want[c]) / 2; i = np.flatnonzero(k & np.isfinite(d))
    if len(i) < 4: return np.zeros(len(d))
    f = np.zeros(len(d)); f[i] = slow(d[i])
    if line is not None and line.sum() > 3: z = np.arange(len(d)); f = f * (1 - mix) + np.polyval(np.polyfit(z[line], d[line], 1), z) * mix
    f = smooth(np.sign(f) * np.maximum(np.abs(f) - POSE * s, 0), 3); want[a], want[c] = want[a] + f, want[c] + f; return f      # 小さな差まで立ち方とみなすと、片側だけ足りない厚み（お尻など）を、前後へ半分ずつ分けてしまう


def _drop(body, back, Z):
    """お尻と ももの境目の折れ目が、絵ではどれだけ下にあるか → {"at", "down"}。体に折れ目が無い・絵とほぼ同じなら None"""
    s = body.s; z = np.arange(9., -12.1, -.25) * s; me = body.edge(z, np.pi / 2)[:, 1] * -1; ink = np.interp(-z, -Z, back); bend = lambda v: -np.gradient(np.gradient(smooth(v, 8), z), z); a, c = bend(ink), bend(me); k = np.abs(z) < 5.5 * s; i = int(np.argmax(np.where(k, c, -9)))
    if c[i] * s < CREASE: return None
    cost = lambda d: float(((a - np.interp(-z - d, -z, c))[k] ** 2).mean()); D = np.arange(-2.5, 2.51, .1) * s; e = [cost(d) for d in D]; d = float(D[int(np.argmin(e))])
    return dict(at=round(body.crotch + float(z[i]), 1), down=round(d * 10, 1)) if abs(d) > .25 * s and min(e) < .75 * cost(0.) else None


def fit(body, folder, q, only=("胴", "脚"), rounds=5, say=print):
    """→ {"outline": 値, "前": 線, "後": 線, "絵": 線, "Z": 高さ, ...}"""
    s = body.s; Z = np.arange(np.floor(34 * s), np.ceil(-62 * s) - .5, -1.); q = dict(q); now = body.lines(Z); want, see = art(folder, q, body.tall, Z, body.edge, now); [x.__setitem__(n, x[n] + now["胴"][n]) for x in want.values() for n in SLANT if n in x]; raw = copy.deepcopy(want); cr = body.crotch; first_now = now; drop = _drop(body, want["胴"]["back"], Z) if len(only) == 2 else None; now = body.lines(Z, {"fold": drop}) if drop else now
    # 胴の上の端：胸のふくらみが始まる所の下か、わきの下
    f = smooth(fill(now["胴"]["front"]), 2); slope = np.gradient(f, Z); up = np.flatnonzero((Z > 14 * s) & (slope > .28)); top = min([body.hand - cr - 12 * s] + ([float(Z[up].min()) - 1.5 * s] if len(up) else [])); k = (Z > 1 * s) & (Z < top); wide = 5 * s
    ramp = lambda a, c: np.clip((Z - a) / (c - a), 0, 1) if a < c else np.clip((a - Z) / (a - c), 0, 1); ease = lambda t: t * t * (3 - 2 * t); both = len(only) == 2; join = ease(ramp(-3 * s, 3 * s)); wt = ease(ramp(top, top - wide)) * (join if both else ease(ramp(1 * s, 1 * s + wide))); wl = ease(ramp(-61 * s, -53 * s)) * (1 - join if both else ease(ramp(0., -6 * s))); have = {p: list(x) for p, x in want.items()}; win = {("胴", n): wt for n in have["胴"]} | {("脚", n): wl for n in have["脚"]} | {("脚", "in"): ease(ramp(-61 * s, -53 * s)) * ease(ramp(0., -6 * s))} | {("脚", n): wl * ease(ramp(-8 * s, 0.)) for n in SLANT if n in have["脚"]}      # 外・前・後ろは、境目で胴の表と脚の表へ分けて受け渡す（足すと 1）。斜めは腰から付け根まで。ももから下は丸いので、前・後ろ・外・内だけで形が決まる（斜めだけ動かすと角ができる）
    han = np.hanning(int(29 * s) | 1)[1:-1]; han /= han.sum(); slow = lambda d: np.convolve(np.pad(d, len(han) // 2, "edge"), han, "valid"); T, L = want["胴"], want["脚"]; slip = dict(前後=_stance(T, now["胴"], ("front", "back"), Z < top, slow, s, k, ease(ramp(2 * s, 12 * s))), 脚の開き=_stance(L, now["脚"], ("out", "in"), Z < -1.5 * s, slow, s)); L["front"], L["back"] = T["front"].copy(), T["back"].copy(); f = np.where(Z < 0, L["out"], T["width"]); f = f + (smooth(f, 3) - f) * np.clip(2 - np.abs(Z) / (2 * s), 0, 1); g = f - T["width"]; T["width"], L["out"] = f, f.copy(); stance = {n: float(np.abs(v).mean()) for n, v in slip.items()}
    for n, x in zip(SLANT, (1, -1)):
        if n in T:
            T[n] = T[n] + (slip["前後"] * x + g) * R2; low = Z < 3 * s; i = np.interp(-Z, -Z[Z < -2 * s], L["in"][Z < -2 * s]); a, c, d, o = (T["front"] - T["back"]) / 2, (T["front"] + T["back"]) / 2, (T["width"] - i) / 2, (T["width"] + i) / 2; ring = (o + x * c) * R2 + np.sqrt((a * a + d * d) / 2)
            v = np.where(low, np.maximum(T[n], ring - (FLAT + np.clip(Z / s + 2, 0, 5) ** 2 * .12) * s), T[n]); T[n] = v + (smooth(v, 2) - v) * np.clip(2 - np.abs(Z) / (4 * s), 0, 1); L[n] = T[n].copy()      # ももの輪切りは丸い。楕円より内へ削ると、角ばってとがる
    full = want
    # 目標は、両端で今の線へなめらかに戻す。ひざの皿は骨の形なので、前の線は絵へ KNEE の割合だけ寄せて、作り込んだ丸みを残す
    knee = np.clip(1 - np.abs(cr + Z - body.knee) / (10 * s), 0, 1); part = {(p, n): win[p, n] * (1 - (1 - KNEE) * ease(knee) if (p, n) == ("脚", "front") else 1) for p in want for n in want[p]}; same = {("胴", "width"): ("脚", "out"), ("胴", "front"): ("脚", "front"), ("胴", "back"): ("脚", "back"), **{("胴", n): ("脚", n) for n in SLANT}}; same |= {v: k for k, v in same.items()}; pull = {k: v + part[same[k]] if both and k in same else v for k, v in part.items()}; want = {p: {n: now[p][n] + (v - now[p][n]) * pull[p, n] for n, v in x.items()} for p, x in want.items()}
    sign = {"width": 1, "front": 1, "back": -1, "out": 1, "in": -1, "front_out": 1, "back_out": 1}; A = {p: {n: np.zeros(len(Z)) for n in want[p]} for p in only}; got = now; S = {(p, n): np.zeros(len(Z)) for p in only for n in A[p]}; first = {(p, n): np.nan_to_num(want[p][n] - now[p][n]) * 10 for p in only for n in A[p]};      # 斜めは、効かない所で量だけが増え続けないようにする
    calm = np.clip(np.abs(Z) / (4 * s) - 1, 0, 1); seam = (Z > -8 * s) & (Z < 8 * s)
    def table(p):
        i = np.flatnonzero(np.max([win[p, n] for n in A[p]], 0) > 0)[::-1]; z = cr + Z[i]; lo, hi = z[0] - 1, z[-1] + 1; return dict(z=[round(float(x), 2) for x in np.r_[lo, z, hi]], **{n: [0.] + [round(float(x), 1) for x in A[p][n][i]] + [0.] for n in A[p]})
    pack = lambda: {**({"fold": drop} if drop else {}), **{{"胴": "torso", "脚": "legs"}[p]: table(p) for p in only}}
    for r in range(rounds):
        for p in only:
            for n in A[p]: e = np.nan_to_num((want[p][n] - got[p][n]) * sign[n] * 10) * (pull[p, n] > 0); S[p, n] = S[p, n] + .85 * e; top_ = np.minimum(O.MOST, (3 * np.abs(first[p, n]) + 4 if p == "胴" else 1.2 * np.abs(first[p, n]) + 1)) if n in SLANT else O.MOST; S[p, n] = np.clip(smooth(S[p, n], 1) * calm + S[p, n] * (1 - calm), -top_, top_); A[p][n] = S[p, n] * win[p, n] / np.maximum(win[p, n] + (win[same[p, n]] if both and (p, n) in same else 0) , 1e-9) if both and (p, n) in same else S[p, n] * (win[p, n] > 0)
        got = body.lines(Z, pack())
    for e in see["see"].values():
        if "line" in e: e["after"] = body.edge(Z, e["turn"], pack())
    err = lambda x, p, n, k=None: (x[p][n] - full[p][n])[(pull[p, n] > .95) & (((Z > 0) if p == "胴" else (Z <= 0)) if k is None else k)] * 10
    rep = {p: {n: [round(float(f(np.abs(err(x, p, n)))), 1) for x in (first_now, got) for f in (np.nanmean, np.nanmax)] for n in A[p]} for p in only}; edge = {n: [round(float(f(np.abs(err(x, "胴", n, seam)))), 1) for x in (first_now, got) for f in (np.nanmean, np.nanmax)] for n in A["胴"]} if both else {}; big = [f"{p}の{NAME[n]}" for p in only for n in A[p] if np.abs(A[p][n]).max() > O.MOST - .5]
    bust = (Z > top) & (Z < body.hand - cr - 6 * s); d = (now["胴"]["front"] - raw["胴"]["front"])[bust] * 10; j = int(np.nanargmax(np.abs(d))) if bust.any() and np.isfinite(d).any() else None
    return dict(outline={**pack(), **({"raised": True} if "脚" in only else {})}, 前=first_now, 後=got, 折れ目=drop, 絵=want, 絵のまま=raw, Z=Z, 差=rep, 境目=edge, 上の端=cr + top, 立ち方=stance, 大きすぎ=big, 見る=see, 段={x: {n: [(round(cr + z, 1), round(r, 2)) for z, r in ledges(y["胴"][n][k], Z[k]) if not any(abs(z - c) < 4 * s for c, _ in ledges(raw["胴"][n][k], Z[k], .08))] for n in ("width", "front", "back")} for x, y in (("前", first_now), ("後", got))}, 胸=None if j is None else (round(cr + float(Z[bust][j]), 1), round(float(d[j]), 1)))


# ── 図と命令

def picture(r, out):
    """絵に、今の線（赤）と合わせた後の線（青）を重ねる"""
    import cv2
    K, see, Z = r["見る"]["K"], r["見る"]["see"], r["Z"]; S = 4; L = []; hi, lo = Z.max() + 2, Z.min() - 1
    for k in ("back", "front", "slant1", "slant2", "side", "side2"):
        if k not in see: continue
        e = see[k]; a, cx, cy, flat = e["a"], e["x"], e["y"], k in ("back", "front"); w = 24 * (hi - lo) / 96; x0, x1, y0, y1 = (int(v) for v in (cx - w / K, cx + w / K, cy - hi / K, cy - lo / K)); x0, y0 = max(x0, 0), max(y0, 0); g = cv2.resize(a[y0:y1, x0:x1], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); at = lambda x, z: [int(round((cx + x / K - x0) * S)), int(round((cy - z / K - y0) * S))]
        for v, c in ((r["前"], (40, 40, 230)), (r["後"], (205, 120, 0))):
            if flat: M = [(s * v["胴"]["width"], Z > -99) for s in (1, -1)] + [(s * v["脚"]["in"], Z < -1) for s in (1, -1)]
            elif "line" in e: M = [(x, Z > -99) for x in (e["line"] if v is r["前"] else e["after"]).T]
            else: M = [(e["turn"] * v["胴"][n], Z > -99) for n in ("front", "back")]
            for x, i in M: i = i & np.isfinite(x); i.any() and cv2.polylines(g, [np.array([at(a_, z) for a_, z in zip(x[i], Z[i])], np.int32)], False, c, 3, cv2.LINE_AA)
        L.append(g)
    h, w = (min(g.shape[i] for g in L) for i in (0, 1)); L = [g[:h, (g.shape[1] - w) // 2:][:, :w] for g in L]; n = 3 if len(L) > 4 else len(L); L += [np.full_like(L[0], 255)] * (-len(L) % n); cv2.imencode(Path(out).suffix, np.concatenate([np.concatenate(L[i:i + n], 1) for i in range(0, len(L), n)]))[1].tofile(str(out))


def report(r, say=print):
    say("絵との差 mm（今 → 合わせた後。両端のつなぎと、ひざの皿の前は除く）")
    for p, d in r["差"].items():
        for n, (a, c, e, f) in d.items(): say(f"  {p}の{NAME[n]:<6} 平均 {a:4.1f} → {e:4.1f}　最大 {c:4.1f} → {f:4.1f}")
    if r["境目"]:
        say("お尻と ももの境目（股の上下 8cm）")
        for n, (a, c, e, f) in r["境目"].items(): say(f"  {NAME[n]:<6} 平均 {a:4.1f} → {e:4.1f}　最大 {c:4.1f} → {f:4.1f}")
    if r["折れ目"]: say(f"お尻と ももの折れ目：絵の方が {abs(r['折れ目']['down']):.0f}mm {'低い' if r['折れ目']['down'] > 0 else '高い'}ので、形ごとずらします（今 高さ{r['折れ目']['at']}cm）")
    for t, k in (("今の体の段", "前"), ("合わせた後の段", "後")):
        x = [f"{NAME[n]}の線 高さ{z}cm" for n, v in r["段"][k].items() for z, _ in v]; say(f"{t}：{'・'.join(x) if x else 'なし'}")
    if (b := r["胸"]) and abs(b[1]) > 5: say(f"胸：高さ{b[0]}cm で、前の線が絵より {abs(b[1]):.0f}mm {'前' if b[1] > 0 else '後ろ'}。ここは合わせていません（形は form.json の bust で決めます）")
    if max(r["立ち方"].values()) > .1: say("立ち方（骨の並び）の違いは残しています：平均 " + "・".join(f"{k} {v * 10:.0f}mm" for k, v in r["立ち方"].items()) + "。重ねた図で、線が太さを保ったまま左右にずれて見える分です")
    if r["大きすぎ"]: say(f"動かす量が {O.MOST:.0f}mm の上限に届きました：{'・'.join(r['大きすぎ'])}。先に body.json の寸法で大きさを合わせてください")


def person_before_clothes(folder):
    """服を着せる前の体と、体つきの比率。outline.json は当てない（今の値へ重ねず、いつも元の体から合わせる）"""
    from . import person, spec
    folder = Path(folder); d = folder / "project.json"; c = spec.normalize(json.loads(d.read_text("utf8")))["character"]; f = folder / "form.json"; fig = next((x["figure"] for x in json.loads(f.read_text("utf8")) if "figure" in x), None) if f.exists() else None; 
    try: b, _ = person.build(c, folder, shade=True, upto="かかと")
    except ValueError as e:      # form.json も models も無い作品（組み込みの服）には「かかと」の段が無い。服を外した体で測る
        if "人物の段" not in str(e): raise
        b, _ = person.build({**c, "outfit": {**c["outfit"], "type": "none", "socks": "none"}, "hair": {**c["hair"], "style": "none"}}, folder, shade=True, upto="面")
    return b, fig


def run(project, out=None, write=False, only=None):
    from . import bodyline
    folder = Path(project); folder = folder if folder.is_dir() else folder.parent; q = bodyline._load(folder)
    if only and "足" in only:
        from . import footfit
        rest = [k for k in only if k != "足"]; r = run(project, out, write, rest) if rest else None
        return footfit.run(project, out, write, None if write or not rest else json.loads(Path(r["outline"]).read_text("utf8"))) if not rest or r["ok"] else r
    if not q: print("体の線が見える絵がありません。design/body_line.json に、絵の場所と目印を書いてください（halo/bodyfit.py の先頭）"); return dict(ok=False)
    b, fig = person_before_clothes(folder); r = fit(Body(b, fig), folder, q, tuple(only) if only else ("胴", "脚")); report(r); out = Path(out or Path("work/bodyfit") / folder.resolve().name); out.mkdir(parents=True, exist_ok=True); had = O.load(folder); keep = (had or {}).get("groin") or ({"depth": 4} if "脚" in (only or ("脚",)) and (folder / "form.json").exists() else None); v = dict(r["outline"], **({"groin": keep} if keep else {}), **{k: had[k] for k in ("seat", "knee", "elbow", "foot", "rings", "crease", "straddle", "steady", "raised") if k in (had or {})}, note=f"halo bodyfit が {q.get('file', q['side'])} の線から作った値"); O.validate(v); picture(r, out / "重ねた図.png"); p = (folder if write else out) / O.FILE; text = json.dumps(v, ensure_ascii=False, separators=(", ", ": ")).replace(', "', ',\n  "')
    if write and p.exists(): (out / "前の_outline.json").write_text(p.read_text("utf8"), "utf8")
    p.write_text(text + "\n", "utf8"); print(f"{p}{'（作品に書きました。消せば元の体に戻ります）' if write else '（作品は変えていません。--write で作品に書きます）'}\n{out / '重ねた図.png'}　赤＝今　青＝合わせた後")
    if write: print("服を着せた姿と、曲げたときの崩れ（python -m halo bends）を見てください")
    return dict(ok=True, 差=r["差"], outline=str(p))


def register(p):
    p.add_argument("project"); p.add_argument("--write", action="store_true", help="作品の outline.json に書く"); p.add_argument("--only", nargs="+", choices=("胴", "脚", "足"), help="合わせる所（省くと胴と脚。足先は、裸足の写った動画があるときに 足 と書く）"); p.add_argument("--out", help="図と値の置き場所（省くと work/bodyfit/<作品名>）")


def command(a): return run(a.project, a.out, a.write, a.only)
