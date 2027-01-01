# Copyright (c) 2026 Lida
"""服の下の体を、体の線が見える絵（水着の立ち絵・回転動画）の輪郭と比べる（python -m halo bodyline <作品>）。

スカートや上着で隠れる所は、服の絵を見ても厚みが決まらない。手がかりが無いまま作ると、リダの腰は前後に 5cm 以上厚くなっていた。
真横と真後ろのコマの輪郭を、あご〜足の裏の長さで縮尺をそろえ、股の高さと、すねの前後の中心で位置をそろえて、高さごとの差を cm で出す。

  <作品>/design/body_line.json に、絵の場所と目印を書く
    {"file": "turn/swim_turn.mp4", "side": 120, "back": 204, "chin": 154, "sole": 695}
    side は体が左を向いた真横のコマ、back は真後ろのコマ（1枚絵なら "side": "絵.png"）。chin・sole は、あごと足の裏の画素の高さ
    同じ動画のコマどうしは、股の高さでそろえる。front（正面）・side2（反対の真横）も書くと、正面と真後ろの両方で股を確かめられる
    足の裏の画素でそろえない。真横と真後ろで足の裏の写る高さが違い、横の線を 2.3cm 高く読んだことがある
  --out 図.png で、絵に今の輪郭（赤）を重ねる
直すのは form.json の section（back_at・front_at・out_at）。丸みは、土台の厚みを合わせてから seat で足す"""
import json
from pathlib import Path
import numpy as np

HZ = np.arange(26., -61., -2.)      # 股からの高さ cm
SHIN = (HZ < -22) & (HZ > -59)
WARN = 1.0                            # 前・後ろの線が、これ以上ずれたら知らせる（cm）
WIDE = 2.0                            # 幅は、左右の合計なので 2 倍まで
TUCK = .3                             # 服の下の肌は、布を突き抜けないよう 3mm ほど内へ引っ込めてある（edit.py の tuck）。測るときは戻す
HIP = (HZ <= 12) & (HZ >= -8)


def _load(folder):
    p = Path(folder) / "design/body_line.json"
    return json.loads(p.read_text("utf8")) if p.is_file() else None


def frame(folder, q, k):
    """指定のコマの絵（BGR）"""
    import cv2
    at = Path(folder) / "design"
    if isinstance(q[k], str): a = cv2.imdecode(np.fromfile(at / q[k], np.uint8), 1) if (at / q[k]).is_file() else None
    else:
        v = cv2.VideoCapture(str(at / q["file"])); v.set(cv2.CAP_PROP_POS_FRAMES, int(q[k])); ok, a = v.read(); v.release(); a = a if ok else None
    if a is None: raise ValueError(f"body_line.json の {k} の絵を読めません（{q[k] if isinstance(q[k], str) else q['file'] + ' の ' + str(q[k]) + ' コマ目'}）")
    return a


def mask(a):
    """人物の範囲。無地の明るい背景から、いちばん大きい塊を取り、中を埋める"""
    import cv2
    g = (np.abs(a.astype(int) - np.median(a[:12, :12].reshape(-1, 3), 0)).max(2) > 7).astype(np.uint8); n, l, st, _ = cv2.connectedComponentsWithStats(g, 8)
    if n < 2: raise ValueError("体の輪郭が見つかりません（背景は無地にしてください）")
    q = 1 - (l == 1 + st[1:, 4].argmax()).astype(np.uint8); q = np.pad(q, 1, constant_values=1); f = np.zeros((q.shape[0] + 2, q.shape[1] + 2), np.uint8); cv2.floodFill(q, f, (0, 0), 2); return q[1:-1, 1:-1] != 2


def _runs(r): return np.flatnonzero(np.diff(np.r_[0, r.astype(int), 0])).reshape(-1, 2)


def art(folder, q, tall):
    """絵の輪郭（tall は、あご〜足の裏の長さ cm。今の体に合わせる）→ {前, 後ろ, 幅}（cm。前後は、すねの中心を 0 として前が正）と、重ねる図に使う位置"""
    K = tall / (q["sole"] - q["chin"]); S, B = (frame(folder, q, k) for k in ("side", "back")); m, n = mask(S), mask(B); y = np.flatnonzero(n.any(1)); h = y[-1] - y[0]; R = _runs(n[int(y[0] + .5 * h)]); c = n.shape[1] / 2; mid = int(np.mean(min(R, key=lambda r: abs(r.mean() - c))))
    cy = next((i for i in range(int(y[0] + .46 * h), int(y[0] + .75 * h)) if not n[i, mid - 1:mid + 2].any()), None)
    if cy is None: raise ValueError("真後ろの絵で、両ももの間のすき間（股の高さ）が見つかりません")
    video = not isinstance(q["side"], str) and not isinstance(q["back"], str); sy = cy if video else cy + np.flatnonzero(m.any(1))[-1] - y[-1]      # 同じ動画のコマは、足の裏でそろえない。向きによって、つま先とかかとで 2.5cm 変わる
    if video and "front" in q: from .bodyfit import _gap, _middle; f = mask(frame(folder, q, "front")); sy = cy + (_gap(f, int(round(_middle(f)))) - cy) / 2      # 真横の股の高さは、正面と真後ろの間
    pen = float(q.get("pen", .12)); F, W = [], []      # pen：輪郭線の外側の太さ cm
    for z in HZ:
        r = _runs(m[int(round(sy - z / K))]); F.append((-r[0][0] * K - pen, -r[-1][1] * K + pen)); r = [t for t in _runs(n[int(round(cy - z / K))]) if abs(t.mean() - mid) * K < (9 if z < 0 else 5) or t[0] <= mid <= t[1]]; W.append((r[-1][1] - r[0][0]) * K - 2 * pen if r else np.nan)
    F = np.array(F); o = F[SHIN].mean(); return dict(前=F[:, 0] - o, 後ろ=F[:, 1] - o, 幅=np.array(W)), dict(K=K, side=S, back=B, mid=mid, cy=cy, sy=sy, o=-o / K)


def body(b):
    """服の下の体の輪郭（休止の形、cm）。布に覆われて面を外した肌も、点は残っているので測れる。
    足の裏は床（高さ 0）とみなす。ヒールの靴をはくと足先が床より下へ曲がるので、いちばん低い点は使わない"""
    p, r = b.face, b.rig; V = p.V.astype(float) * 100; hid = np.ones(len(V), bool); hid[p.T.ravel()] = False; V[hid] += np.asarray(p.N, float)[hid] * TUCK if p.N is not None else 0; tall = float(np.asarray(b.landmarks["chin"])[2]) * 100; arm = np.zeros(len(V))
    for k, w in p.W.items():
        if k.startswith(("Shoulder", "UpperArm", "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")): arm += np.asarray(w)
    hip = r.H[r.i["UpperLeg.L"]] * 100; E = p.T[(arm[p.T] < .5).all(1)]; E = np.unique(np.sort(np.concatenate([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]), 1), axis=0); A, B = V[E[:, 0]], V[E[:, 1]]; V = V[arm < .5]; m = (np.abs(V[:, 1]) < .35) & (np.abs(V[:, 2] - hip[2] + 6) < 9); crotch = float(V[m, 2].min()); F, W = [], []
    d = V[:, 2] - crotch
    for z in HZ:      # 面が残っている所は切り口で、布に覆われて面を外した所は近くの点で測る
        h = crotch + z; k = (A[:, 2] - h) * (B[:, 2] - h) < 0; f = ((h - A[k, 2]) / (B[k, 2] - A[k, 2]))[:, None]; q = np.concatenate([A[k] + (B[k] - A[k]) * f, V[np.abs(d - z) < .4]])
        if len(q) < 12: raise ValueError(f"股から {z:+.0f}cm の高さに、体の点がありません")
        F.append((q[:, 0].max(), q[:, 0].min())); W.append(np.ptp(q[:, 1]))
    med = lambda x: np.median(np.stack([np.r_[x[:1], x[:-1]], x, np.r_[x[1:], x[-1:]]]), 0); F = np.stack([med(v) for v in np.array(F).T], 1); W = med(np.array(W)); o = F[SHIN].mean(); return dict(前=F[:, 0] - o, 後ろ=F[:, 1] - o, 幅=W), dict(crotch=crotch, o=o, tall=tall)


def rows(folder, b):
    """体つきの表（halo figure・自動の印）に足す行。値は、あご〜靴底を 100 とした割合"""
    q = _load(folder)
    if not q: return []
    n, e = body(b)
    try: a, _ = art(folder, q, e["tall"])
    except (ValueError, OSError) as x: print(f"体の線は比べていません：{x}"); return []      # 動画の無い端末でも、ほかの項目は調べる
    at = lambda d, z, f: float(f(d)[np.abs(HZ - z).argmin()]) / e["tall"] * 100; deep = lambda d: d["前"] - d["後ろ"]; o = []
    for t, z, f in (("腰の厚み", 8, deep), ("腰の幅", 4, lambda d: d["幅"]), ("ももの上の厚み", -8, deep)):
        x, y = at(n, z, f), at(a, z, f); o.append(dict(項目=t, 今=round(x, 2), 絵=[round(y, 2)], 差=round((x / y - 1) * 100, 1), 骨="Pelvis" if z > 0 else "UpperLeg.L", 直す所="section（back_at・front_at・out_at）"))
    return o


def picture(folder, q, b, out):
    import cv2
    n, e = body(b); _, w = art(folder, q, e["tall"]); K, Z = w["K"], 4; L = []
    for k in ("side", "back"):
        a = w[k]; cx, cy = (w["o"], w["sy"]) if k == "side" else (w["mid"], w["cy"]); x0, x1, y0, y1 = (int(v) for v in (cx - 22 / K, cx + 22 / K, cy - 30 / K, cy + 62 / K)); g = cv2.resize(a[max(y0, 0):y1, max(x0, 0):x1], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC); at = lambda x, z: [int(round((cx + x / K - max(x0, 0)) * Z)), int(round((cy - z / K - max(y0, 0)) * Z))]
        for v in ((-n["前"], -n["後ろ"]) if k == "side" else (n["幅"] / 2, -n["幅"] / 2)): cv2.polylines(g, [np.array([at(x, z) for x, z in zip(v, HZ)], np.int32)], False, (40, 40, 230), 3, cv2.LINE_AA)
        L.append(g)
    h = min(g.shape[0] for g in L); cv2.imencode(Path(out).suffix, np.concatenate([g[:h] for g in L], 1))[1].tofile(str(out))


def run(project, out=None):
    from . import notes as N
    folder = Path(project); folder = folder if folder.is_dir() else folder.parent; q = _load(folder)
    if not q: print("体の線が見える絵がありません。design/body_line.json に、絵の場所と目印を書いてください（halo/bodyline.py の先頭）"); return dict(ok=False)
    b = N.Scene(str(folder)).base; n, e = body(b); a, _ = art(folder, q, e["tall"]); bad = []; print(f"あご〜足の裏 {e['tall']:.1f} cm"); print("股から  前（絵・今・差）      後ろ（絵・今・差）    幅（絵・今・差）  cm。前は＋、後ろは−が出すぎ")
    for i, z in enumerate(HZ):
        d = [n[k][i] - a[k][i] for k in ("前", "後ろ", "幅")]; f = [abs(d[0]) > WARN, abs(d[1]) > WARN, abs(d[2]) > WIDE]
        if HIP[i]: bad += [f"{z:+.0f}cm の{k}" for k, t in zip(("前", "後ろ", "幅"), f) if t]
        print(f"{z:+5.0f} " + "  ".join(f"{a[k][i]:6.1f} {n[k][i]:6.1f} {x:+5.1f}{'*' if t else ' '}" for k, x, t in zip(("前", "後ろ", "幅"), d, f)))
    print("腰まわりで外れた所：" + ("・".join(bad) if bad else "なし"))
    if out: picture(folder, q, b, out); print(out)
    return dict(ok=not bad, 外れ=bad)
