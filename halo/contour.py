# Copyright (c) 2026 Lida
"""体の輪郭のずれを、部位と高さごとに mm で出す。色分けの絵（parts）と3Dの同じ部位を、同じカメラで横に切って左右の端を比べる。

    python -m halo contour projects/<名前> [--sheet body8]        表と図（parts/輪郭.png。赤＝設定画、青＝3D）

部位は <シート>.json の "regions" に書く：{"脚": {"color": ["#ffff00"], "bones": ["UpperLeg", "LowerLeg"], "z": [.12, .62], "views": [0, 2, 4], "split": true}}。
  color 色分けの絵の色／bones 3Dの肌のうち、この骨に付く所／parts 3Dの部品名の先頭／split 左右の脚のように、画面の中心で分けて比べる
色だけの図では、体型のずれが服の模様に紛れる。体を直す前と後に必ず見る。直すのは広い範囲で同じ向きにずれている所から（1段だけのずれは、絵の布や線が重なった所のことがある）。"""
import numpy as np


def _hex(c): return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def solid(d, bones, parts):
    """3Dの部位の三角（世界座標、立ち姿） (n,3,3)"""
    V, T, I = d.shot.V, d.shot.T, d.shot.id; o = 0; pick = np.zeros(len(V), bool)
    for n, p in d.parts:
        if bones and n == "Face.Skin": w = sum((x for a, x in p.W.items() if a.startswith(tuple(bones))), np.zeros(len(p.V))); pick[o:o + len(p.V)] = w > .5
        if parts and str(n).startswith(tuple(parts)): pick[o:o + len(p.V)] = True
        o += len(p.V)
    return V[T[pick[T].all(1)]]


def cut(P, r, u, z):
    """三角の束を高さ z で切った、横の位置の範囲の列 [(左, 右)...]（重なりはまとめる）"""
    X, Z = P @ r, P @ u; q = (Z.min(1) <= z) & (Z.max(1) > z); X, Z = X[q], Z[q]; S = []
    for a, b in ((0, 1), (1, 2), (2, 0)): c = (Z[:, a] <= z) != (Z[:, b] <= z); t = np.where(c, (z - Z[:, a]) / np.where(c, Z[:, b] - Z[:, a], 1), np.nan); S.append(X[:, a] + (X[:, b] - X[:, a]) * t)
    if not len(X): return []
    S = np.array(S); lo, hi = np.nanmin(S, 0), np.nanmax(S, 0); i = np.argsort(lo); out = [[lo[i[0]], hi[i[0]]]]
    for a, b in zip(lo[i], hi[i]):
        if a > out[-1][1] + .002: out.append([a, b])
        else: out[-1][1] = max(out[-1][1], b)
    return [q for q in out if q[1] - q[0] > .008]


def compare(d, sheet="body8", step=.03, only=None):
    """[{部位, 向き, 側, 高さcm, 設定画cm(左右), 今cm(左右), 左mm, 右mm}]。mm は 3D − 設定画（画面の右が＋）"""
    from . import maps
    import cv2
    q = d.cams(sheet); img = maps.load(d.sheets[sheet].with_suffix(".png"), "parts"); n = q["cols"]; w = img.shape[1] / n; h = img.shape[0] / -(-len(q["cams"]) // n); out = []
    for name, g in q.get("regions", {}).items():
        if only and name not in only: continue
        P = None
        for i in g["views"]:
            _, c = d.panel(sheet, i); P = solid(d, g.get("bones"), g.get("parts")) if P is None else P; a = img[int(i // n * h):int(i // n * h + h), int(i % n * w):int(i % n * w + w)].astype(float); mm = c["h"] / len(a); m = np.zeros(a.shape[:2], bool)
            for k in g["color"]: m |= np.abs(a - _hex(k)).max(2) < 60
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); X0, Z0 = c["o"] @ c["r"], c["o"] @ c["u"]
            for z in np.arange(g["z"][0], g["z"][1] + 1e-6, step):
                y = int(round((Z0 - z) / mm + len(a) / 2)); x = np.flatnonzero(m[y]) if 0 <= y < len(a) else []
                if not len(x): continue
                A = [(s[0], s[-1] + 1) for s in np.split(x, np.flatnonzero(np.diff(x) > 3) + 1) if len(s) * mm > .012]; A = [((u - a.shape[1] / 2) * mm + X0, (v - a.shape[1] / 2) * mm + X0) for u, v in A]; B = cut(P, c["r"], c["u"], z)
                if not A or not B: continue
                for sd in ((-1, 1) if g.get("split") else (0,)):
                    f = lambda L: [s for s in L if sd == 0 or (s[0] + s[1]) * sd > 0]; e = lambda L: (min(s[0] for s in L), max(s[1] for s in L))
                    if f(A) and f(B): s, t = e(f(A)), e(f(B)); out.append(dict(部位=name, 向き=round(q["cams"][i]["yaw"]), 側={-1: "画面左", 1: "画面右", 0: ""}[sd], 高さ=round(z * 100, 1), 設定画=[round(float(v) * 100, 1) for v in s], 今=[round(float(v) * 100, 1) for v in t], 左mm=round((t[0] - s[0]) * 1000), 右mm=round((t[1] - s[1]) * 1000), _=(i, z, s, t)))
    return out


def pin(d, sheet="body8", region="足首"):
    """絵の左右の位置を、足首で合わせて固定する（シートの json の cams に x を書く）。外形の重なりで合わせると、服や髪を足すたびに真横の位置が前後へ動き、体の前後のずれが見えなくなる"""
    import json
    f = d.sheets[sheet]; q = json.loads(f.read_text("utf8")); [c.pop("x", None) for c in q["cams"]]; G = {}
    for r in compare(d, sheet, .01, [region]): G.setdefault(r["_"][0], []).append(np.mean(r["_"][3]) - np.mean(r["_"][2]))
    for i, v in G.items(): c = d.panel(sheet, i)[1]; q["cams"][i]["x"] = round(float(c["o"] @ c["r"] + np.median(v)), 4)
    f.write_text(json.dumps(q, ensure_ascii=False), "utf8"); d.pic.clear(); d.memo = {}; return {round(q["cams"][i]["yaw"]): (q["cams"][i]["x"], round(float(np.ptp(v)) * 1000)) for i, v in G.items()}


def figure(d, rows, sheet="body8", size=(420, 760)):
    """設定画の上に、設定画の端（赤）と3Dの端（青）を重ねた図"""
    import cv2
    F = []
    for i in sorted({r["_"][0] for r in rows}):
        im = (d.art(sheet, i, size) * .45 + 255 * .55).astype(np.uint8); a, c = d.panel(sheet, i); mm = c["h"] / size[1]; X0, Z0 = c["o"] @ c["r"], c["o"] @ c["u"]; p = lambda x, z: (int(round((x - X0) / mm + size[0] / 2)), int(round((Z0 - z) / mm + size[1] / 2)))
        for r in rows:
            j, z, s, t = r["_"]
            for x, y in (zip(s, t) if j == i else ()): cv2.line(im, p(x, z), p(y, z), (240, 150, 30), 1, cv2.LINE_AA); cv2.circle(im, p(x, z), 2, (225, 40, 70), -1, cv2.LINE_AA); cv2.circle(im, p(y, z), 2, (40, 90, 235), -1, cv2.LINE_AA)
        F.append(im)
    return np.concatenate(F, 1)


def summary(rows):
    """部位・向き・側ごとの、左右の端のずれと幅の差（mm、中央値）"""
    G = {}; [G.setdefault((r["部位"], r["向き"], r["側"]), []).append((r["左mm"], r["右mm"])) for r in rows]; return [dict(部位=a, 向き=b, 側=c, 左mm=int(np.median([x for x, _ in v])), 右mm=int(np.median([y for _, y in v])), 幅mm=int(np.median([y - x for x, y in v])), 最大mm=int(max(max(abs(x), abs(y)) for x, y in v))) for (a, b, c), v in G.items()]


def run(project, sheet="body8"):
    from PIL import Image
    from .edit import Desk
    d = Desk(project); rows = compare(d, sheet); f = d.folder / "parts" / "輪郭.png"; f.parent.mkdir(exist_ok=True); Image.fromarray(figure(d, rows, sheet)).save(f); return dict(図=str(f), まとめ=summary(rows), 表=[{k: v for k, v in r.items() if k != "_"} for r in rows])
