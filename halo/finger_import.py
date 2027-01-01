# Copyright (c) 2026 Lida
"""指の入った FBX から、指の曲がりだけを取り出して、体の動き（assets/motions/<名前>.json）に添える。外部の3Dソフトは使わない。

    python -m halo.finger_import 名前 動き.fbx 骨格.json        例 M034 M034_….fbx モーションデータ/骨格/bones.json
骨格.json は T字の休止（bones・rest_m・facing・up）。書き出すのは assets/motions/fingers/<名前>.json：
    {"fps", "frames", "source", "L": {"Index": [[根元, 第2, 第1, 開き], …コマ], …}, "R": …}      角度は度の10倍の整数。使えない手は書かない
曲がりは、休止でまっすぐな指からの角度なので、指の長さや太さの違う人物へそのまま使える。
動画から取った指は細かく震え、関節の範囲を越えることもあるので、ならしてから範囲へ収める。
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .core.geom import ROOT
from .move.tools import Z, log, unit

HERE = ROOT/"assets/motions/fingers"
JOINTS = {"Thumb": ("thumb_metacarpal", "thumb_proximal", "thumb_distal"), **{f: tuple(f"{f.lower()}_{k}" for k in ("proximal", "intermediate", "distal")) for f in ("Index", "Middle", "Ring", "Little")}}
SMOOTH_S = .07
STUCK = .03        # 範囲の外へ出た値がこれより多い手は、基準の姿勢が合っていないか、読み取りに失敗しているので使わない
SPAN = dict(finger=((-20, 85), (0, 105), (0, 75), (-14, 24)), thumb=((-25, 60), (-10, 65), (-15, 75), (-20, 40)))      # 根元・第2・第1・開き 度


def turn(M):
    """4×4 の列から、拡大と細かいゆがみを除いた向き"""
    U, _, V = np.linalg.svd(np.asarray(M)[..., :3, :3])
    return U@V


def read(path, bones):
    """→ (秒, {"L": {指: (コマ, 4)}, "R": …}, {"L": 範囲の外へ出た割合, …})"""
    from .rig_io.fbx_read import Fbx
    b = json.loads(Path(bones).read_text("utf8"))
    rest = b["rest_m"]
    rest = {n: np.asarray(m, float).reshape(4, 4) for n, m in (rest.items() if isinstance(rest, dict) else zip(b["bones"], rest))}
    v = Fbx(path)
    key = v.curves(v.stacks[0])
    t = max((c[0] for q in key.values() for c in q.values()), key=len)
    ids = {v.name[i]: i for i in v.bones}
    use = [n+"."+s for s in "LR" for n in ("hand", *[k for f in JOINTS.values() for k in f])]
    if lost := [n for n in use if n not in ids or n not in rest]:
        raise ValueError(f"{path}: 指の骨がありません {', '.join(lost[:4])}")
    W = {n: [] for n in use}
    for x in t:
        q = v.world(key, x)
        for n in use: W[n].append(q[ids[n]])
    W = {n: turn(q) for n, q in W.items()}
    out, over = {}, {}
    for s in "LR":
        far = []
        sg = 1 if s == "L" else -1
        out[s] = {}
        for f, J in JOINTS.items():
            row, up = [], "hand."+s
            for j, n in enumerate(J):
                n += "."+s
                P, C = turn(rest[up]), turn(rest[n])
                local = np.swapaxes(W[up], -1, -2)@W[n]
                D = P@local@(P.T@C).T@P.T                       # T字の座標での、親に対する回り
                e = b_frame(b, log(D))
                d = b_frame(b, unit(rest[(J[j+1]+"."+s) if j < 2 else n][:3, 3]-rest[n if j < 2 else J[1]+"."+s][:3, 3]))
                if f == "Thumb":
                    a = unit(np.array([-.35*sg, 0, -sg])); w = unit(np.cross(d, a))*sg
                else:
                    a = unit(np.cross(d, -Z)); w = -Z*sg*(1 if f == "Index" else -1)
                row.append(np.degrees(e@a))
                if j == 0: wide = np.degrees(e@w)
                up = n
            q = np.stack([*row, wide], 1)
            fps = 1/np.diff(t).mean()
            q = gaussian_filter1d(median_filter(q, (5, 1), mode="nearest"), SMOOTH_S*fps, axis=0, mode="nearest")
            lo, hi = np.array(SPAN["thumb" if f == "Thumb" else "finger"], float).T
            far.append((q < lo-3) | (q > hi+3))
            out[s][f] = np.clip(q, lo, hi)
        over[s] = float(np.mean(far))
    return t, out, over


def b_frame(b, x):
    """骨格.json の世界（facing・up）→ エンジンの座標（前 +X、左 +Y、上 +Z）"""
    ways = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
    key = lambda s: next(k for k in ways if k in str(s).upper().replace(" ", "")) if any(k in str(s).upper().replace(" ", "") for k in ways) else "+"+str(s).strip().upper()[-1]
    f, u = (np.array(ways[key(b[k])], float) for k in ("facing", "up"))
    return np.asarray(x)@np.stack([f, np.cross(u, f), u]).T


def write(name, path, bones):
    clip = json.loads((ROOT/f"assets/motions/{name}.json").read_text("utf8"))
    t, q, over = read(path, bones)
    use = [s for s in "LR" if over[s] <= STUCK]
    if not use:
        raise ValueError(f"{name}: 両手とも、関節の範囲を越える値が多く使えません（左 {over['L']:.0%}、右 {over['R']:.0%}）")
    n = clip["frames"]
    at = np.arange(n)/clip["fps"]
    if abs(t[-1]-at[-1]) > 2.5/clip["fps"]:
        raise ValueError(f"{name}: 長さが合いません（FBX {t[-1]:.2f}秒、素材 {at[-1]:.2f}秒）")
    pack = {s: {f: np.round(np.stack([np.interp(at, t-t[0], v[:, k]) for k in range(4)], 1)*10).astype(int).tolist() for f, v in q[s].items()} for s in use}
    HERE.mkdir(parents=True, exist_ok=True)
    f = HERE/f"{name}.json"
    f.write_text(json.dumps(dict(version=1, fps=clip["fps"], frames=n, source=Path(path).name, **pack), ensure_ascii=False, separators=(",", ":")), "utf8", newline="\n")
    return f, {s: q[s] for s in use}, over


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    if len(sys.argv) != 4: sys.exit(__doc__)
    try: f, q, over = write(*sys.argv[1:])
    except (ValueError, OSError) as e: sys.exit(str(e))
    print(f, f"{f.stat().st_size/1000:.0f}KB", {s: f"範囲の外 {v:.0%}" for s, v in over.items()})
    for s in q: print(s, {k: [f"{v[:, j].min():.0f}〜{v[:, j].max():.0f}" for j in range(4)] for k, v in q[s].items()})
