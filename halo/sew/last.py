# Copyright (c) 2026 Lida
"""靴型：靴を縫うときに使う足の形。素足を作り直しても、決まった靴の形が変わらないようにする。

  python -m halo.sew.last <作品>                      いまの素足（ヒールの角度に上げた形）を <作品>/靴型.npz へ残す
  python -m halo.sew.last <作品> --from 別の作品        別の作品（直す前の写しなど）の足を、この作品の靴型にする

shoes.json に "last": "靴型.npz" と書くと、靴（shoe）と、同じファイルの足首の飾りは、この足から寸法を取って作る。書かなければ、いまの素足から作る。
靴をはいた足は、形・骨の付き方・曲げの補正を靴型の物に合わせる（wear）。見えている甲と足首、足首の飾りは、立っても動いても靴型の足のときと同じになる。
靴の中の指は、靴の形へ押し込む（edit.tuck）。素足の検査（halo.rehearse・halo.foot_move）は、靴をはく前の体で行う。試験は tests/foot_move_check.py"""
import argparse
import sys
from pathlib import Path

import numpy as np

from ..core.geom import Tree, normals

UP = .20      # 足首の関節から上に残す高さ m（足首のひも・飾り布が届く所まで）


BONES = ("LowerLeg", "Foot", "Toes", "KneeBend")
BEND = ("Pose.ankle", "Pose.foot", "Pose.toe")      # 足首とつま先の補正


def make(b):
    """靴をはく前の人物 b から靴型。V・T 形、side 点ごとの足（0 左・1 右）、ankle 足首の関節、W 骨の付き方、K 曲げの補正、N・NK 陰影の向きとその補正"""
    p, r = b.face, b.rig; H = np.array([r.H[r.i[f"Foot.{s}"]] for s in "LR"]); t = p.T[p.V[p.T][:, :, 2].max(1) < H[:, 2].min() + UP]; use, T = np.unique(t, return_inverse=True); V = np.asarray(p.V, float)[use]; w = {n: np.asarray(v, float)[use] for n, v in p.W.items() if n.startswith(BONES)}; w = {n: v for n, v in w.items() if v.any()}; K = {n: np.asarray(v, float)[use] for n, v in p.keys.items() if n.startswith(BEND)}; NK = {}
    for n, (at, d) in (getattr(p, "nkeys", None) or {}).items():
        if any(x in n for x in BEND): q = np.zeros((len(p.V), 3)); q[at] = d; NK[n] = q[use]
    pack = lambda d, tail: np.stack([d[n] for n in sorted(d)]).astype(np.float32) if d else np.zeros((0, len(use), *tail), np.float32)
    return dict(V=V.astype(np.float32), T=T.reshape(-1, 3).astype(np.int32), side=(V[:, 1] < 0).astype(np.int8), ankle=H, up=np.float64(UP), foot=np.array(bool(getattr(r, "foot", False))), N=np.asarray(p.N if p.N is not None else normals(p.V, p.T, p.weld), np.float32)[use], bones=np.array(sorted(w)), W=pack(w, ()), bends=np.array(sorted(K)), K=pack(K, (3,)), turns=np.array(sorted(NK)), NK=pack(NK, (3,)))


def read(path):
    z = np.load(path); bad = {"V", "T", "side", "ankle", "up", "W", "K"} - set(z.files)
    if bad: raise ValueError(f"{path} は靴型ではありません（{'・'.join(sorted(bad))} がありません）。python -m halo.sew.last <作品> で作ります")
    return {k: z[k] for k in z.files}


def swap(V, T, last, ankle):
    """体の面 (V, T) の足首から下を、靴型に替えた面。ankle: いまの足首の関節 [左, 右]"""
    V, T = np.asarray(V, float), np.asarray(T); ankle = np.asarray(ankle, float); L = last["V"] + (ankle - last["ankle"])[last["side"]]; keep = V[T][:, :, 2].max(1) >= ankle[:, 2].min() + float(last["up"]); use, t = np.unique(T[keep], return_inverse=True); return np.concatenate([V[use], L]), np.concatenate([t.reshape(-1, 3), last["T"] + len(use)])      # 使わない点を残すと、足の幅を点から測る所が、前の足まで拾う


def wear(b, last):
    """靴をはく人物 b の足を、靴型の足に合わせる（服を着せる前に呼ぶ）。甲から足首までの形、足全体の骨の付き方・曲げの補正を靴型の物にするので、
    靴・足首の飾り・見えている肌は、立っても動いても靴型の足のときと同じになる。指の形は、このあと靴の中へ押し込む。素足の検査は、この前の体で見る"""
    p, r = b.face, b.rig; n = len(p.V); used = np.zeros(n, bool); used[np.unique(p.T)] = True; at, tri, bar, mix = [], [], [], []
    for k, sd in enumerate("LR"):
        H = r.H[r.i[f"Foot.{sd}"]]; mine = last["side"] == k; T = last["T"][mine[last["T"]].all(1)]; L = last["V"].astype(float) + (H - last["ankle"][k]); toe = np.asarray(p.W.get(f"Toes.{sd}", np.zeros(n)), float); i = np.flatnonzero(used & (p.V[:, 2] < H[2] + float(last["up"]) - .01) & ((p.V[:, 1] < 0) == bool(k))); x = np.asarray(p.V[i], float); y, f = Tree(L, T).near(x)[:2]; d = np.linalg.norm(y - x, axis=1); t = T[f]; A, B, C = (L[t[:, j]] for j in range(3)); e, h, q = B - A, C - A, y - A; aa, ab, bb, qa, qb = (e * e).sum(1), (e * h).sum(1), (h * h).sum(1), (q * e).sum(1), (q * h).sum(1); D = np.maximum(aa * bb - ab * ab, 1e-18); v, w = np.clip((bb * qa - ab * qb) / D, 0, 1), np.clip((aa * qb - ab * qa) / D, 0, 1); a = np.clip(1 - toe[i] * 2, 0, 1) * np.clip((.030 - d) / .008, 0, 1); p.V[i] = x + (y - x) * a[:, None]; at.append(i); tri.append(t); bar.append(np.stack([np.clip(1 - v - w, 0, 1), v, w], 1)); mix.append(a)
    i, t, c, a = (np.concatenate(z) for z in (at, tri, bar, mix)); c /= c.sum(1, keepdims=True); take = lambda q: (q[t] * c.reshape(*c.shape, *[1] * (q.ndim - 1))).sum(1); a = a[:, None]
    if p.N is not None: q = p.N[i] * (1 - a) + take(last["N"].astype(float)) * a; p.N[i] = q / np.maximum(np.linalg.norm(q, axis=1), 1e-9)[:, None]
    W = {str(x): take(last["W"][j].astype(float)) for j, x in enumerate(last["bones"])}
    for x in {*W, *(x for x in p.W if x.startswith(BONES))}: q = np.array(p.W.get(x, np.zeros(n)), float); q[i] = W.get(x, 0.); p.W[x] = q
    rest = sum((np.asarray(v, float)[i] for v in p.W.values()), np.zeros(len(i)))
    for x in p.W: p.W[x] = np.array(p.W[x], float); p.W[x][i] /= np.maximum(rest, 1e-9)
    K = {str(x): take(last["K"][j].astype(float)) for j, x in enumerate(last["bends"])}
    for x in [x for x in p.keys if x.startswith(BEND) and x not in K]: del p.keys[x]
    for x, v in K.items(): q = np.zeros((n, 3)); q[i] = v; p.keys[x] = q
    if getattr(p, "nkeys", None) is not None:
        p.nkeys = {x: v for x, v in p.nkeys.items() if not any(y in x for y in BEND)}
        for j, x in enumerate(last["turns"]): v = take(last["NK"][j].astype(float)); on = np.linalg.norm(v, axis=1) > 1e-4; p.nkeys[str(x)] = (i[on], v[on])
    for o in [o for o in b.parts if o == "Body_ToeNails"]: del b.parts[o]      # 足の爪は靴の中。残すと、押し込んだ指から離れて甲へ突き出る
    r.foot = bool(last["foot"]); r.__dict__.pop("_single_pose", None)


def main(argv=None):
    from ..notes import folder_of
    from ..rehearse.limits import barefoot
    p = argparse.ArgumentParser(prog="python -m halo.sew.last", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("project"); p.add_argument("--from", dest="source"); p.add_argument("--out"); a = p.parse_args(argv); f = folder_of(a.project); src = Path(a.source) if a.source else f; b = barefoot(src)
    if b is None: raise SystemExit(f"{src} は、何もはいていない作品です。靴型は、靴のある作品で作ります")
    out = Path(a.out) if a.out else f / "靴型.npz"; q = make(b); np.savez_compressed(out, **q); print(f"{out}　点 {len(q['V'])}・三角 {len(q['T'])}。shoes.json に \"last\": \"{out.name}\" と書くと使われます")


if __name__ == "__main__": sys.stdout.reconfigure(encoding="utf-8"); main()
