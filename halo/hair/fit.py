# Copyright (c) 2026 Lida
"""髪を、頭の形の違う人物へ合わせる。絵の髪を「頭に対する比率」で持ち、その人の頭の面・目・あご・肩の高さから組み直す。

場所は (向き az, 高さ v) で表す。az は真後ろ 0・本人の左 90・正面 180。v は 頭頂 1・頭のいちばん広い高さ 0・目 EYE・あご -1・肩 -2・胸 -3・腰 -4。
かさ f は、その場所の頭の大きさに対する比（1 で頭の面そのもの）。広い高さより下は、頭のいちばん広い所からまっすぐ下ろした筒に対する比。
hull = {"v":[…], "half":[…], "front":[…], "back":[…]} が髪型ごとのかさ（横・前・後ろ）。間の向きは、なめらかにつなぐ"""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator

HEAD = json.loads((Path(__file__).resolve().parents[2] / "assets/hair/styles/head.json").read_text("utf8"))      # 手本の人物の頭（目とあごの間を 1 とした寸法）
V = np.array(HEAD["v"], float); EYE = float(V[2]); GRID = np.arange(0, 361, 5.)


def blend(az, half, front, back):
    """横・前・後ろの値を、向き az でなめらかにつなぐ"""
    c = -np.cos(np.radians(az)); w = np.abs(c) ** 2.2; w = w / (w + np.abs(np.sin(np.radians(az))) ** 2.2); return half * (1 - w) + np.where(c > 0, front, back) * w


def bulk(hull, az, v):
    """かさ f"""
    az, v = np.broadcast_arrays(np.asarray(az, float), np.asarray(v, float)); k = np.asarray(hull["v"], float)[::-1]; g = lambda n: np.interp(v, k, np.asarray(hull[n], float)[::-1]); return blend(az, g("half"), g("front"), g("back"))


class Person:
    """その人の頭。m は cover.Maker"""
    def __init__(s, m, skull=None):
        from .cover import dirn
        L = m.at_; el = np.r_[np.arange(90, -31, -2.)]; P = np.stack([m.on(dirn(np.full(len(el), a), el)) for a in GRID]); r = np.linalg.norm(P[..., :2], axis=-1); z = P[..., 2]; s.top = float(z.max()); s.wide = np.array([np.interp(0, -z_, r_) for z_, r_ in zip(z, r)]); s.ang = np.degrees(np.arctan2(z / s.top, r / s.wide[:, None])); s.r, s.z = r, z
        s.mm = np.array([s.top, 0., L["目"], L["あご"], L["肩"], L["胸"], L["腰"]]); s.low = np.arange(20., -81., -2.); q = np.stack([m.on(dirn(np.full(len(s.low), a), s.low)) for a in GRID]); s.sr, s.sz = np.linalg.norm(q[..., :2], axis=-1), np.minimum.accumulate(q[..., 2], axis=1); s.skull = skull; s.size = (s.top - L["あご"]) / ((skull or HEAD)["crown"] + 1); s.dirn = dirn; s.m = m

    def height(s, v):
        v = np.asarray(v, float); k = PchipInterpolator(V[::-1], s.mm[::-1]); lo = v < V[-1]; return np.where(lo, s.mm[-1] + (v - V[-1]) * (s.mm[-2] - s.mm[-1]), k(np.maximum(v, V[-1])))

    def warp(s, X):
        """手本の頭での位置 (…,3) → その人の頭での位置 mm。頭の面からの離れ方の割合を保つ"""
        from .readart import measure
        az, v, f = measure(X); return s.on(az, v, f)

    def skin(s, az, v, off):
        """頭の肌から off mm 外の点。広い高さより下は、うなじや耳の後ろのくびれに沿う"""
        az, v = np.broadcast_arrays(np.asarray(az, float), np.asarray(v, float)); P = s.on(az, v, 1., off, bare=True); z = s.height(np.minimum(v, 0)); a = az.ravel() % 360; i = np.clip((a / 5).astype(int), 0, 71); t = a / 5 - i; r = np.array([(1 - t_) * np.interp(-z_, -s.sz[j], s.sr[j]) + t_ * np.interp(-z_, -s.sz[j + 1], s.sr[j + 1]) for t_, j, z_ in zip(t, i, z.ravel())]).reshape(az.shape) + off; Q = np.stack([-np.cos(np.radians(az)) * r, np.sin(np.radians(az)) * r, z], -1); return np.where((v < 0)[..., None], Q, P)

    def on(s, az, v, hull, up=0., like=None, bare=False):
        """→ 髪の面の上の点 mm（up はさらに外へ mm、like はかさを読む高さ。長さを変えた時に使う）"""
        az, v = np.broadcast_arrays(np.asarray(az, float), np.asarray(v, float)); sh = az.shape; az, v = az.ravel(), v.ravel(); a = (az + 720) % 360; f = np.asarray(bulk(hull, az, v if like is None else np.asarray(like, float).ravel()) if isinstance(hull, dict) else np.broadcast_to(hull, sh).ravel()); f = f / bulk(s.skull, az, v) if s.skull and not bare else f; up = np.broadcast_to(np.asarray(up, float), sh).ravel(); i = np.clip((a / 5).astype(int), 0, 71); t = a / 5 - i; th = np.clip(v, 0, 1) * 90; R, Z = np.zeros((2, len(a)))
        for j in np.unique(np.r_[i, i + 1]):      # 向きごとの頭の断面から、角度 th の点を取る
            for w, k in ((1 - t, i == j), (t, i + 1 == j)): k = np.flatnonzero(k); o = s.ang[j][::-1]; R[k] += w[k] * np.interp(th[k], o, s.r[j][::-1]); Z[k] += w[k] * np.interp(th[k], o, s.z[j][::-1])
        h = np.stack([-np.cos(np.radians(a)), np.sin(np.radians(a))], 1); dome = v >= 0; wide = np.interp(a, GRID, s.wide); r = np.where(dome, R * f, wide * f); z = np.where(dome, Z * f, s.height(np.minimum(v, 0))); P = np.c_[h * r[:, None], z]; n = np.where(dome[:, None], P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-6), np.c_[h, 0 * z]); return (P + n * up[:, None]).reshape(*sh, 3)
