# Copyright (c) 2026 Lida
"""体を曲げたとき、服の縁から肌が出ないかを測る（python -m halo sew projects/<名前> --bend）。
休止でぴったりした服（follow・snug の布と靴）の下に隠れていて、曲げると外から見える肌の面を、姿勢と服ごとに cm² で返す。
見えるかどうかは、まわり16方向・上下20度の48の向きへ光線を出して決める（面の向きへ1本だけ出すと、縁の近くで肌が上を向いただけの所まで数える）。
すぐ後ろ（1.5cm 以内）に布がある肌は、布を抜けて出た「突き抜け」。後ろに布がない分は、縁の下から滑って出ただけの「縁の滑り」。"""
import numpy as np
from ..core.geom import Tree
POSES = ("腕を前", "腕を上", "ひじを曲げる", "前かがみ", "ひざを曲げる")


VIEWS = np.array([[np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)] for p in np.radians((-20, 0, 20)) for y in np.radians(np.arange(0, 360, 22.5))])


def seen(tree, C, n):
    """面の中心 C（向き n）が、どれかの向きから見えるか"""
    ok = np.zeros(len(C), bool)
    for v in VIEWS:
        k = np.flatnonzero(~ok & (n @ v > .25))
        if len(k): ok[k] = ~np.isfinite(tree.ray(C[k] + n[k] * 3e-4, np.tile(v, (len(k), 1)), 1.5)[0])
    return ok


def scene(d):
    """組み立てたままの机 d から、指摘の画面と同じ姿勢の場面を作る（組み直さない）"""
    from ..notes import Scene, poses
    h = d.shot; s = object.__new__(Scene); import threading
    s.folder, s.base, s.sky, s.look, s.root, s.scale = d.folder, h.b, h.st.sky, h.st.look, h.st.root, h.st.scale; s._busy = threading.Lock(); s.R, s.sent, s.hidden, s.groups, s._frame, s._rest = None, False, set(), {}, {}, {}
    s.poses = poses(h.b.rig, d.folder); s.pose_name, s.face, s.look_name, s.fix = "立ち", "なし", "toon", True; s.yaw, s.pitch, s.dist, s.target, s.size = 0., 4., 5.6, np.array([0., 0., .84 * s.scale]), (900, 900); s.has = {k for p in h.b.parts.values() for k in p.keys}; return s


def tight(d):
    """肌にぴったり付く服の部品の名前"""
    import json
    L = [q for f in sorted((d.folder / "models").glob("*.json")) for q in json.loads(f.read_text("utf8"))["parts"]]; return [q["name"] for q in L if q.get("follow") or q.get("snug") or q["name"] == "靴"]


def run(d, poses=POSES, names=None, limit=.3):
    """→ {姿勢: {服: {"突き抜けcm2", "縁の滑りcm2", "場所": [世界の点, 休止の点, 面の向き]}}}"""
    s = scene(d); b = d.shot.b; skin = b.face.name; names = [n for n in (names or tight(d)) if n in b.parts]; out = {}
    def state(pose):
        s.pose_name = pose; f = s.frame(); k = f.part_names.index(skin); o = f.part_voffset[k]; V = f.world_V; T = b.parts[skin].T + o; C = V[T].mean(1); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); A = np.linalg.norm(n, axis=1); L = [(m, b.parts[m].T + f.part_voffset[f.part_names.index(m)]) for m in names]; return V, C, n / np.maximum(A, 1e-12)[:, None], A / 2, L, Tree(V, f.T)
    V, C, n, _, L, whole = state("T字"); low = np.concatenate([t for _, t in L]); own = np.repeat(np.arange(len(L)), [len(t) for _, t in L]); tree = Tree(V, low); r, t = tree.ray(C, n + 0., .008)[:2]; under = (r < .008) & (tree.ray(C + n * .012, -n + 0., .02)[0] < .0125); under &= (n * 0 == 0).all(1); k = np.flatnonzero(under); under[k] = ~seen(whole, C[k], n[k]); who = np.where(under, own[np.clip(t, 0, len(own) - 1)], -1); rest = C; 
    for pose in poses:
        V, C, n, A, _, cloth = state(pose); j = np.flatnonzero(under); j = j[seen(cloth, C[j], n[j])]; back = np.zeros(len(C), bool); back[j] = Tree(V, low).ray(C[j] - n[j] * 1e-4, -n[j] + 0., .015)[0] < .015; q = {}
        for i in np.unique(who[j]):
            k = j[who[j] == i]; hot = k[back[k]]; area = float(A[hot].sum() * 1e4); edge = float(A[k].sum() * 1e4) - area
            if area >= limit or edge >= limit: w = hot if area >= limit else k; w = w[A[w].argsort()[::-1][:400]]; q[names[i]] = {"突き抜けcm2": round(area, 1), "縁の滑りcm2": round(edge, 1), "場所": [C[w].mean(0).round(3).tolist(), rest[w].mean(0).round(3).tolist(), n[w].mean(0).round(2).tolist()]}
        out[pose] = q
    return out


def picture(d, pose, target, yaw, wide=.3, size=(700, 700), pitch=4., look="toon"):
    """曲げた姿を、target（世界の点 m）のまわり幅 wide m で描く"""
    from ..notes import FOV
    s = scene(d); s.R, s.sent = d.shot.st.R, True; s.pose_name, s.yaw, s.pitch, s.target, s.dist, s.look_name = pose, float(yaw), float(pitch), np.asarray(target, float), wide / (2 * np.tan(np.radians(FOV / 2))), look; return s.draw(size)


def show(r):
    for pose, q in r.items(): print(f"{pose}: " + ("肌は出ていません" if not q else "、".join(f"{k} 突き抜け {v['突き抜けcm2']}（縁の滑り {v['縁の滑りcm2']}）cm²" for k, v in q.items())))
