# Copyright (c) 2027 Lida
"""ローカルゲームの定型動作の裾を事前計算。python -m halo.overlap.action 作品 [素材名 ...]"""
import argparse
import copy
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings
from zipfile import BadZipFile

import numpy as np

FOLDER = "play.cloth"
VERSION = b"skirt-pelvis-v3"


def bones(base):
    return np.array([base.rig.i[n] for c in base.chains if c["kind"] == "skirt"
                     for n in c["bones"]], dtype=int)


def file(folder, name):
    return folder / (hashlib.sha256(name.encode()).hexdigest() + ".npz")


def signature(game, ids):
    from ..play import _sway_key
    b = game.st.base
    h = hashlib.sha256(VERSION)
    h.update(_sway_key(b.rig, b))
    h.update(repr((b.rig.names, game.st.scale, game.clips.acts.fps)).encode())
    for x in (b.rig.H, b.rig.T, b.rig.p, ids):
        h.update(np.asarray(x, "<f8").tobytes())
    return h


def key(stamp, acts, name):
    h = stamp.copy()
    h.update(name.encode())
    for k in ("D", "P", "xy", "yaw"):
        h.update(np.asarray(acts.made[name][k], "<f8").tobytes())
    return h.hexdigest()


def pack(rotations):
    from scipy.spatial.transform import Rotation
    x = np.asarray(rotations)
    if not np.isfinite(x).all():
        raise ValueError("裾の回転に異常があります")
    q = Rotation.from_matrix(x.reshape(-1, 3, 3)).as_quat()
    return np.rint(q * 32767).astype("<i2").reshape(*x.shape[:2], 4)


def unpack(q, shape):
    from scipy.spatial.transform import Rotation
    if q.shape != (*shape, 4) or q.dtype != np.dtype("<i2"):
        raise ValueError("裾の骨数・コマ数・形式が違います")
    a = q.reshape(-1, 4).astype(float) / 32767
    if np.any(np.abs(np.linalg.norm(a, axis=1) - 1) > .00004):
        raise ValueError("裾の回転が壊れています")
    return Rotation.from_quat(a).as_matrix().reshape(*shape, 3, 3)


def read(path, expected, shape):
    with np.load(path, allow_pickle=False) as z:
        if z["key"].item() != expected:
            raise ValueError("人物か動きが変わりました。再計算してください")
        return unpack(z["q"], shape)


class Bank:
    def __init__(self, ids, tracks):
        self.ids, self.tracks = ids, tracks

    def apply(self, clips, D, P):
        from ..move.tools import slerp
        now = clips.acts.now
        track = self.tracks.get(now["motion"])
        if track is None or now["w"] <= 0:
            return
        x = min(now["t"] * clips.acts.fps, len(track) - 1)
        i = int(x)
        pose = track[i]
        if x > i + 1e-8:
            pose = slerp(pose, track[i + 1], x - i)
        # 腰の移動・回転は今の姿勢を使い、割り込み時は裏で続けた揺れに戻す。
        pose = D[clips.rig.i["Pelvis"]] @ pose
        D[self.ids] = pose if now["w"] >= 1 else slerp(D[self.ids], pose, now["w"])
        clips.place(D, P)


def load(game):
    folder = game.path.parent / FOLDER
    if not folder.is_dir():
        return None
    acts, ids = game.clips.acts, bones(game.st.base)
    if not len(ids):
        return None
    stamp, tracks = signature(game, ids), {}
    for name, clip in acts.made.items():
        path = file(folder, name)
        if not path.is_file():
            continue
        try:
            tracks[name] = read(path, key(stamp, acts, name), (clip["D"].shape[1], len(ids)))
        except (ValueError, OSError, EOFError, KeyError, BadZipFile, TypeError) as e:
            warnings.warn(f"{name} の裾を通常の揺れで再生します。{e}", RuntimeWarning)
    return Bank(ids, tracks) if tracks else None


def solve(game, name, ids):
    from .. import move, play_act
    from ..sew.sway import Proxy
    b, acts = game.st.base, game.clips.acts
    chains = [c for c in b.chains if c["kind"] == "skirt"]
    shot = dict(name=name, motion=name, seconds=play_act.material.length(play_act.material.load(name)))
    m = move.solve(b.rig, b.chains, [shot], acts.fps, game.st.scale, base=b, do_sway=False)
    if not np.allclose(acts._own(m)["D"], acts.made[name]["D"], atol=1e-6):
        raise ValueError("素材とゲームの姿勢が一致しません")
    body = copy.copy(b)
    body.skirt_footwear = [p for p in b.parts.values() if p is not b.face and
                           any(k.startswith(("Foot.", "Toes.")) for k in p.W)]
    # 内布の代理面だけでは、ひだの先に当たる靴を見落とす。実際の裾から
    # 接触用の点を足し、折れの制約には元の代理面の三角形だけを使う。
    if getattr(b, "cloth_proxy", None) and "LowerLeg.L" in b.rig.i:
        body.cloth_proxy = list(b.cloth_proxy)
        bones_ = {b.rig.names[i] for i in ids}
        knee = b.rig.H[b.rig.i["LowerLeg.L"], 2]
        for part in b.parts.values():
            if not bones_.intersection(part.W):
                continue
            lower = np.flatnonzero(part.V[:, 2] < knee)
            if not len(lower):
                continue
            _, first = np.unique(np.floor(part.V[lower] / .012), axis=0, return_index=True)
            k = lower[first]
            body.cloth_proxy.append(Proxy(part.name, part.V[k], np.empty((0, 3), int),
                                          {n: np.asarray(v)[k] for n,v in part.W.items()}, False))
    cloth = move.resway(b.rig, chains, m, m.D, acts.fps, game.st.scale, base=body)
    hip = cloth.D[b.rig.i["Pelvis"]]
    return hip[:, None].swapaxes(-1, -2) @ cloth.D[ids].swapaxes(0, 1)


def bake(game, names):
    acts, ids = game.clips.acts, bones(game.st.base)
    if not acts or not len(ids) or game.dress:
        raise ValueError("play.actions.json とスカートの列があり、着替えを使わない作品が必要です")
    if set(names) - acts.made.keys():
        raise ValueError("play.actions.json にない素材です")
    stamp = signature(game, ids)
    folder = game.path.parent / FOLDER
    folder.mkdir(exist_ok=True)
    for name in names or acts.made:
        rotations = solve(game, name, ids)
        sig = key(stamp, acts, name)
        dst = file(folder, name)
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as f:
                np.savez_compressed(f, key=sig, q=pack(rotations))
            decoded = read(tmp, sig, (acts.made[name]["D"].shape[1], len(ids)))
            error = float(np.max(np.linalg.norm(decoded - rotations, axis=(-1, -2))))
            if error > .00015:
                raise ValueError(f"回転の圧縮誤差が大きすぎます {error}")
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
        print(name, len(decoded), "コマ", len(ids), "骨", dst.stat().st_size, "bytes", dst, flush=True)


if __name__ == "__main__":
    from ..play import Game
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("motions", nargs="*")
    opt = parser.parse_args()
    bake(Game(opt.project, (480, 480)), opt.motions)
