# Copyright (c) 2026 Lida
"""MotionBricks（NVIDIA、人型 SOMA 30 関節、毎秒30コマ）を onnxruntime だけで動かす。GPU・PyTorch は要らない。

    B = bricks.load()                                  モデルが無ければ store.Missing（取得の命令を案内する）
    B.make(before, after, tokens=None)                 before: 直前の4コマ、after: 着く先の1〜4コマ。どちらも Pose
      → [Pose, …]                                      最初のコマは before の最後、最後のコマは after の最初に当たる

入力の作り方と出力の読み方は、公式の実装（NVlabs/motionbricks 0.2.0、Apache-2.0）の motionbricks/model/soma/kernels.py に合わせて numpy で書いた。
座標は左 +X・上 +Y・正面 +Z、m。素材（assets/motions）と同じ向き。"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from ..move.tools import between, exp, log, unit
RATE, TOKENS, EDGE = 30, range(6, 17), 3      # EDGE: 出力の両端で捨てるコマ
S = json.loads(Path(__file__).with_name("soma.json").read_text("utf8")); NAMES = list(S); IDX = {n: i for i, n in enumerate(NAMES)}
PARENT = [-1 if S[n]["parent"] is None else IDX[S[n]["parent"]] for n in NAMES]; AT = np.array([S[n]["at"] for n in NAMES]); AXES = np.array([S[n]["axes"] for n in NAMES])
SIDES = (("left", "Left"), ("right", "Right"))
MAP = {"hips": "Hips", "spine": "Spine1", "chest": "Spine2", "upperChest": "Chest", "neck": "Neck1", "head": "Head"} | {f"{a}{x}": f"{b}{y}" for a, b in SIDES for x, y in dict(Shoulder="Shoulder", UpperArm="Arm", LowerArm="ForeArm", Hand="Hand", UpperLeg="Leg", LowerLeg="Shin", Foot="Foot", Toes="ToeBase").items()}
LIMB = {f"{a}{x}": f"{a}{y}" for a, _ in SIDES for x, y in dict(UpperArm="LowerArm", LowerArm="Hand", UpperLeg="LowerLeg", LowerLeg="Foot").items()}      # 休止の向きの差を足す骨 → その先の骨


@dataclass
class Pose:
    """n コマの姿勢。W: 素材の骨の名前 → T字の休止からの世界の回転 (n,3,3)。hip: 左右の股関節のまん中 (n,3)。足首の高さを0、脚の長さを1とする"""
    W: dict
    hip: np.ndarray
    touch: np.ndarray = None      # 左右の足が着いているか (n,2)
    def __len__(s): return len(s.hip)
    def __getitem__(s, k): return Pose({b: v[k] for b, v in s.W.items()}, s.hip[k], None if s.touch is None else s.touch[k])


class Soma:
    """SOMA の骨格。at: T字の休止での関節の位置（床が高さ0）、axes: 休止での骨の向き（省くと世界と同じ）"""
    def __init__(s, at, axes=None):
        s.at = np.asarray(at, float); s.axes = np.repeat(np.eye(3)[None], len(s.at), 0) if axes is None else np.asarray(axes, float); s.off = np.array([s.axes[p].T @ (s.at[i] - s.at[p]) if p >= 0 else s.at[i] for i, p in enumerate(PARENT)]); s.ankle = s.at[IDX["LeftFoot"], 1]; s.hip = (s.at[IDX["LeftLeg"]] + s.at[IDX["RightLeg"]]) / 2; s.leg = s.hip[1] - s.ankle
    def tilt(s, rest):
        """腕と脚の休止の向きの差：SOMA の骨の向き → 素材の骨の向き"""
        d = lambda a, b: unit(np.asarray(rest[b], float) - rest[a]); return {a: between(s.at[IDX[MAP[b]]] - s.at[IDX[MAP[a]]], d(a, b)) for a, b in LIMB.items()}
    def to(s, p, rest):
        """Pose → 30 関節の世界の位置 (n,30,3) と回転 (n,30,3,3)"""
        n = len(p); t = s.tilt(rest); R = np.empty((n, len(NAMES), 3, 3)); done = set()
        for b, j in MAP.items(): i = IDX[j]; R[:, i] = p.W[b] @ t.get(b, np.eye(3)) @ s.axes[i]; done.add(i)
        i = IDX["Neck2"]; R[:, i] = p.W["neck"] @ exp(log(np.swapaxes(p.W["neck"], -1, -2) @ p.W["head"]) / 2) @ s.axes[i]; done.add(i)
        for i, q in enumerate(PARENT):      # あご・目・指先は、親と一緒に動く
            if i not in done: R[:, i] = R[:, q] @ s.axes[q].T @ s.axes[i]
        P = np.empty((n, len(NAMES), 3)); P[:, 0] = p.hip * s.leg + [0, s.ankle, 0] - R[:, 0] @ s.axes[0].T @ (s.hip - s.at[0])
        for i, q in enumerate(PARENT):
            if q >= 0: P[:, i] = P[:, q] + R[:, q] @ s.off[i]
        return P, R
    def back(s, hips, R, rest, touch=None):
        """腰の位置と 30 関節の世界の回転 → Pose"""
        t = s.tilt(rest); W = {b: R[:, IDX[j]] @ s.axes[IDX[j]].T @ t.get(b, np.eye(3)).T for b, j in MAP.items()}; return Pose(W, (hips + R[:, 0] @ s.axes[0].T @ (s.hip - s.at[0]) - [0, s.ankle, 0]) / s.leg, touch)


def leg(rest): return (rest["leftUpperLeg"][1] + rest["rightUpperLeg"][1]) / 2 - rest["leftFoot"][1]


BODY = Soma(AT, AXES); to_soma, from_soma = BODY.to, BODY.back


def heading(P):
    """股関節の左右から見た、体の向き（ラジアン、0 が +Z、+X が 90度）"""
    a = P[..., IDX["RightLeg"], :] - P[..., IDX["LeftLeg"], :]; return np.arctan2(a[..., 2], -a[..., 0])


def yaw(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def encode(P, R, targets):
    """8コマ（直前4＋目標4）→ モデルの入力と、元の置き場所へ戻す (位置, 回転)"""
    o = P[3, 0] * [1, 0, 1]; Y = yaw(heading(P[3]) - np.pi / 2); P, R = (P - o) @ Y, Y.T @ R; h = heading(P); nx = np.array([1, 2, 3, 3, 5, 6, 7, 7]); hip = P[:, 0]; d = h[nx] - h; dh = np.arctan2(np.sin(d), np.cos(d)); v = (hip[nx] - hip) * RATE
    has = (np.arange(8) < 4 + targets).astype(np.int32); loc = has.copy(); loc[[3, 3 + targets]] = 0
    return dict(global_root_values=np.c_[hip, np.cos(h), np.sin(h)], local_root_values=np.c_[dh * RATE, v[:, 0], v[:, 2], hip[:, 1]], local_poses=np.c_[(P[:, 1:] - hip[:, None] * [1, 0, 1]).reshape(8, -1), np.swapaxes(R[..., :2], -1, -2).reshape(8, -1)], has_global_root_values=has, has_local_root_values=loc, has_local_poses=has), (o, Y)


def decode(y, count, place):
    """モデルの出力 (64,366) → 腰の位置・回転・足の接地。両端の EDGE コマを捨てる"""
    o, Y = place; y = np.asarray(y[EDGE:4 * int(count) - EDGE], float); J = len(NAMES); k = 5 + 3 * (J - 1); a = y[:, k:k + 6 * J].reshape(-1, J, 2, 3); x = unit(a[:, :, 0]); z = unit(np.cross(x, a[:, :, 1])); R = np.stack([x, np.cross(z, x), z], -1); c = np.clip(y[:, -4:], 0, 1)
    return y[:, :3] @ Y.T + o, Y @ R, np.stack([c[:, :2].max(1), c[:, 2:].max(1)], 1) > .5


class Bricks:
    def __init__(s, file, threads=4):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.log_severity_level = 3; s.net = ort.InferenceSession(str(file), o, providers=["CPUExecutionProvider"])      # CPU に固定する。どの PC でも同じ動きになり、GPU の描画を待たせない
        s.kind = {i.name: np.int32 if "int32" in i.type else np.float32 for i in s.net.get_inputs()}
    def raw(s, x, tokens):
        """tokens: 長さの候補の並び（1つの候補は許す長さの集合）。候補の数だけまとめて解く"""
        d = {k: np.repeat(np.asarray(v, s.kind[k])[None], len(tokens), 0) for k, v in x.items()}; d["allowed_pred_num_tokens"] = np.array([[t in q for t in TOKENS] for q in tokens], s.kind["allowed_pred_num_tokens"]); return s.net.run(["pred_global_motions", "pred_num_tokens"], d)
    def make(s, before, after, rest, tokens=None):
        """tokens: None はモデルが長さを決める。数の並びなら、その長さをそれぞれ作る"""
        if len(before) != 4 or not 1 <= len(after) <= 4: raise ValueError("before は4コマ、after は1〜4コマ")
        n = len(after); i = np.r_[:4, 4 + np.minimum(np.arange(4), n - 1)]; p = Pose({b: np.concatenate([before.W[b], after.W[b]])[i] for b in MAP}, np.concatenate([before.hip, after.hip])[i]); x, place = encode(*to_soma(p, rest), n); y, c = s.raw(x, [set(TOKENS)] if tokens is None else [{int(t)} for t in tokens]); out = []
        for a, k in zip(y, c):
            if not np.isfinite(a[:4 * int(k)]).all(): raise RuntimeError("MotionBricks が数でない値を返しました。姿勢の入力を確かめてください")
            h, R, t = decode(a, k, place); out.append(from_soma(h, R, rest, t))
        return out


@lru_cache(1)
def load():
    from . import store
    return Bricks(store.need("motionbricks") / "mmm_v6_soma_fp32.onnx")
