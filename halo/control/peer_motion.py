"""VS11　表示専用の骨姿勢・表情と短い受信履歴。判定用の入力には使わない。"""
from base64 import b64decode, b64encode
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation


def rig_id(rig):
    return sha256(json.dumps([rig.names, list(map(int,rig.p))]).encode()).hexdigest()


MAX_CLOTH = 10240
_POINT = np.dtype([("index","<u2"), ("delta","<f4",3)])


def cloth_id(fabric):
    if fabric is None:
        return None
    mesh = fabric.mesh
    if not 0 < len(mesh.rest) <= MAX_CLOTH:
        return None
    digest = sha256(np.round(mesh.rest, 6).astype("<f4").tobytes())
    digest.update(mesh.tri.astype("<i4").tobytes())
    return digest.hexdigest()


def cloth_delta(fabric, layout, face):
    """接触補正の基底は各端末で異なるため、その刻みの変位に戻す。"""
    if fabric is None:
        return None
    values = [face.pop(key, 0.) for key in fabric.mode_keys]
    if layout is None:
        return None
    delta = np.zeros_like(fabric.mesh.rest)
    for i, value in enumerate(values):
        if abs(value) > 1e-4:
            shape = fabric.modes[i]*fabric.mode_scale
            # 3成分の最大値を取り、選択した行の取り出しと書き戻しを省く。
            x, y, z = np.abs(shape).T
            active = np.maximum(np.maximum(x, y), z) > 1e-7
            np.add(delta, value*shape, out=delta, where=active[:, None])
    return layout, delta


def _decode_cloth(data, *, restore=True):
    if data is None:
        return None
    if (type(data) is not dict or not isinstance(data.get("layout"),str) or len(data["layout"])!=64
            or type(data.get("count")) is not int or not 0<data["count"]<=MAX_CLOTH
            or not isinstance(data.get("points"),str)):
        raise ValueError("参加者の布の形式が不正です")
    raw = b64decode(data["points"],validate=True)
    points = np.frombuffer(raw, _POINT)
    ids = points["index"]
    if (len(ids)>data["count"] or np.any(ids>=data["count"]) or np.any(ids[1:]<=ids[:-1])
            or not np.isfinite(points["delta"]).all() or np.any(np.abs(points["delta"])>10)):
        raise ValueError("参加者の布の変位が不正です")
    if not restore:
        return None
    if len(ids) == data["count"]:
        # 範囲と昇順を検査済みなので、全点なら番号は必ず0からの連番。
        delta = points["delta"].astype(np.float32, copy=True)
    else:
        delta = np.zeros((data["count"],3), np.float32)
        delta[ids] = points["delta"]
    return data["layout"],delta


@dataclass
class Pose:
    rig: str
    yaw: float
    height: float
    bones: np.ndarray
    face: dict
    cloth: tuple | None = None

    def matrices(self):
        return Rotation.from_quat(self.bones[:, :4]).as_matrix(), self.bones[:, 4:]


def pack(rig, yaw, height, rotations, points, weights, cloth=None):
    q = Rotation.from_matrix(rotations).as_quat()
    raw = np.column_stack((q, points)).astype("<f4").tobytes()
    data = dict(rig=rig, yaw=float(yaw), height=float(height), bones=b64encode(raw).decode("ascii"),
                face={name: float(v) for name, v in weights.items() if abs(v) >= 1e-4})
    if cloth is not None:
        layout, delta = cloth
        ids = np.flatnonzero(np.any(delta, axis=1))
        points = np.empty(len(ids), _POINT)
        points["index"] = ids
        points["delta"] = delta if len(ids) == len(delta) else delta[ids]
        data["cloth"] = dict(layout=layout, count=len(delta), points=b64encode(points.tobytes()).decode("ascii"))
    return data


def _checked_bones(data):
    def number(x, limit):
        return type(x) in (float, int) and -limit <= x <= limit

    if (type(data) is not dict or not isinstance(data.get("rig"), str) or len(data["rig"]) != 64
            or not isinstance(data.get("bones"), str) or not number(data.get("yaw"), 1e6)
            or not number(data.get("height"), 1e5) or type(data.get("face")) is not dict
            or len(data["face"]) > 256 or any(not isinstance(k, str) or len(k) > 128 or not number(v, 16)
                                             for k, v in data["face"].items())):
        raise ValueError("参加者の姿勢または表情が不正です")
    raw = b64decode(data["bones"], validate=True)
    if not 0 < len(raw) <= 28*256 or len(raw)%28:
        raise ValueError("参加者の骨数が不正です")
    bones = np.frombuffer(raw, "<f4").reshape(-1, 7)
    if (not np.isfinite(bones).all() or np.abs(bones).max() > 1e5
            or np.any(np.abs(np.linalg.norm(bones[:, :4], axis=1)-1) > .001)):
        raise ValueError("参加者の骨姿勢が不正です")
    return bones


def validate(data):
    """中継するだけのホストでも表示側と同じ検査を行い、布の配列は作らない。"""
    _checked_bones(data)
    _decode_cloth(data.get("cloth"), restore=False)


def decode(data):
    bones = _checked_bones(data)
    return Pose(data["rig"], data["yaw"], data["height"], bones, data["face"], _decode_cloth(data.get("cloth")))


def blend(a, b, t):
    if a is None or b is None or a.rig != b.rig or a.bones.shape != b.bones.shape:
        return a if t < 1 else b
    q = a.bones[:, :4]
    # 同じ回転の正負2つの表現を近い向きに合わせ、反転を避ける。
    signs = np.where(np.sum(q*b.bones[:, :4], axis=1) < 0, -1, 1)
    bones = (1-t)*a.bones+t*b.bones
    bones[:, :4] = (1-t)*q + (t*signs[:, None])*b.bones[:, :4]
    bones[:, :4] /= np.linalg.norm(bones[:, :4], axis=1, keepdims=True)
    face = {k: (1-t)*a.face.get(k,0)+t*b.face.get(k,0) for k in a.face.keys() | b.face.keys()}
    cloth = a.cloth if t<1 else b.cloth
    if a.cloth and b.cloth and a.cloth[0]==b.cloth[0] and a.cloth[1].shape==b.cloth[1].shape:
        cloth = a.cloth[0], (1-t)*a.cloth[1]+t*b.cloth[1]
    return Pose(a.rig, a.yaw+t*math.remainder(b.yaw-a.yaw, 2*math.pi),
                a.height+t*(b.height-a.height), bones, face, cloth)


class History:
    """表示時刻は単調に進め、最後に受信した位置を越えて予測しない。"""
    def __init__(self):
        self.samples = deque(maxlen=16)
        self.cursor = None
        self._seen = None       # 前回の表示で見た最新の刻み
        self._age = 0.          # その刻みを初めて見てからの経過(刻み)

    def push(self, tick, pos, pose):
        p = np.array(pos, float)
        if self.samples:
            prev, last, _ = self.samples[-1]
            if tick <= prev:
                return
            if tick-prev > 24 or np.linalg.norm(p-last) > 1.:
                self.samples.clear()
                self.cursor = None
        self.samples.append((tick, p, pose))
        if self.cursor is None:
            self.cursor = float(tick)

    def sample(self, dt):
        if not self.samples:
            return None
        latest = self.samples[-1][0]
        step = max(0., dt)*120
        if latest != self._seen:
            # 新着のほか、初期化後の最初の受信もここで経過を戻す。
            self._seen, self._age = latest, 0.
        # 受信のたびに余裕が増減する鋸波を経過時間で打ち消し、4刻みの遅れとの差だけを見る。
        # 経過は速度の計算だけに使い、表示位置は受信済みの範囲に留める。
        error = latest+min(self._age, 8.)-self.cursor-step-4
        # 小さな揺らぎにはほぼ等速、大きなずれには強く追従。
        rate = min(1.6, max(.5, 1+error*abs(error)/100))
        # 応答のない間は残りに応じて減速し、最新の位置での急停止を和らげる。
        room = latest-self.cursor
        move = min(step*rate, max(step*.5, room*(1-math.exp(-step/2))))
        self.cursor = max(self.samples[0][0], min(latest, self.cursor+move))
        self._age += step
        while len(self.samples) > 1 and self.samples[1][0] <= self.cursor:
            self.samples.popleft()
        i, p, a = self.samples[0]
        if len(self.samples) == 1:
            return p, a
        j, q, b = self.samples[1]
        t = (self.cursor-i)/(j-i)
        return p+t*(q-p), blend(a,b,t)
