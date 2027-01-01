# Copyright (c) 2026 Lida
"""シーン親子関係・世界変換・参照解決（VS02）。

座標規約:
- 世界座標（右系・+Z上・+X本人の左・-Y正面、単位 m）。
- 回転 `rot_deg = (rx, ry, rz)` は度単位のオイラー角で、合成順は `R = Rz(rz) @ Ry(ry) @ Rx(rx)`
  （外因性 X→Y→Z / 内因性 Z→Y→X）。
- `halo.core.coords` の `world_to_skel` / `world_to_glb` と連携し、座標系変換を一元化する。
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from ..core import coords


class SceneGraphError(ValueError):
    """シーン構造の検証・参照・階層操作エラー（対象ID付き）。"""


def _vec3(v, label: str, *, nonzero: bool = False) -> tuple[float, float, float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        vals = (float(v), float(v), float(v))
    elif isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3:
        vals = tuple(float(x) for x in v)
    else:
        raise SceneGraphError(f"{label}: 長さ3の数値配列が必要です（受け取った値: {v!r}）")
    if not all(math.isfinite(x) for x in vals):
        raise SceneGraphError(f"{label}: 有限値が必要です（受け取った値: {v!r}）")
    if nonzero and any(abs(x) < 1e-12 for x in vals):
        raise SceneGraphError(f"{label}: 0でないスケールが必要です（受け取った値: {v!r}）")
    return vals


def _euler_zyx_matrix(rot_deg: tuple[float, float, float]) -> np.ndarray:
    """(rx, ry, rz) [deg] -> 3x3 回転行列 R = Rz(rz) @ Ry(ry) @ Rx(rx)。"""
    rx, ry, rz = (math.radians(a) for a in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _matrix_to_euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """3x3 直交回転行列 -> (rx, ry, rz) [deg]（R = Rz @ Ry @ Rx の逆分解）。"""
    sy = -float(np.clip(R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-8:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def _compose_trs(
    pos: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    scale: tuple[float, float, float],
) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    R = _euler_zyx_matrix(rot_deg)
    S = np.array([scale[0], scale[1], scale[2]], dtype=np.float64)
    M[:3, :3] = R * S[None, :]
    M[:3, 3] = np.array(pos, dtype=np.float64)
    return M


def _decompose_trs(M: np.ndarray, label: str = "matrix") -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """4x4 同次変換行列 -> (pos, rot_deg, scale)。退化行列は SceneGraphError。"""
    A = np.asarray(M, dtype=np.float64)
    if A.shape != (4, 4) or not np.isfinite(A).all():
        raise SceneGraphError(f"{label}: 有効な 4x4 行列ではありません")
    L = A[:3, :3]
    sx = float(np.linalg.norm(L[:, 0]))
    sy = float(np.linalg.norm(L[:, 1]))
    sz = float(np.linalg.norm(L[:, 2]))
    if min(sx, sy, sz) < 1e-12:
        raise SceneGraphError(f"{label}: 退化したスケール（ほぼ0）が含まれています")
    R = np.column_stack([L[:, 0] / sx, L[:, 1] / sy, L[:, 2] / sz])
    if float(np.linalg.det(R)) < 0.0:
        sx = -sx
        R[:, 0] = -R[:, 0]
    pos = (float(A[0, 3]), float(A[1, 3]), float(A[2, 3]))
    rot_deg = _matrix_to_euler_zyx(R)
    return pos, rot_deg, (sx, sy, sz)


class Node:
    """シーングラフの1ノード。

    Args:
        id: ノード一意ID（空でない文字列）。
        parent: 親ノードID（ルートは None）。
        pos: 親空間での位置 (x, y, z) [m]。`follow_parent=False` の場合は世界位置。
        rot_deg: 回転角 (rx, ry, rz) [deg]。合成順 R = Rz @ Ry @ Rx。
        scale: スケール (sx, sy, sz)（スカラー指定可）。
        follow_parent: False のとき親が移動・回転しても世界変換を固定する。
        tags: 任意のラベル文字列リスト。
    """

    def __init__(
        self,
        id: str,
        parent: str | None = None,
        pos=(0.0, 0.0, 0.0),
        rot_deg=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        follow_parent: bool = True,
        tags: Iterable[str] | None = None,
    ):
        if not isinstance(id, str) or not id.strip():
            raise SceneGraphError(f"ノードIDは空でない文字列が必要です（値: {id!r}）")
        if parent is not None and (not isinstance(parent, str) or not parent.strip()):
            raise SceneGraphError(f"node[{id}].parent: None または空でない文字列が必要です（値: {parent!r}）")
        if not isinstance(follow_parent, bool):
            raise SceneGraphError(f"node[{id}].follow_parent: 真偽値が必要です（値: {follow_parent!r}）")
        self.id = id
        self.parent = parent
        self.pos = _vec3(pos, f"node[{id}].pos")
        self.rot_deg = _vec3(rot_deg, f"node[{id}].rot_deg")
        self.scale = _vec3(scale, f"node[{id}].scale", nonzero=True)
        self.follow_parent = follow_parent
        self.tags = [str(t) for t in tags] if tags is not None else []

    def local_matrix(self) -> np.ndarray:
        return _compose_trs(self.pos, self.rot_deg, self.scale)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "parent": self.parent,
            "pos": list(self.pos),
            "rot_deg": list(self.rot_deg),
            "scale": list(self.scale),
            "follow_parent": bool(self.follow_parent),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Node":
        if not isinstance(data, dict):
            raise SceneGraphError("Node データは JSON オブジェクトが必要です")
        if "id" not in data:
            raise SceneGraphError("Node データに 'id' がありません")
        return cls(
            id=data["id"],
            parent=data.get("parent"),
            pos=data.get("pos", (0.0, 0.0, 0.0)),
            rot_deg=data.get("rot_deg", (0.0, 0.0, 0.0)),
            scale=data.get("scale", (1.0, 1.0, 1.0)),
            follow_parent=data.get("follow_parent", True),
            tags=data.get("tags"),
        )


class SceneGraph:
    """親子関係を持つ決定論的シーングラフ（世界座標系: 右手系 +Z上, 単位 m）。"""

    def __init__(self, nodes: Iterable[Node] | None = None):
        self._nodes: dict[str, Node] = {}
        self._order: list[str] = []
        if nodes is not None:
            for node in nodes:
                self._insert_raw(node)
            self.validate()

    def _insert_raw(self, node: Node) -> None:
        if not isinstance(node, Node):
            raise SceneGraphError("Node インスタンスを指定してください")
        if node.id in self._nodes:
            raise SceneGraphError(f"ノードID '{node.id}' が重複しています")
        self._nodes[node.id] = node
        self._order.append(node.id)

    def add(self, node: Node) -> Node:
        """ノードを追加する。重複IDは即座に SceneGraphError。"""
        self._insert_raw(node)
        return node

    def get(self, node_id: str) -> Node:
        if node_id not in self._nodes:
            raise SceneGraphError(f"ノードID '{node_id}' が見つかりません")
        return self._nodes[node_id]

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    @property
    def ids(self) -> list[str]:
        return list(self._order)

    def children(self, node_id: str | None) -> list[Node]:
        """指定親ID（None はルート）の直下子ノード一覧を追加順で返す。"""
        if node_id is not None and node_id not in self._nodes:
            raise SceneGraphError(f"ノードID '{node_id}' が見つかりません")
        return [self._nodes[nid] for nid in self._order if self._nodes[nid].parent == node_id]

    def remove(self, node_id: str, *, cascade: bool = False) -> list[str]:
        """ノードを削除する。子がいる場合 cascade=False なら SceneGraphError。"""
        if node_id not in self._nodes:
            raise SceneGraphError(f"ノードID '{node_id}' が見つかりません")
        kids = self.children(node_id)
        if kids and not cascade:
            names = ", ".join(k.id for k in kids)
            raise SceneGraphError(f"ノード '{node_id}' には子ノード [{names}] が残っているため削除できません")
        removed: list[str] = []
        if cascade:
            for k in kids:
                removed.extend(self.remove(k.id, cascade=True))
        del self._nodes[node_id]
        self._order.remove(node_id)
        removed.append(node_id)
        return removed

    def validate(self) -> None:
        """重複ID・未定義親ID・自己参照・循環参照・不正変換値を開始前に全検査する。"""
        if len(self._order) != len(set(self._order)):
            seen: set[str] = set()
            for nid in self._order:
                if nid in seen:
                    raise SceneGraphError(f"ノードID '{nid}' が重複しています")
                seen.add(nid)
        for nid in self._order:
            node = self._nodes[nid]
            _vec3(node.pos, f"node[{nid}].pos")
            _vec3(node.rot_deg, f"node[{nid}].rot_deg")
            _vec3(node.scale, f"node[{nid}].scale", nonzero=True)
            if node.parent is not None:
                if node.parent == nid:
                    raise SceneGraphError(f"ノード '{nid}' が自分自身を親に参照しています（自己参照）")
                if node.parent not in self._nodes:
                    raise SceneGraphError(
                        f"ノード '{nid}' の親ID '{node.parent}' が存在しません"
                    )

        # 3色DFSで2段/3段/N段サイクルを検出
        state: dict[str, int] = {}  # 0=未訪問, 1=探索中, 2=完了
        for start in self._order:
            if state.get(start, 0) == 2:
                continue
            path: list[str] = []
            cur: str | None = start
            while cur is not None:
                st = state.get(cur, 0)
                if st == 2:
                    break
                if st == 1:
                    idx = path.index(cur)
                    cycle = " -> ".join(path[idx:] + [cur])
                    raise SceneGraphError(f"循環参照（サイクル）を検出しました: {cycle}")
                state[cur] = 1
                path.append(cur)
                cur = self._nodes[cur].parent
            for nid in path:
                state[nid] = 2

    def local_matrix(self, node_id: str) -> np.ndarray:
        return self.get(node_id).local_matrix()

    def world_matrix(self, node_id: str) -> np.ndarray:
        """ノードの世界座標 4x4 同次変換行列を返す。

        `follow_parent=False` のノードは親の移動・回転・拡大縮の影響を受けず自身の変換を世界変換として返す。
        """
        node = self.get(node_id)
        M = node.local_matrix()
        cur = node
        visited = {node.id}
        while cur.parent is not None and cur.follow_parent:
            if cur.parent not in self._nodes:
                raise SceneGraphError(f"ノード '{cur.id}' の親ID '{cur.parent}' が存在しません")
            if cur.parent in visited:
                raise SceneGraphError(f"循環参照を検出しました: {cur.id} -> {cur.parent}")
            visited.add(cur.parent)
            parent_node = self._nodes[cur.parent]
            M = parent_node.local_matrix() @ M
            cur = parent_node
        return M

    def world_pos(self, node_id: str) -> np.ndarray:
        """ノードの世界位置 (3,) [m] を返す。"""
        return self.world_matrix(node_id)[:3, 3].copy()

    def world_pose(self, node_id: str) -> dict:
        """ノードの世界位置・オイラー回転(度)・スケール・4x4行列を辞書で返す。"""
        M = self.world_matrix(node_id)
        pos, rot_deg, scale = _decompose_trs(M, label=f"world_pose[{node_id}]")
        return {
            "id": node_id,
            "pos": pos,
            "rot_deg": rot_deg,
            "scale": scale,
            "matrix": M,
        }

    def set_transform(
        self,
        node_id: str,
        *,
        pos=None,
        rot_deg=None,
        scale=None,
    ) -> Node:
        """ノードの局所変換を更新する（`follow_parent=False` の場合は世界変換）。"""
        node = self.get(node_id)
        if pos is not None:
            node.pos = _vec3(pos, f"node[{node_id}].pos")
        if rot_deg is not None:
            node.rot_deg = _vec3(rot_deg, f"node[{node_id}].rot_deg")
        if scale is not None:
            node.scale = _vec3(scale, f"node[{node_id}].scale", nonzero=True)
        return node

    def detach(self, node_id: str, keep_world: bool = True) -> Node:
        """親リンクを解除しルート化する。keep_world=True で世界姿勢を維持。"""
        node = self.get(node_id)
        if node.parent is None:
            return node
        if keep_world:
            W = self.world_matrix(node_id)
            pos, rot_deg, scale = _decompose_trs(W, label=f"detach[{node_id}]")
            node.pos = pos
            node.rot_deg = rot_deg
            node.scale = scale
        node.parent = None
        return node

    def reparent(
        self,
        node_id: str,
        new_parent: str | None,
        keep_world: bool = True,
    ) -> Node:
        """親ノードを付け替える。循環や未定義親は状態を変えずに SceneGraphError。"""
        node = self.get(node_id)
        if new_parent is not None:
            if new_parent == node_id:
                raise SceneGraphError(f"ノード '{node_id}' を自分自身の子にはできません")
            if new_parent not in self._nodes:
                raise SceneGraphError(f"付け替え先の親ID '{new_parent}' が存在しません")
            # 循環チェック
            cur: str | None = new_parent
            while cur is not None:
                if cur == node_id:
                    raise SceneGraphError(
                        f"循環参照になるため '{node_id}' の親を '{new_parent}' に変更できません"
                    )
                cur = self._nodes[cur].parent

        if keep_world:
            W_cur = self.world_matrix(node_id)
            if new_parent is not None and node.follow_parent:
                W_par = self.world_matrix(new_parent)
                try:
                    inv_par = np.linalg.inv(W_par)
                except np.linalg.LinAlgError as e:
                    raise SceneGraphError(f"親ノード '{new_parent}' の行列が逆変換できません") from e
                L_new = inv_par @ W_cur
            else:
                L_new = W_cur
            pos, rot_deg, scale = _decompose_trs(L_new, label=f"reparent[{node_id}]")
            node.pos = pos
            node.rot_deg = rot_deg
            node.scale = scale
        node.parent = new_parent
        return node

    def world_to_skel(self, node_id_or_pos, scale: float = 1.0, offset=None) -> np.ndarray:
        """ノード世界位置（または任意の世界点）を骨格座標へ変換（halo.core.coords 連携）。"""
        p = self.world_pos(node_id_or_pos) if isinstance(node_id_or_pos, str) else node_id_or_pos
        return coords.world_to_skel(p, scale=scale, offset=offset)

    def world_to_glb(self, node_id_or_pos, scale: float = 1.0) -> np.ndarray:
        """ノード世界位置（または任意の世界点）を GLB 座標へ変換（halo.core.coords 連携）。"""
        p = self.world_pos(node_id_or_pos) if isinstance(node_id_or_pos, str) else node_id_or_pos
        return coords.world_to_glb(p, scale=scale)

    def to_dict(self) -> dict:
        """JSON 互換辞書へ直列化する。"""
        return {
            "version": 1,
            "nodes": [self._nodes[nid].to_dict() for nid in self._order],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SceneGraph":
        """JSON 互換辞書から検証済み SceneGraph を復元する。"""
        if not isinstance(data, dict) or not isinstance(data.get("nodes"), list):
            raise SceneGraphError("SceneGraph データには 'nodes' 配列が必要です")
        nodes = [Node.from_dict(item) for item in data["nodes"]]
        return cls(nodes)

    @classmethod
    def from_legacy_placements(cls, items: Iterable[dict], *, root_id: str | None = None) -> "SceneGraph":
        """既存の配置辞書列（x/y/z/turn/scale または pos/rot_deg/scale）から SceneGraph を構築。"""
        nodes: list[Node] = []
        if root_id is not None:
            nodes.append(Node(id=root_id))
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise SceneGraphError(f"placements[{idx}]: 辞書が必要です")
            nid = item.get("id") or item.get("key") or item.get("name") or f"item_{idx}"
            parent = item.get("parent", root_id)
            if "pos" in item:
                pos = item["pos"]
            else:
                pos = (item.get("x", 0.0), item.get("y", 0.0), item.get("z", 0.0))
            if "rot_deg" in item:
                rot_deg = item["rot_deg"]
            else:
                rot_deg = (0.0, 0.0, item.get("turn", 0.0))
            scale = item.get("scale", (1.0, 1.0, 1.0))
            follow = item.get("follow_parent", True)
            tags = item.get("tags")
            nodes.append(Node(
                id=str(nid),
                parent=parent,
                pos=pos,
                rot_deg=rot_deg,
                scale=scale,
                follow_parent=bool(follow),
                tags=tags,
            ))
        return cls(nodes)
