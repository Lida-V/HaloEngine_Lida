# Copyright (c) 2026 Lida
"""元モデル差し替え時の安全なID再対応（rebind）。標準ライブラリと NumPy のみで動作する。"""
from copy import deepcopy
import math
import re
import numpy as np
from .history import edge

_VERTEX_ID_RE = re.compile(r"^v\d+$")
_FACE_ID_RE = re.compile(r"^f\d+$")
_EDGE_ID_RE = re.compile(r"^e\((v\d+),(v\d+)\)$")

_KIND_LABEL = {
    "vertex": "頂点",
    "edge": "辺",
    "face": "面",
}


def _check_tolerances(pos_tol, normal_tol, area_tol):
    if isinstance(pos_tol, bool) or not isinstance(pos_tol, (int, float)) or not math.isfinite(pos_tol) or pos_tol < 0:
        raise ValueError(f"pos_tol は0以上の有限数値が必要です: {pos_tol!r}")
    if (
        isinstance(normal_tol, bool)
        or not isinstance(normal_tol, (int, float))
        or not math.isfinite(normal_tol)
        or not -1.0 <= normal_tol <= 1.0
    ):
        raise ValueError(f"normal_tol は -1.0〜1.0 の有限数値が必要です: {normal_tol!r}")
    if isinstance(area_tol, bool) or not isinstance(area_tol, (int, float)) or not math.isfinite(area_tol) or area_tol < 0:
        raise ValueError(f"area_tol は0以上の有限数値が必要です: {area_tol!r}")


def _face_geom(pts):
    """多角形の重心・単位法線・面積を Newell 法で求める（三角・四角・多角形対応）。"""
    center = pts.mean(axis=0)
    nxt = np.roll(pts, -1, axis=0)
    nvec = np.cross(pts, nxt).sum(axis=0)
    norm = float(np.linalg.norm(nvec))
    area = 0.5 * norm
    normal = nvec / norm if norm > 1e-15 else np.zeros(3, dtype=float)
    return center, normal, area


class _SurfaceIndex:
    """Surface から論理頂点・辺・面の幾何および位相索引を1回だけ構築する。"""

    def __init__(self, surface):
        coords = np.asarray(surface.values[:, :3], dtype=float)
        self.v_pos = {}
        for i, vid in enumerate(surface.ids):
            if vid not in self.v_pos:
                self.v_pos[vid] = coords[i]

        used = set()
        for f in surface.faces:
            for slot in f:
                used.add(surface.ids[slot])
        self.active_vids = sorted(used)
        if self.active_vids:
            self.active_vpos = np.stack([self.v_pos[v] for v in self.active_vids], axis=0)
        else:
            self.active_vpos = np.zeros((0, 3), dtype=float)

        self.edges = surface.edges()

        self.face_ids = list(surface.fid)
        self.faces = {}
        self.face_vsets = {}
        self.faces_by_vset = {}
        centers = []
        normals = []
        areas = []
        for fid, f in zip(surface.fid, surface.faces):
            self.faces[fid] = f
            vset = frozenset(surface.ids[slot] for slot in f)
            self.face_vsets[fid] = vset
            self.faces_by_vset.setdefault(vset, []).append(fid)
            c, n, a = _face_geom(coords[list(f)])
            centers.append(c)
            normals.append(n)
            areas.append(a)
        if centers:
            self.face_centers = np.stack(centers, axis=0)
            self.face_normals = np.stack(normals, axis=0)
            self.face_areas = np.asarray(areas, dtype=float)
        else:
            self.face_centers = np.zeros((0, 3), dtype=float)
            self.face_normals = np.zeros((0, 3), dtype=float)
            self.face_areas = np.zeros(0, dtype=float)
        self.face_index = {fid: i for i, fid in enumerate(self.face_ids)}


class _Rebinder:
    """単一の (old_surface, new_surface) 対に対する再対応器。"""

    def __init__(self, old_surface, new_surface, *, pos_tol=1e-4, normal_tol=0.95, area_tol=0.25):
        _check_tolerances(pos_tol, normal_tol, area_tol)
        self.old = _SurfaceIndex(old_surface)
        self.new = _SurfaceIndex(new_surface)
        self.pos_tol = float(pos_tol)
        self.normal_tol = float(normal_tol)
        self.area_tol = float(area_tol)
        self._v_cache = {}

    def match_vertex(self, vid):
        """論理頂点IDを再対応し (status, new_id_or_None, reason, candidates) を返す。"""
        if vid in self._v_cache:
            return self._v_cache[vid]
        if vid not in self.old.v_pos:
            res = ("missing", None, "旧モデルに頂点が存在しません", [])
            self._v_cache[vid] = res
            return res
        if len(self.new.active_vids) == 0:
            res = ("missing", None, "新モデルに有効な頂点がありません", [])
            self._v_cache[vid] = res
            return res
        pos = self.old.v_pos[vid]
        dists = np.linalg.norm(self.new.active_vpos - pos, axis=1)
        hits = np.flatnonzero(dists <= self.pos_tol)
        if len(hits) == 0:
            nearest_idx = int(np.argmin(dists))
            res = (
                "missing",
                None,
                f"許容距離 {self.pos_tol:g} m 以内に一致する頂点がありません"
                f"（最近傍 {self.new.active_vids[nearest_idx]}: {float(dists[nearest_idx]):.6g} m）",
                [],
            )
        elif len(hits) > 1:
            order = hits[np.argsort(dists[hits], kind="stable")]
            cands = [self.new.active_vids[int(i)] for i in order]
            preview = ", ".join(cands[:8])
            res = (
                "ambiguous",
                None,
                f"許容距離 {self.pos_tol:g} m 以内に {len(cands)} 個の頂点候補があります（{preview}）",
                cands,
            )
        else:
            res = ("ok", self.new.active_vids[int(hits[0])], "", [self.new.active_vids[int(hits[0])]])
        self._v_cache[vid] = res
        return res

    def match_edge(self, key, va, vb):
        """初期辺ID e(va,vb) を再対応し (status, new_id_or_None, reason, candidates) を返す。"""
        norm_old = edge(va, vb)
        if norm_old not in self.old.edges:
            return ("missing", None, f"旧モデルに辺 {norm_old} が存在しません", [])
        st_a, new_a, rsn_a, cands_a = self.match_vertex(va)
        st_b, new_b, rsn_b, cands_b = self.match_vertex(vb)
        if st_a == "ambiguous" or st_b == "ambiguous":
            parts = []
            cands = []
            if st_a == "ambiguous":
                parts.append(f"端点 {va}: {rsn_a}")
                cands.extend(cands_a)
            if st_b == "ambiguous":
                parts.append(f"端点 {vb}: {rsn_b}")
                cands.extend(cands_b)
            return ("ambiguous", None, " / ".join(parts), cands)
        if st_a == "missing" or st_b == "missing":
            parts = []
            if st_a == "missing":
                parts.append(f"端点 {va}: {rsn_a}")
            if st_b == "missing":
                parts.append(f"端点 {vb}: {rsn_b}")
            return ("missing", None, " / ".join(parts), [])
        if new_a == new_b:
            return ("ambiguous", None, f"両端が同じ新頂点 {new_a} に対応し辺が縮退しました", [new_a])
        new_key = edge(new_a, new_b)
        if new_key not in self.new.edges:
            return ("missing", None, f"新モデルに辺 {new_key} が存在しません（切断または接続変更）", [])
        return ("ok", new_key, "", [new_key])

    def match_face(self, fid):
        """初期面ID f* を再対応し (status, new_id_or_None, reason, candidates) を返す。"""
        if fid not in self.old.face_index:
            return ("missing", None, "旧モデルに面が存在しません", [])
        # (1) 位相一致：全頂点が一意に対応し、新面に同一論理頂点集合の面が一意に存在する
        old_vset = self.old.face_vsets[fid]
        mapped_vids = []
        all_unique = True
        for vid in old_vset:
            st, new_vid, _, _ = self.match_vertex(vid)
            if st != "ok":
                all_unique = False
                break
            mapped_vids.append(new_vid)
        if all_unique:
            new_vset = frozenset(mapped_vids)
            if len(new_vset) == len(old_vset):
                topo_hits = self.new.faces_by_vset.get(new_vset, [])
                if len(topo_hits) == 1:
                    return ("ok", topo_hits[0], "", [topo_hits[0]])
                if len(topo_hits) > 1:
                    preview = ", ".join(topo_hits[:8])
                    return (
                        "ambiguous",
                        None,
                        f"同一論理頂点集合の新面が {len(topo_hits)} 件重複しています（{preview}）",
                        list(topo_hits),
                    )
        # (2) 幾何一致：重心距離・法線内積・面積比許容内の一意候補
        if len(self.new.face_ids) == 0:
            return ("missing", None, "新モデルに有効な面がありません", [])
        idx = self.old.face_index[fid]
        old_c = self.old.face_centers[idx]
        old_n = self.old.face_normals[idx]
        old_a = float(self.old.face_areas[idx])
        if old_a <= 1e-15:
            return ("missing", None, "旧面の面積が退化しており幾何照合できません", [])
        dists = np.linalg.norm(self.new.face_centers - old_c, axis=1)
        dots = self.new.face_normals @ old_n
        rel_area = np.abs(self.new.face_areas - old_a) / old_a
        mask = (
            (dists <= self.pos_tol)
            & (dots >= self.normal_tol)
            & (self.new.face_areas > 1e-15)
            & (rel_area <= self.area_tol)
        )
        hits = np.flatnonzero(mask)
        if len(hits) == 1:
            nid = self.new.face_ids[int(hits[0])]
            return ("ok", nid, "", [nid])
        if len(hits) > 1:
            order = hits[np.argsort(dists[hits], kind="stable")]
            cands = [self.new.face_ids[int(i)] for i in order]
            preview = ", ".join(cands[:8])
            return (
                "ambiguous",
                None,
                f"重心・法線・面積の許容内に {len(cands)} 個の面候補があります（{preview}）",
                cands,
            )
        nearest_idx = int(np.argmin(dists))
        return (
            "missing",
            None,
            f"位相・幾何ともに一致する面がありません"
            f"（最近傍 {self.new.face_ids[nearest_idx]}: 距離 {float(dists[nearest_idx]):.6g} m, "
            f"法線内積 {float(dots[nearest_idx]):.4f}, 面積差 {float(rel_area[nearest_idx]):.4f}）",
            [],
        )

    def rebind_list(self, ids):
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            raise ValueError("ids は空でない文字列IDの配列が必要です")
        out_ids = []
        mapping = {}
        ambiguous = []
        missing = []
        derived = []
        seen_derived = set()
        for key in ids:
            if _VERTEX_ID_RE.match(key):
                kind = "vertex"
                status, new_id, reason, candidates = self.match_vertex(key)
            elif _FACE_ID_RE.match(key):
                kind = "face"
                status, new_id, reason, candidates = self.match_face(key)
            else:
                m = _EDGE_ID_RE.match(key)
                if m is not None:
                    kind = "edge"
                    status, new_id, reason, candidates = self.match_edge(key, m.group(1), m.group(2))
                else:
                    # v*/e(v*,v*)/f* 以外の派生IDは初期入力ではないためそのまま保持
                    out_ids.append(key)
                    if key not in seen_derived:
                        seen_derived.add(key)
                        derived.append(key)
                    continue
            if status == "ok":
                mapping[key] = new_id
                out_ids.append(new_id)
            else:
                entry = {
                    "id": key,
                    "kind": kind,
                    "reason": reason,
                    "candidates": candidates,
                }
                if status == "ambiguous":
                    ambiguous.append(entry)
                else:
                    missing.append(entry)
                out_ids.append(key)
        return dict(
            ok=not ambiguous and not missing,
            ids=out_ids,
            mapping=mapping,
            ambiguous=ambiguous,
            missing=missing,
            derived=derived,
        )


def _format_failures(ambiguous, missing):
    lines = []
    for label, items in (("曖昧", ambiguous), ("欠落", missing)):
        for item in items:
            kind_jp = _KIND_LABEL.get(item.get("kind"), item.get("kind", "要素"))
            where = f"操作 {item['step']}（#{item['index'] + 1}） " if "step" in item else ""
            lines.append(f"- [{label}] {where}{kind_jp}ID '{item['id']}': {item['reason']}")
    return "\n".join(lines)


def rebind_ids(old_surface, new_surface, ids, *, pos_tol=1e-4, normal_tol=0.95, area_tol=0.25):
    """旧SurfaceのID列を新Surfaceへ再対応する。

    - 頂点ID（v*）: 最近傍距離 <= pos_tol かつ一意（2位も pos_tol 以内なら ambiguous）
    - 辺ID（e(va,vb)）: 両端が一意に対応し、新モデルに edge(va',vb') が実在する場合のみ確定
    - 面ID（f*）: (1) 同一論理頂点集合の一意面、または (2) 重心距離・法線内積・面積比許容内の一意面
    - 派生ID（上記以外）: そのまま保持し derived に記録
    """
    rebinder = _Rebinder(old_surface, new_surface, pos_tol=pos_tol, normal_tol=normal_tol, area_tol=area_tol)
    return rebinder.rebind_list(ids)


def rebind_steps(old_surface, new_surface, steps, *, pos_tol=1e-4, normal_tol=0.95, area_tol=0.25, strict=True):
    """操作列 steps 内の各 ids を非破壊で再対応し、結果とレポート辞書を返す。

    strict=True で ambiguous または missing が1件でもある場合は、部分適用せず日本語 ValueError を送出する。
    """
    if not isinstance(steps, list):
        raise ValueError("steps は操作辞書の配列が必要です")
    rebinder = _Rebinder(old_surface, new_surface, pos_tol=pos_tol, normal_tol=normal_tol, area_tol=area_tol)
    new_steps = deepcopy(steps)
    mapping = {}
    ambiguous = []
    missing = []
    derived = []
    seen_derived = set()

    for i, step in enumerate(new_steps):
        if not isinstance(step, dict):
            raise ValueError(f"steps[{i}] は辞書が必要です")
        if "ids" not in step:
            continue
        step_label = step.get("id", f"steps[{i}]")
        res = rebinder.rebind_list(step["ids"])
        step["ids"] = res["ids"]
        mapping.update(res["mapping"])
        for item in res["ambiguous"]:
            ambiguous.append(dict(step=step_label, index=i, **item))
        for item in res["missing"]:
            missing.append(dict(step=step_label, index=i, **item))
        for key in res["derived"]:
            if key not in seen_derived:
                seen_derived.add(key)
                derived.append(key)

    ok = not ambiguous and not missing
    if strict and not ok:
        detail = _format_failures(ambiguous, missing)
        raise ValueError(
            f"元モデル差し替えのID再対応に失敗しました（曖昧 {len(ambiguous)} 件、欠落 {len(missing)} 件）。"
            f"部分適用は行いません:\n{detail}"
        )
    return dict(
        ok=ok,
        steps=new_steps,
        mapping=mapping,
        ambiguous=ambiguous,
        missing=missing,
        derived=derived,
    )
