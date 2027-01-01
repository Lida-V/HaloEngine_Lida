# Copyright (c) 2026 Lida
"""UVの切れ目（同一論理頂点IDに複数物理スロット）を保ったまま結合・面取りを行う。"""
import math
import numpy as np


def _edge(a, b):
    a, b = sorted((a, b))
    return f"e({a},{b})"


def _build_edges(faces, ids):
    result = {}
    for i, f in enumerate(faces):
        n = len(f)
        for j, a in enumerate(f):
            b = f[(j + 1) % n]
            key = _edge(ids[a], ids[b])
            result.setdefault(key, []).append((i, a, b))
    return result


def _cap_uvs(anchor_uv, order_ids, known_uvs, anchor_id):
    """キャップ面の連続した2D UV座標を基準UV島内で構築する。"""
    m = len(order_ids)
    result = {}
    known_indices = [k for k, bid in enumerate(order_ids) if bid in known_uvs]
    for k in known_indices:
        bid = order_ids[k]
        result[bid] = known_uvs[bid].copy()
    if len(known_indices) == m:
        return result

    vecs = [known_uvs[order_ids[k]] - anchor_uv for k in known_indices]
    radii = [float(np.linalg.norm(v)) for v in vecs]
    valid = [r for r in radii if r > 1e-12]
    if not valid or len(known_indices) < 2:
        # 基準島で方向が決まらない場合は既知UVの平均または基準点を使う。
        fallback = (
            np.mean([known_uvs[order_ids[k]] for k in known_indices], axis=0)
            if known_indices
            else anchor_uv.copy()
        )
        for bid in order_ids:
            result.setdefault(bid, fallback.copy())
        return result

    def ang(v):
        return math.atan2(float(v[1]), float(v[0]))

    def signed_delta(v0, v1):
        cross = float(v0[0] * v1[1] - v0[1] * v1[0])
        dot = float(v0[0] * v1[0] + v0[1] * v1[1])
        return math.atan2(cross, dot)

    # 基準島で最初に見つかる2点間の回転方向から、キャップ全体の回転符号を決める。
    k_start = known_indices[0]
    k_next = known_indices[1]
    v_start = known_uvs[order_ids[k_start]] - anchor_uv
    v_next = known_uvs[order_ids[k_next]] - anchor_uv
    orient = signed_delta(v_start, v_next)
    if abs(orient) < 1e-9:
        orient = 1.0
    sign = 1.0 if orient >= 0.0 else -1.0

    # 連続した欠損区間ごとに両端の角度・半径の間を等間隔に補間する。
    for pos, ka in enumerate(known_indices):
        kb = known_indices[(pos + 1) % len(known_indices)]
        steps = (kb - ka) % m
        if steps <= 1:
            continue
        va = known_uvs[order_ids[ka]] - anchor_uv
        vb = known_uvs[order_ids[kb]] - anchor_uv
        ra = float(np.linalg.norm(va))
        rb = float(np.linalg.norm(vb))
        if ra <= 1e-12 or rb <= 1e-12:
            r_avg = float(np.mean(valid))
            a0 = ang(va) if ra > 1e-12 else (ang(vb) if rb > 1e-12 else 0.0)
            span = sign * 2.0 * math.pi * (steps / m)
            ra = rb = r_avg
        else:
            a0 = ang(va)
            a1 = ang(vb)
            if sign > 0:
                span = (a1 - a0) % (2.0 * math.pi)
                if span < 1e-9:
                    span = 2.0 * math.pi
            else:
                span = -((a0 - a1) % (2.0 * math.pi))
                if abs(span) < 1e-9:
                    span = -2.0 * math.pi
        for s in range(1, steps):
            t = s / steps
            theta = a0 + span * t
            r = ra * (1.0 - t) + rb * t
            bid = order_ids[(ka + s) % m]
            result[bid] = anchor_uv + np.array([math.cos(theta) * r, math.sin(theta) * r], dtype=anchor_uv.dtype)
    return result


def merge_seam(surface, keys):
    """論理辺 e(x, y) を中点へ縮める。UV継ぎ目では反対島のスロットを残し論理IDのみ統合する。"""
    old_ids = surface.ids
    if len(keys) != 2 or not set(keys).issubset(old_ids):
        raise ValueError("merge は隣接する2頂点を指定してください")
    x, y = sorted(keys)
    old_edges = surface.edges()
    edge_key = _edge(x, y)
    if edge_key not in old_edges:
        raise ValueError("隣接した2頂点を指定してください")
    edge_rows = old_edges[edge_key]
    if len(edge_rows) > 2:
        raise ValueError(f"{edge_key}: 三面以上の辺は結合できません")

    slots_x = [i for i, k in enumerate(old_ids) if k == x]
    slots_y = [i for i, k in enumerate(old_ids) if k == y]
    rep_x, rep_y = slots_x[0], slots_y[0]

    # 同一面上で辺 (s_x, s_y) を直接共有する同一UV島の対応を収集する。
    sy_to_sx = {}
    sx_to_sy = {}
    face_pair = {}
    for fi, u, w in edge_rows:
        sx, sy = (u, w) if old_ids[u] == x else (w, u)
        sy_to_sx.setdefault(sy, set()).add(sx)
        sx_to_sy.setdefault(sx, set()).add(sy)
        face_pair[fi] = (sx, sy)

    # 先に面と論理ID・検証を完了させ、異常時は surface を変更しない。
    out, keep, dropped_fids = [], [], []
    for i, f in enumerate(surface.faces):
        if i in face_pair:
            fsx, fsy = face_pair[i]
            row = [fsx if s == fsy else s for s in f]
        else:
            row = [
                next(iter(sy_to_sx[s])) if (s in sy_to_sx and len(sy_to_sx[s]) == 1) else s
                for s in f
            ]
        row = tuple(s for h, s in enumerate(row) if s != row[h - 1])
        if len(row) >= 3:
            out.append(row)
            keep.append(i)
        else:
            dropped_fids.append(surface.fid[i])
    if not out:
        raise ValueError("結合後に面が重複または消失します")

    kept_slots = {s for f in out for s in f}
    new_ids = list(old_ids)
    for s in slots_y:
        if s in kept_slots:
            new_ids[s] = x

    for f in out:
        if len({new_ids[s] for s in f}) != len(f):
            raise ValueError("結合後に同一論理頂点を重複して含む面があります")
    if len({frozenset(new_ids[s] for s in f) for f in out}) != len(out):
        raise ValueError("結合後に面が重複または消失します")

    new_edges = _build_edges(out, new_ids)
    for rows in new_edges.values():
        if len(rows) > 2 or (len(rows) == 2 and new_ids[rows[0][1]] == new_ids[rows[1][1]]):
            raise ValueError("結合後に三面以上の辺または向きの不一致があります")

    # 座標・重み・表情差は論理代表 x, y の中点を全対象スロットへ設定（番号は詰めない）。
    mid_val = surface.values[[rep_x, rep_y]].mean(0)
    for s in slots_x:
        surface.values[s] = mid_val
    for s in slots_y:
        surface.values[s] = mid_val

    # 浮動小数点属性（UV等）は同一UV島の対応ペアごとに中点平均化する。
    for val in surface.data.values():
        if val.dtype.kind != "f":
            continue
        snap = val.copy()
        for sx, sys in sx_to_sy.items():
            group = [sx] + sorted(sys)
            avg = snap[group].mean(0)
            val[sx] = avg
            for sy in sys:
                if len(sy_to_sx[sy]) == 1:
                    val[sy] = avg

    # 履歴（children）を更新する。
    for fid in dropped_fids:
        surface.children[fid] = ()
    for key, rows in old_edges.items():
        _, u, w = rows[0]
        if y in (old_ids[u], old_ids[w]):
            z = old_ids[w if old_ids[u] == y else u]
            surface.children[key] = () if z == x else (_edge(x, z),)
    surface.children[y] = (x,)

    surface.ids = new_ids
    surface.faces = out
    surface.mat = surface.mat[keep]
    surface.fid = [surface.fid[i] for i in keep]


def bevel_seam(surface, key, fraction, label):
    """閉じた論理頂点の角を各辺の同じ比率で切り、UV継ぎ目を保ったまま切り口面を張る。"""
    if type(fraction) not in (int, float) or not np.isfinite(fraction) or not 0 < fraction < 0.5:
        raise ValueError("bevel は0より大きく0.5未満の fraction が必要です")
    old_ids = surface.ids
    slots_a = [i for i, k in enumerate(old_ids) if k == key]
    if not slots_a:
        raise ValueError("bevel は存在する1頂点を指定してください")

    # 継ぎ目がない場合（単一スロット）は既存挙動と完全一致させる。
    if len(slots_a) == 1:
        a = slots_a[0]
        ring, hits = {}, []
        for i, f in enumerate(surface.faces):
            if a not in f:
                continue
            j = f.index(a)
            nxt = f[(j + 1) % len(f)]
            prv = f[j - 1]
            if nxt in ring or prv in ring.values():
                raise ValueError(f"{key}: 非多様体の角です")
            ring[nxt] = prv
            hits.append((i, j))
        if len(hits) < 3 or len(ring) != len(hits) or set(ring) != set(ring.values()):
            raise ValueError(f"{key}: 閉じた角ではありません")
        order = [min(ring)]
        for _ in range(len(ring) - 1):
            order.append(ring[order[-1]])
        if len(set(order)) != len(ring):
            raise ValueError(f"{key}: 不連続な角です")
        slots = {b: len(old_ids) + j for j, b in enumerate(order)}
        new = [f"{label}.{key}.{old_ids[b]}" for b in order]
        for b, k in zip(order, new):
            surface.children[_edge(key, old_ids[b])] = (_edge(k, old_ids[b]),)
        surface.children[key] = tuple(new)

        def blend(data):
            return (1 - fraction) * data[a] + fraction * data[order]

        for k, d in surface.data.items():
            extra = blend(d).astype(d.dtype) if d.dtype.kind == "f" else d[[a] * len(order)]
            surface.data[k] = np.concatenate((d, extra))
        surface.values = np.concatenate((surface.values, blend(surface.values)))
        surface.ids.extend(new)
        for i, j in hits:
            f = surface.faces[i]
            surface.faces[i] = f[:j] + (slots[f[j - 1]], slots[f[(j + 1) % len(f)]]) + f[j + 1:]
        surface.faces.append(tuple(slots[b] for b in order))
        surface.fid.append(f"{label}.cap")
        surface.mat = np.append(surface.mat, surface.mat[hits[0][0]])
        return

    # 継ぎ目がある場合: 論理隣接頂点IDで閉じた輪（ファン）を整列する。
    slots_a_set = set(slots_a)
    ring, prev_seen, hits = {}, set(), []
    for i, f in enumerate(surface.faces):
        found = [j for j, s in enumerate(f) if s in slots_a_set]
        if not found:
            continue
        if len(found) > 1:
            raise ValueError(f"{key}: 同一面に同じ論理頂点が重複しています")
        j = found[0]
        a_s = f[j]
        prv_s = f[j - 1]
        nxt_s = f[(j + 1) % len(f)]
        prv_id = old_ids[prv_s]
        nxt_id = old_ids[nxt_s]
        if prv_id == key or nxt_id == key:
            raise ValueError(f"{key}: 長さのない辺を含む角です")
        if nxt_id in ring or prv_id in prev_seen:
            raise ValueError(f"{key}: 非多様体の角です")
        ring[nxt_id] = prv_id
        prev_seen.add(prv_id)
        hits.append((i, j, a_s, prv_s, nxt_s, prv_id, nxt_id))

    if len(hits) < 3 or len(ring) != len(hits) or set(ring) != prev_seen:
        raise ValueError(f"{key}: 閉じた角ではありません")
    order_ids = [min(ring)]
    for _ in range(len(ring) - 1):
        order_ids.append(ring[order_ids[-1]])
    if len(set(order_ids)) != len(ring):
        raise ValueError(f"{key}: 不連続な角です")

    # 辺 (a_s, b_s) ごとに物理スロットを生成する（同一UV島は共有、別UV島は別スロット）。
    n0 = len(old_ids)
    pair_slots = {}
    new_ids = []
    new_values = []
    new_data = {k: [] for k in surface.data}

    rep_a = slots_a[0]
    rep_b = {}
    for _, _, a_s, prv_s, nxt_s, prv_id, nxt_id in hits:
        rep_b.setdefault(prv_id, prv_s)
        rep_b.setdefault(nxt_id, nxt_s)

    def add_corner(a_s, b_s, b_id):
        pair = (a_s, b_s)
        if pair in pair_slots:
            return pair_slots[pair]
        idx = n0 + len(new_ids)
        pair_slots[pair] = idx
        new_ids.append(f"{label}.{key}.{b_id}")
        new_values.append((1 - fraction) * surface.values[rep_a] + fraction * surface.values[rep_b[b_id]])
        for k, d in surface.data.items():
            if d.dtype.kind == "f":
                new_data[k].append(((1 - fraction) * d[a_s] + fraction * d[b_s]).astype(d.dtype))
            else:
                new_data[k].append(d[a_s])
        return idx

    # 各面の角の補間スロットを登録する（決定論的な輪順で作成）。
    hit_by_nxt = {h[6]: h for h in hits}
    for bid in order_ids:
        _, _, a_s, prv_s, nxt_s, prv_id, nxt_id = hit_by_nxt[bid]
        add_corner(a_s, nxt_s, nxt_id)
        add_corner(a_s, prv_s, prv_id)

    # キャップ面の連続UVスロットを決める（基準a_sが最多のUV島から再利用し、不足分だけ補完）。
    slot_neighbors = {}
    for _, _, a_s, prv_s, nxt_s, prv_id, nxt_id in hits:
        nb = slot_neighbors.setdefault(a_s, {})
        nb[nxt_id] = nxt_s
        nb[prv_id] = prv_s
    anchor_a = max(slot_neighbors, key=lambda s: (len(slot_neighbors[s]), -s))
    anchor_nb = slot_neighbors[anchor_a]

    cap_slots = {}
    missing_bids = []
    for bid in order_ids:
        if bid in anchor_nb:
            cap_slots[bid] = pair_slots[(anchor_a, anchor_nb[bid])]
        else:
            missing_bids.append(bid)

    if missing_bids:
        # 不足分は基準島の連続UVで専用物理スロットを追加する。
        synth_data = {}
        for k, d in surface.data.items():
            if d.dtype.kind != "f":
                synth_data[k] = {bid: d[anchor_a] for bid in missing_bids}
            elif k.lower() == "uv" and d.ndim == 2 and d.shape[1] == 2:
                known_uvs = {
                    bid: ((1 - fraction) * d[anchor_a] + fraction * d[b_s]).astype(d.dtype)
                    for bid, b_s in anchor_nb.items()
                }
                full_uvs = _cap_uvs(d[anchor_a], order_ids, known_uvs, anchor_a)
                synth_data[k] = {bid: full_uvs[bid].astype(d.dtype) for bid in missing_bids}
            else:
                # UV以外の浮動小数点属性（頂点色等）は隣接候補の平均で連続補間する。
                all_bid_vals = {}
                for _, _, a_s, prv_s, nxt_s, prv_id, nxt_id in hits:
                    all_bid_vals.setdefault(prv_id, []).append((1 - fraction) * d[a_s] + fraction * d[prv_s])
                    all_bid_vals.setdefault(nxt_id, []).append((1 - fraction) * d[a_s] + fraction * d[nxt_s])
                synth_data[k] = {
                    bid: np.mean(all_bid_vals[bid], axis=0).astype(d.dtype) for bid in missing_bids
                }
        for bid in missing_bids:
            idx = n0 + len(new_ids)
            cap_slots[bid] = idx
            new_ids.append(f"{label}.{key}.{bid}")
            new_values.append((1 - fraction) * surface.values[rep_a] + fraction * surface.values[rep_b[bid]])
            for k in surface.data:
                new_data[k].append(synth_data[k][bid])

    logical_new = [f"{label}.{key}.{bid}" for bid in order_ids]
    for bid, new_id in zip(order_ids, logical_new):
        surface.children[_edge(key, bid)] = (_edge(new_id, bid),)
    surface.children[key] = tuple(logical_new)

    surface.values = np.concatenate((surface.values, np.asarray(new_values, dtype=surface.values.dtype)))
    for k, d in surface.data.items():
        extra = np.asarray(new_data[k], dtype=d.dtype)
        surface.data[k] = np.concatenate((d, extra))
    surface.ids.extend(new_ids)

    for i, j, a_s, prv_s, nxt_s, _, _ in hits:
        f = surface.faces[i]
        surface.faces[i] = f[:j] + (pair_slots[(a_s, prv_s)], pair_slots[(a_s, nxt_s)]) + f[j + 1:]
    surface.faces.append(tuple(cap_slots[bid] for bid in order_ids))
    surface.fid.append(f"{label}.cap")
    surface.mat = np.append(surface.mat, surface.mat[hits[0][0]])
