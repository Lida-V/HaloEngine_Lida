# Copyright (c) 2026 Lida
"""影の形の計測。面の上で解く形（カメラに左右されない。落ち影は含まない）と、描いた画像から数える形（落ち影・見え方を含む）。"""
import numpy as np
from ..core.geom import *
MID = .02   # 肌の明暗の境（描画の役割 skin と同じ）


def light(yaw, pitch):
    """光の向き（骨格の座標）。yaw 0 = 正面から、正で本人の左から"""
    y, p = np.radians(yaw), np.radians(pitch); return np.array([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), np.sin(p)])


def _group(n, E):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)), False)[1]


def surface(V, T, N, L, g=None, unit_len=1., small=.004, wrap=.6):
    """影の境目の長さ・飛び地。V,T: 計りたい面だけ。N: 法線。g: 重なった点の番号。長さは unit_len を1とする。
    飛び地：面積が small×unit_len² 以上で、縁の wrap 以上が反対の明暗に接する塊（範囲の端に接する塊は、続きが外にあるので数えない）。各側の最大の塊は除く"""
    g = np.arange(len(V)) if g is None else g; s = N @ L - MID; t = s[T]; pos = t > 0; k = pos.sum(1); cut = (k > 0) & (k < 3); C, P = T[cut], pos[cut]; odd = np.where(P.sum(1) == 1, P.argmax(1), (~P).argmax(1)); r = np.arange(len(C)); a, b, c = C[r, odd], C[r, (odd + 1) % 3], C[r, (odd + 2) % 3]; x = lambda i, j: V[i] + (V[j] - V[i]) * (s[i] / (s[i] - s[j]))[:, None]
    seg = np.linalg.norm(x(a, b) - x(a, c), axis=1); ar = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2; G = g[T]; n = g.max() + 1; lit = np.zeros(n, bool); lit[g] = s > 0; pos_of = np.zeros((n, 3)); pos_of[g] = V; E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); u, cnt = np.unique(E, axis=0, return_counts=True)
    same = lit[u[:, 0]] == lit[u[:, 1]]; c_ = _group(n, u[same]); m = c_.max() + 1; va = np.zeros(n); [np.add.at(va, G[:, q], ar / 3) for q in range(3)]; A = np.bincount(c_, va, m); of = np.zeros(m, bool); of[c_] = lit; e = u[(cnt == 1) & same]; edge = np.bincount(c_[e[:, 0]], np.linalg.norm(pos_of[e[:, 0]] - pos_of[e[:, 1]], axis=1), m); iso = np.bincount(c_[g[a]], seg, m) + np.bincount(c_[g[b]], seg, m); isl = {}
    for name, q in (("明", of), ("暗", ~of)): k = np.flatnonzero(q & (A > small * unit_len ** 2)); k = k[np.argsort(-A[k])][1:]; isl[name] = int((iso[k] > wrap * (iso[k] + edge[k])).sum())
    return dict(length=float(seg.sum() / unit_len), islands=isl["明"] + isl["暗"], islands_lit=isl["明"], islands_dark=isl["暗"], shade=float(ar[t.mean(1) <= 0].sum() / ar.sum()))


def mirror_diff(V, T, N, L):
    """左右差：左右を入れ替えた光で、鏡の位置の明暗が食い違う面積の割合。N の左右差だけでなく形の左右差も入る"""
    m = np.array([1, -1, 1.]); X = V[T].mean(1); a = unit(N[T].mean(1)); p, t = Tree(V, T).near(X * m); near = np.linalg.norm(p - X * m, axis=1) < .002; ar = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1); x = (a @ L > MID) != (a[t] @ (L * m) > MID); return float(ar[near & x].sum() / ar[near].sum())


def image(mask, unit_px, small=.004, thr=180, wrap=.6):
    """mask: (h,w,3)。範囲の外が青、光の当たる肌が白、影が暗い絵。thr: 明暗を分ける赤の値。長さは画素を unit_px で割る。飛び地の決まりは surface と同じ"""
    from scipy import ndimage as nd
    a = np.asarray(mask, float); face = nd.binary_opening(np.abs(a[..., 2] - a[..., 0]) < 60); lit = a[..., 0] > thr; q = {}; k = small * unit_px ** 2; o8 = np.ones((3, 3))
    for n, m, op in (("明", face & lit, face & ~lit), ("暗", face & ~lit, face & lit)):
        l, c = nd.label(m, o8); s = np.bincount(l.ravel()); s[0] = 0; q[n] = 0; box = nd.find_objects(l)
        for i in [i for i in np.argsort(-s)[1:] if s[i] > k]: y, x = box[i - 1]; w = np.s_[max(0, y.start - 1):y.stop + 1, max(0, x.start - 1):x.stop + 1]; z = l[w] == i; r = nd.binary_dilation(z, o8) & ~z; q[n] += int((r & op[w]).sum() > wrap * r.sum())
    ins = nd.binary_erosion(face, iterations=2); e = (((lit[1:, :-1] != lit[:-1, :-1]) & ins[1:, :-1] & ins[:-1, :-1]).sum() + ((lit[:-1, 1:] != lit[:-1, :-1]) & ins[:-1, 1:] & ins[:-1, :-1]).sum()) * np.pi / 4
    return dict(length=float(e / unit_px), islands=q["明"] + q["暗"], islands_lit=q["明"], islands_dark=q["暗"], shade=float((face & ~lit).sum() / max(1, face.sum())), face=face, lit=lit)


def image_mirror(a, b):
    """左右差：光とカメラを左右入れ替えた2枚の結果 a, b（image の戻り値）で、明暗が食い違う割合"""
    f = a["face"] & b["face"][:, ::-1]; return float((f & (a["lit"] != b["lit"][:, ::-1])).sum() / max(1, f.sum()))


def check(V0, V1, N, F, T):
    """点の移動・法線の長さ・面に対して裏を向いた角の数"""
    n = np.cross(V0[T[:, 1]] - V0[T[:, 0]], V0[T[:, 2]] - V0[T[:, 0]]); ok = np.linalg.norm(n, axis=1) > 1e-12; n = unit(n); back = lambda M: int(((np.einsum("tkj,tj->tk", M[T], n) < 0) & ok[:, None]).sum()); return dict(move_max=float(np.abs(V0 - V1).max()), length_error=float(np.abs(np.linalg.norm(N, axis=1) - 1).max()), nan=int(np.isnan(N).sum()), back_before=back(F), back_after=back(N), corners=int(ok.sum() * 3))


def face_mask(base, margin=.10):
    """base.face のうち、頭・顔の外側の面だけを選ぶ真偽配列（体や口の中・眼球の裏を除外する）。
    body と頭が1部品（std_full 等）でも、顔の飛び地や境目の長さを正しく測るために使う。"""
    from .edit import inside
    f, L = base.face, base.landmarks
    u = float(L["eye"][2] - L["chin"][2])
    z_min = float(L["chin"][2]) - margin * u
    c = f.V[f.T].mean(1)
    m = (~inside(f)) & (c[:, 2] > z_min)
    if "Head" in f.W:
        head = np.asarray(f.W["Head"])
        m &= head[f.T].mean(1) > .5
    return m


def lighting_report(base, N=None, yaws=tuple(range(-90, 91, 15)), pitches=(-30, 0, 30), extra=((-35, 42),), step_deg=3., small=.004, wrap=.6):
    """品質基準書 6章（Q30 飛び地・Q31 光3度の跳び・Q32 左右差）を、顔の外側だけの面の上で一括計測する。
    N を省くと base.face.N（無ければ形の法線）を使う。戻り値 dict(unit_len, samples, max_islands, max_jump_pct, max_mirror_pct, std_light, per_light)"""
    f, L = base.face, base.landmarks
    u = float(L["eye"][2] - L["chin"][2])
    N = normals(f.V, f.T, f.weld) if N is None else np.asarray(N, float)
    mask = face_mask(base)
    T = f.T[mask]
    if not len(T):
        raise ValueError("face_mask: 顔の外側の面が見つかりません")
    ar = np.linalg.norm(np.cross(f.V[T[:, 1]] - f.V[T[:, 0]], f.V[T[:, 2]] - f.V[T[:, 0]]), axis=1) / 2
    ar_sum = float(ar.sum())
    n_face = N[T].mean(1)
    # 鏡対称の対応を1回だけ計算（Q32 左右差）
    m_axis = np.array([1., -1., 1.])
    X = f.V[T].mean(1)
    a = unit(n_face)
    p_near, t_near = Tree(f.V, T).near(X * m_axis)
    near = np.linalg.norm(p_near - X * m_axis, axis=1) < .002
    ar_near_sum = float(ar[near].sum()) if near.any() else 1.
    # 光の角度一覧
    angles = list(extra) + [(y, p) for p in pitches for y in yaws]
    seen_ang, uniq = set(), []
    for y, p in angles:
        k = (float(y), float(p))
        if k not in seen_ang:
            seen_ang.add(k); uniq.append(k)
    per = []
    for y, p in uniq:
        L0 = light(y, p); L1 = light(y + step_deg, p)
        sf = surface(f.V, T, N, L0, f.weld, unit_len=u, small=small, wrap=wrap)
        jump = float(ar[(n_face @ L0 > MID) != (n_face @ L1 > MID)].sum() / ar_sum * 100)
        mir = float(ar[near & ((a @ L0 > MID) != (a[t_near] @ (L0 * m_axis) > MID))].sum() / ar_near_sum * 100) if near.any() else 0.
        per.append(dict(yaw=y, pitch=p, islands=sf["islands"], islands_lit=sf["islands_lit"], islands_dark=sf["islands_dark"], length=round(sf["length"], 2), shade=round(sf["shade"], 3), jump_pct=round(jump, 3), mirror_pct=round(mir, 3)))
    return dict(
        unit_len=round(u, 5),
        faces=int(len(T)),
        samples=len(per),
        max_islands=max(x["islands"] for x in per),
        max_jump_pct=max(x["jump_pct"] for x in per),
        max_mirror_pct=max(x["mirror_pct"] for x in per),
        std_light=next((x for x in per if x["yaw"] == -35. and x["pitch"] == 42.), per[0]),
        per_light=per,
    )
