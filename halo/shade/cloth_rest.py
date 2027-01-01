"""静止形状の微小な自己交差を減らすオフライン用ソルバー。座標はm、深さはmm。

描画中には呼ばない。得られた補正量（戻り値 - 入力）を別工程で焼き込む前提。
"""

import numpy as np

MARGIN_MM = 0.02  # 分離面の両側に置くすき間
GROWTH_MM = 0.05  # 既存の組に許す、入力時からの深さの増加
FLIP_RATIO = 0.2  # 元の法線方向に残すべき面積と、向きの余弦の下限
MIN_GAIN_MM = 1e-3  # 組数が同じとき、採用に必要な深さの合計の減少
AHEAD = 12  # 先読みで続けて押し戻す回数
WIDTHS = (8, 32)  # 布の本来の表裏を見積もるための平滑化の回数


def _inspect(scan, V, count):
    """scan の結果を、重複のない昇順の id と深さへそろえる。"""
    ids, mm = scan(V.copy())
    ids = np.asarray(ids, dtype=np.int64).ravel()
    mm = np.asarray(mm, dtype=np.float64).ravel()
    if len(ids) != len(mm):
        raise ValueError("scan の id と深さの数が違います")
    if not np.isfinite(mm).all() or np.any(mm < 0):
        raise ValueError("scan の深さが不正です")
    if len(ids) and (ids.min() < 0 or ids.max() >= count * count):
        raise ValueError("scan の id が範囲外です")
    i, j = np.divmod(ids, max(count, 1))
    unique, inverse = np.unique(np.minimum(i, j) * count + np.maximum(i, j), return_inverse=True)
    depth = np.zeros(len(unique))
    np.maximum.at(depth, inverse.ravel(), mm)
    return unique, depth


class _Spent(Exception):
    """検査回数の上限に達した。"""


def _planes(A, B, normals_only, side=None):
    """各組の最小移動方向 n と分離面 c。A は n・x >= c、B は n・x <= c を目指す。

    side があれば、A を B に対して side の側へ動かす軸だけから選ぶ。
    """
    ea = np.roll(A, -1, axis=1) - A
    eb = np.roll(B, -1, axis=1) - B
    na = np.cross(ea[:, 0], ea[:, 1])
    nb = np.cross(eb[:, 0], eb[:, 1])
    axes = [na, nb]
    if not normals_only:
        axes += [np.cross(ea[:, p], eb[:, q]) for p in range(3) for q in range(3)]
        # 同一平面に近い組のための、面内の辺の法線
        axes += [np.cross(na, ea[:, p]) for p in range(3)]
        axes += [np.cross(nb, eb[:, p]) for p in range(3)]
    axes = np.stack(axes, axis=1)
    # 単位や面の大きさに左右されないよう、辺の長さに対する比で退化軸を除く
    size = np.maximum(np.linalg.norm(ea, axis=2).max(1), np.linalg.norm(eb, axis=2).max(1))
    power = np.array([2, 2] + ([] if normals_only else [2] * 9 + [3] * 6))
    length = np.linalg.norm(axes, axis=2)
    valid = length > 1e-6 * size[:, None] ** power
    axes = axes / np.where(valid, length, 1.0)[:, :, None]
    # 原点から離れた座標での桁落ちを避け、組ごとの中心から測る
    center = (A.mean(1) + B.mean(1)) / 2
    pa = np.einsum("nax,nvx->nav", axes, A - center[:, None])
    pb = np.einsum("nax,nvx->nav", axes, B - center[:, None])
    plus = pb.max(2) - pa.min(2)
    minus = pa.max(2) - pb.min(2)
    if side is None:
        positive = plus <= minus
    else:
        positive = np.einsum("nax,nx->na", axes, side) >= 0
    amount = np.where(valid, np.where(positive, plus, minus), np.inf)
    best = amount.argmin(1)
    row = np.arange(len(A))
    positive = positive[row, best]
    n = axes[row, best] * np.where(positive, 1.0, -1.0)[:, None]
    qa = np.einsum("nx,nvx->nv", n, A - center[:, None])
    qb = np.einsum("nx,nvx->nv", n, B - center[:, None])
    c = (qa.min(1) + qb.max(1)) / 2 + np.einsum("nx,nx->n", n, center)
    return n, c, np.isfinite(amount[row, best])


def _cap(D, limit):
    length = np.linalg.norm(D, axis=1)
    return D * np.minimum(1.0, limit / np.maximum(length, 1e-300))[:, None]


class _Mesh:
    """溶接点を1つの自由度として扱い、補正の候補を作って安全側へ戻す。"""

    def __init__(self, V, tri, weld, limit):
        self.V = V
        self.tri = tri
        self.group = np.unique(weld, return_inverse=True)[1].ravel()
        self.size = int(self.group.max(initial=-1)) + 1
        self.corner = self.group[tri]
        # 出力の型で丸めても上限を超えないだけの余裕を引く
        eps = np.finfo(V.dtype).eps * float(np.abs(V).max(initial=0)) * 2
        self.limit = max(0.0, limit - eps)
        edges = np.vstack([self.corner[:, [0, 1]], self.corner[:, [1, 2]], self.corner[:, [2, 0]]])
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        edges = edges[edges[:, 0] != edges[:, 1]]
        self.edges = np.vstack([edges, edges[:, ::-1]])
        self.degree = np.maximum(np.bincount(self.edges[:, 0], minlength=self.size), 1)
        self.normal = self._normals(V)
        self.area = np.linalg.norm(self.normal, axis=1)
        T = V[tri].astype(np.float64)
        longest = np.linalg.norm(np.roll(T, -1, axis=1) - T, axis=2).max(1, initial=0)
        # 入力の時点で潰れている面は、向きを定義できないので判定しない
        self.checked = self.area > 1e-9 * np.maximum(longest, 1e-12) ** 2

    def broad(self, count):
        """面ごとの中心を、周囲へならした形で求める。局所の突き抜けに左右されない。"""
        size = np.maximum(np.bincount(self.group, minlength=self.size), 1)[:, None]
        P = self._sum(self.group, self.V.astype(np.float64)) / size
        for _ in range(count):
            P = (P + self._sum(self.edges[:, 0], P[self.edges[:, 1]]) / self.degree[:, None]) / 2
        return P[self.corner].mean(1)

    def regions(self, moving):
        """動く点だけでつながる範囲の番号。最小番号を繰り返し伝える。"""
        label = np.arange(self.size)
        a, b = self.edges[(moving[self.edges[:, 0]] & moving[self.edges[:, 1]])].T
        while True:
            fresh = label.copy()
            np.minimum.at(fresh, a, label[b])
            fresh = fresh[fresh]
            if np.array_equal(fresh, label):
                return label
            label = fresh

    def _normals(self, V):
        T = V[self.tri].astype(np.float64)
        return np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])

    def place(self, D):
        """出力と同じ型の頂点。検査も必ずこの丸め後の値で行う。"""
        return (self.V + D[self.group]).astype(self.V.dtype)

    def flipped(self, V):
        n = self._normals(V)
        dot = np.einsum("nx,nx->n", n, self.normal)
        size = np.linalg.norm(n, axis=1)
        bad = (dot < FLIP_RATIO * self.area**2) | (dot < FLIP_RATIO * self.area * size)
        return np.flatnonzero(bad & self.checked)

    def _sum(self, index, values):
        return np.stack(
            [np.bincount(index, weights=values[:, k], minlength=self.size) for k in range(3)], axis=1
        )

    def propose(self, D, ids, normals_only, smooth, centers=None):
        """全ての分離面を溶接点ごとの半空間とみなし、はみ出した点だけを押し戻す。"""
        i, j = np.divmod(ids, len(self.tri))
        now = self.place(D).astype(np.float64)
        side = None if centers is None else centers[i] - centers[j]
        n, c, valid = _planes(now[self.tri[i]], now[self.tri[j]], normals_only, side)
        i, j, n, c = i[valid], j[valid], n[valid], c[valid]
        ga, gb = self.corner[i], self.corner[j]
        # 両方の面が共有する溶接点は、どちら側へも動かさない
        same = ga[:, :, None] == gb[:, None, :]
        keep = np.concatenate([~same.any(2).ravel(), ~same.any(1).ravel()])
        g = np.concatenate([ga.ravel(), gb.ravel()])[keep]
        direction = np.concatenate([np.repeat(n, 3, axis=0), np.repeat(-n, 3, axis=0)])[keep]
        level = np.concatenate([np.repeat(c, 3), np.repeat(-c, 3)])[keep] + MARGIN_MM * 1e-3
        corner = np.concatenate([self.tri[i].ravel(), self.tri[j].ravel()])[keep]
        lack = level - np.einsum("nx,nx->n", direction, now[corner])
        E = D.copy()
        for _ in range(24):
            rest = lack - np.einsum("nx,nx->n", direction, (E - D)[g])
            hit = rest > 1e-9
            if not hit.any():
                break
            count = np.maximum(np.bincount(g[hit], minlength=self.size), 1)
            E += self._sum(g[hit], direction[hit] * rest[hit, None]) / count[:, None]
            E = _cap(E, self.limit)
        step = E - D
        if smooth:
            # 押した点は固定し、周囲だけをなだらかに追従させる
            fixed = np.linalg.norm(step, axis=1) > 1e-9
            for _ in range(smooth):
                mean = self._sum(self.edges[:, 0], step[self.edges[:, 1]]) / self.degree[:, None]
                step = np.where(fixed[:, None], step, 0.9 * mean)
        return _cap(D + step, self.limit) - D


def _ahead(mesh, scan, D, ids, centers, smooth):
    """表裏を固定して押し戻しを続け、組が最も少ない途中の形への移動量を返す。

    突き抜けた部分の境目は、内側へ縮む途中で必ず別の面に移る。途中の新しい組は
    ここでは許し、最後の形だけを _repair で入力と比べる。
    """
    E, best = D, None
    for _ in range(AHEAD):
        step = mesh.propose(E, ids, True, smooth, centers)
        while len(bad := mesh.flipped(mesh.place(E + step))):
            g = np.unique(mesh.corner[bad])
            if not step[g].any():
                break
            step[g] = 0
        if len(bad) or np.linalg.norm(step, axis=1).max() < 1e-8:
            break
        E = E + step
        ids, mm = _inspect(scan, mesh.place(E), len(mesh.tri))
        score = len(ids), float(mm.sum())
        if best is None or score < best[0]:
            best = score, E
        if not len(ids):
            break
    return None if best is None else best[1] - D


def _repair(mesh, scan, D, step, reference, current, regional=False):
    """反転・新しい組・悪化した組の点だけを現在の位置へ戻しながら検査する。

    regional なら、突き抜けを途中で切らないよう、つながった範囲ごと戻す。
    """
    alpha = np.ones(mesh.size)
    label = mesh.regions(np.linalg.norm(step, axis=1) > 1e-7) if regional else None
    strikes = np.zeros(mesh.size, dtype=int)
    ref_ids, ref_mm = reference
    ceiling = current[1].max(initial=0)

    def retreat(faces):
        g = np.unique(mesh.corner[faces])
        if regional:
            alpha[np.isin(label, label[g])] = 0.0
            return
        strikes[g] += 1
        alpha[g] = np.where(strikes[g] >= 2, 0.0, alpha[g] * 0.5)

    for _ in range(12):
        while True:
            E = D + step * alpha[:, None]
            V = mesh.place(E)
            bad = mesh.flipped(V)
            # 触れた点が全て現在の位置なら、これ以上は戻せない
            if not len(bad) or not alpha[mesh.corner[bad]].any():
                break
            retreat(bad)
        if len(bad) or np.array_equal(V, mesh.place(D)):
            return None
        ids, mm = _inspect(scan, V, len(mesh.tri))
        at = np.minimum(np.searchsorted(ref_ids, ids), len(ref_ids) - 1)
        known = ref_ids[at] == ids
        allowed = np.minimum(ref_mm[at] + GROWTH_MM, ceiling)
        wrong = ids[~known | (mm > allowed + 1e-9)]
        if not len(wrong):
            return E, V, (ids, mm)
        retreat(np.concatenate(np.divmod(wrong, len(mesh.tri))))
    return None


def _score(state):
    return len(state[0]), float(state[1].sum())


def _improves(before, after):
    """組数も深さの合計も増えず、どちらかが減ったか。最大の深さは _repair が守る。"""
    a, b = _score(before), _score(after)
    if b[0] > a[0] or b[1] > a[1] + 1e-9:
        return False
    return b[0] < a[0] or b[1] <= a[1] - MIN_GAIN_MM


def _trials(mesh, scan, D, reference, current, centers):
    """候補を段階ごとに作る。前の段階で改善したら、後の段階は調べない。"""

    def ahead():
        for center in centers:
            for smooth in (4, 0):
                step = _ahead(mesh, scan, D, current[0], center, smooth)
                if step is not None:
                    yield _repair(mesh, scan, D, step, reference, current, True)

    def local(scale):
        for normals_only in (False, True):
            for smooth in (0, 4):
                step = mesh.propose(D, current[0], normals_only, smooth) * scale
                yield _repair(mesh, scan, D, step, reference, current)

    return ahead(), local(1.0), local(0.35)


def solve(V, tri, weld, scan, limit_mm=1.5, *, rounds=20, max_scans=600):
    """補正後の頂点を返す。入力は書き換えず、改善できなければ入力の写しを返す。

    V: (N, 3) の頂点(m)。tri: (M, 3) の頂点番号。weld: 長さNの溶接番号か None。
    scan(V): (id, 深さmm)。id は i * len(tri) + j。
    limit_mm: 各点の、入力位置からの移動量の上限。rounds: 採用する反復の上限。
    max_scans: scan を呼ぶ回数の上限。達したら、その時点で最良の形を返す。

    採用のたびに、組数・最大の深さ・深さの合計のどれも増えないことを確かめる。
    最初の検査に無かった組は1つも許さない。戻り値は scan で検査した配列そのもの。
    """
    V = np.array(V)
    if V.dtype not in (np.float32, np.float64):
        V = V.astype(np.float64)
    tri = np.asarray(tri)
    if V.ndim != 2 or V.shape[1] != 3 or not np.isfinite(V).all():
        raise ValueError("V は有限の (N, 3) 配列にしてください")
    if tri.ndim != 2 or tri.shape[1] != 3 or not np.issubdtype(tri.dtype, np.integer):
        raise ValueError("tri は整数の (M, 3) 配列にしてください")
    tri = tri.astype(np.int64)
    if len(tri) and (tri.min() < 0 or tri.max() >= len(V)):
        raise ValueError("tri の頂点番号が範囲外です")
    weld = np.arange(len(V)) if weld is None else np.asarray(weld).ravel()
    if len(weld) != len(V):
        raise ValueError("weld は頂点と同じ数にしてください")
    if not np.isfinite(limit_mm) or limit_mm < 0:
        raise ValueError("limit_mm は0以上の有限値にしてください")
    if not len(tri) or limit_mm == 0:
        return V

    calls = 0

    def counted(P):
        nonlocal calls
        if calls >= max_scans:
            raise _Spent
        calls += 1
        return scan(P)

    mesh = _Mesh(V, tri, weld, limit_mm * 1e-3)
    reference = current = _inspect(scan, V, len(tri))
    calls = 1
    if not len(current[0]):
        return V
    centers = [mesh.broad(count) for count in WIDTHS]
    D = np.zeros((mesh.size, 3))
    result = V
    for _ in range(rounds):
        best = None
        try:
            for tier in _trials(mesh, counted, D, reference, current, centers):
                for trial in tier:
                    if trial is None or not _improves(current, trial[2]):
                        continue
                    if best is None or _score(trial[2]) < _score(best[2]):
                        best = trial
                    if not len(trial[2][0]):
                        break
                if best is not None:
                    break
        except _Spent:
            pass
        if best is None:
            break
        D, result, current = best
        if not len(current[0]) or calls >= max_scans:
            break
    return result
