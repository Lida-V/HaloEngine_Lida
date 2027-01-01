# Copyright (c) 2026 Lida
"""揺れた布をよける腕。肩の前後軸まわりで、手指と袖が外へ抜ける角度を求める。"""
import numpy as np
from scipy.ndimage import maximum_filter, maximum_filter1d, gaussian_filter1d
from scipy.sparse import csr_matrix
from .tools import rot, X, exp, log, ss, unit


def spread_hem(rig, columns, drive, rotations):
    """裾で隣の列が鋭く折れた所だけ曲げを分散する。腰帯側の固定と脚が押し広げた向きは保つ。"""
    if len(columns)<4: return
    roots = columns[:,0]
    parent = rig.p[roots[0]]
    if parent<0 or any(rig.p[i]!=parent for i in roots): return
    offsets = rig.H[roots]-rig.H[parent]
    order = np.argsort(np.arctan2(offsets[:,1],offsets[:,0]))
    axes = unit(np.cross([0.,0.,-1.],offsets[order]))
    axis = np.einsum("fij,nj->nfi",drive[parent],axes)
    for m in range(1,columns.shape[1]):
        if (columns[:,m]<0).any(): break
        B = rotations[order,m]
        for _ in range(2):
            left,right = (log(np.roll(B,i,axis=0) @ B.swapaxes(-2,-1)) for i in (-1,1))
            delta = .25*(left+right)
            amount = ss(np.radians(6),np.radians(18),np.linalg.norm(left+right,axis=-1))
            inward = np.minimum(0.,(delta*axis).sum(-1))
            B = exp((delta-1.4*axis*inward[...,None])*amount[...,None]) @ B
        rotations[order,m] = B


def _surface(base, bones):
    """主に指定した骨で動く頂点だけを抜き、同じ重みで全コマに使える行列にする。"""
    rig = base.rig
    rows, cols, data = [], [], []
    count = 0
    coarse = [p for p in getattr(base, "cloth_proxy", ()) if p.outer and bones.intersection(p.W)]      # 縫った服（halo/sew/sway.py）は、目の粗い外側の面で代える
    for p in coarse or base.parts.values():
        if p.name in getattr(base, "helpers", ()) or not bones.intersection(p.W):
            continue
        w = sum(v for name,v in p.W.items() if name in bones)
        u = np.flatnonzero(w >= .5)
        if not len(u): continue
        for name,weight in p.W.items():
            if name not in rig.i: continue
            j = np.flatnonzero(weight[u] > 0)
            if not len(j): continue
            i = rig.i[name]
            rows.append(np.repeat(count+j,4))
            cols.append(np.tile(i*4+np.arange(4),len(j)))
            data.append((weight[u[j],None]*np.c_[p.V[u[j]]-rig.H[i],np.ones(len(j))]).ravel())
        count += len(u)
    if not count: return None
    return csr_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(count,len(rig.names)*4))


def _angle(arm, skirt, sign, unit):
    # 肩を軸に回すと前後位置 x と軸からの距離 r は不変。近い区画のひだの外端を使う。
    cell = .012*unit
    def polar(points):
        x,y,z = points.T
        r = np.hypot(y,z)
        return np.floor(x/cell).astype(int), np.floor(r/cell).astype(int), np.arctan2(sign*y,-z), r
    u,v,b,radius = polar(arm[arm[:,2]<-.10*unit])
    facing = b>np.radians(-28)
    if not facing.any(): return 0.
    # 半径は高さの絶対値以上。腕の届く区画から前後・下へ2区画と丸めの余裕を残す。
    # 遠い裾は極座標に変換しない。残った点の判定には従来の区画番号を使う。
    sx,_,sz = skirt.T
    near = (sz<-.10*unit)&(sz>=-(v.max()+4)*cell)
    near &= (sx>=(u.min()-3)*cell)&(sx<=(u.max()+4)*cell)
    if not near.any(): return 0.
    x,r,a,_ = polar(skirt[near])
    i,j = x.min()-2,r.min()-2
    w,h = x.max()-i+3,r.max()-j+3
    use = (u>=i)&(u<i+w)&(v>=j)&(v<j+h)&facing
    if not use.any(): return 0.
    outer = np.full((w,h),-np.inf)
    np.maximum.at(outer,(x-i,r-j),a)
    limit = maximum_filter(outer,5,mode="constant",cval=-np.inf)[u[use]-i,v[use]-j]
    # 胴の前後を通るだけで、布から離れている手は動かさない。
    if not np.any(np.abs(limit-b[use])*radius[use]<2*cell): return 0.
    return np.max(limit-b[use]+.005*unit/radius[use],initial=0.)


def _smooth(need, fps):
    # 短い接触にも前後から備える。平滑化で必要角を下回らないようにする。
    width = max(1, round(.08*fps))
    upper = maximum_filter1d(need,2*width+1,mode="nearest")
    return np.maximum(need,gaussian_filter1d(upper,.065*fps,mode="nearest"))


def clear_arms(base, chains, G, pel, cuts, fps, props):
    rig = base.rig
    cloth = {n for c in chains if c["kind"]=="skirt" for n in c["bones"]}
    if not cloth or "UpperChest" not in rig.i: return {}
    skirt = _surface(base,cloth)
    if skirt is None: return {}
    D,P = rig.fk(G,pel)
    chest = D[rig.i["UpperChest"]]
    result, sides = {}, []
    for side,sign in (("L",1),("R",-1)):
        shoulder = f"UpperArm.{side}"
        if shoulder not in rig.i: continue
        own = {rig.i[shoulder]}
        for i,parent in enumerate(rig.p):
            if parent in own: own.add(i)
        arm = _surface(base,{rig.names[i] for i in own})
        if arm is not None: sides.append((side,sign,own,arm,P[rig.i[shoulder]],np.zeros(len(pel))))
    if not sides: return {}
    unit = base.height / 1.5
    for k,(start,end) in enumerate(cuts):
        if props and props[k]: continue  # 握りの拘束を優先する
        for f in range(start,end):
            M = np.concatenate((D[:,f].transpose(0,2,1),P[:,f,None,:]),axis=1).reshape(-1,3)
            fabric = skirt @ M
            for _,sign,_,arm,pivot,need in sides:
                need[f] = _angle((arm@M-pivot[f])@chest[f],(fabric-pivot[f])@chest[f],sign,unit)
        for *_,need in sides:
            if need[start:end].any(): need[start:end] = _smooth(need[start:end],fps)
    for side,sign,own,_,_,need in sides:
        if not need.any(): continue
        # 肩から先をまとめて回す。骨の長さとひじ・手首・指の相対回転は保持。
        angle = np.minimum(need,np.radians(30))
        Q = chest @ rot(X,sign*angle) @ chest.transpose(0,2,1)
        for i in own:
            n = rig.names[i]
            if n in G or n == f"UpperArm.{side}": G[n] = Q @ D[i]
        result[side] = dict(frames=int((angle>0).sum()),max_deg=round(float(np.degrees(angle.max())),3),
                            limited=int((need>angle).sum()))
    return result


class ArmGuard:
    """実時間用の軽量な腕-布クリアランス。左右の肩外転角を滑らかに補間して貫通を防ぐ。"""
    def __init__(self, base, chains, max_rows=320):
        rig = base.rig
        self.rig = rig
        self.unit = base.height / 1.5
        self.chest_i = rig.i.get("UpperChest", -1)
        self.sides = []
        self.angles = {}
        cloth = {n for c in chains if c.get("kind") == "skirt" for n in c["bones"]}
        if not cloth or self.chest_i < 0:
            self.skirt = None
            return
        self.skirt = self._thin(_surface(base, cloth), max_rows)
        if self.skirt is None: return
        for side, sign in (("L", 1), ("R", -1)):
            sh = f"UpperArm.{side}"
            if sh not in rig.i: continue
            own = {rig.i[sh]}
            for i, p in enumerate(rig.p):
                if p in own: own.add(i)
            arm = self._thin(_surface(base, {rig.names[i] for i in own}), 180)
            if arm is not None:
                self.sides.append((side, sign, rig.i[sh], sorted(own), arm))
                self.angles[side] = 0.
        # 腕と裾が参照する骨だけをひとつの疎行列でまとめて計算する。
        if self.sides:
            rows=[self.skirt]+[s[-1] for s in self.sides]
            from scipy.sparse import vstack
            self._points=vstack(rows,format='csr')
            self._ranges=np.cumsum([0]+[a.shape[0] for a in rows])

    @staticmethod
    def _thin(mat, limit):
        if mat is None or mat.shape[0] <= limit: return mat
        step = max(1, mat.shape[0] // limit)
        return mat[::step][:limit]

    def reset(self):
        for k in self.angles: self.angles[k] = 0.

    def state(self) -> dict:
        """_surface() を再実行せず復元できるベイク辞書を返す。"""
        has_skirt = self.skirt is not None
        sides_meta = [(side, int(sign), int(sh_i), [int(o) for o in own]) for side, sign, sh_i, own, _ in self.sides]
        if self.sides and hasattr(self, "_points") and hasattr(self, "_ranges"):
            p = self._points.tocsr()
            points_csr = (p.data.copy(), p.indices.copy(), p.indptr.copy(), (int(p.shape[0]), int(p.shape[1])))
            ranges = np.asarray(self._ranges).copy()
        else:
            points_csr = None
            ranges = None
        return dict(
            version=1,
            unit=float(self.unit),
            chest_i=int(self.chest_i),
            has_skirt=bool(has_skirt),
            sides_meta=sides_meta,
            points_csr=points_csr,
            ranges=ranges,
        )

    @classmethod
    def from_state(cls, rig, data) -> "ArmGuard":
        """ベイク辞書を厳密検証し、_surface() を呼ばずに復元する。"""
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("ArmGuard baked state の形式または version が不正です")
        req = {"version", "unit", "chest_i", "has_skirt", "sides_meta", "points_csr", "ranges"}
        missing = req - set(data)
        if missing:
            raise ValueError(f"ArmGuard baked state に必須キーが不足しています: {sorted(missing)}")
        unit_val = float(data["unit"])
        if not np.isfinite(unit_val) or unit_val <= 0.:
            raise ValueError(f"ArmGuard.unit が不正です: {unit_val}")
        n_bones = len(rig.names)
        chest_i = data["chest_i"]
        if isinstance(chest_i, bool) or not isinstance(chest_i, (int, np.integer)) or not (-1 <= int(chest_i) < n_bones):
            raise ValueError(f"ArmGuard.chest_i が骨数範囲外です: {chest_i}")
        chest_i = int(chest_i)
        has_skirt = data["has_skirt"]
        if not isinstance(has_skirt, bool):
            raise ValueError("ArmGuard.has_skirt は bool が必要です")
        sides_meta = data["sides_meta"]
        if not isinstance(sides_meta, (list, tuple)):
            raise ValueError("ArmGuard.sides_meta は list/tuple が必要です")
        parsed_meta = []
        for entry in sides_meta:
            if not isinstance(entry, (list, tuple)) or len(entry) != 4:
                raise ValueError("ArmGuard.sides_meta の要素は 4 要素が必要です")
            side, sign, sh_i, own = entry
            if not isinstance(side, str) or isinstance(sign, bool) or not isinstance(sign, (int, np.integer)) or int(sign) not in (-1, 1):
                raise ValueError(f"ArmGuard.sides_meta の side/sign が不正です: {entry}")
            if isinstance(sh_i, bool) or not isinstance(sh_i, (int, np.integer)) or not (0 <= int(sh_i) < n_bones):
                raise ValueError(f"ArmGuard.sh_i が骨数範囲外です: {sh_i}")
            if not isinstance(own, (list, tuple)):
                raise ValueError("ArmGuard.own は list/tuple が必要です")
            own_ids = []
            for oi in own:
                if isinstance(oi, bool) or not isinstance(oi, (int, np.integer)) or not (0 <= int(oi) < n_bones):
                    raise ValueError(f"ArmGuard.own に範囲外の骨番号があります: {oi}")
                own_ids.append(int(oi))
            parsed_meta.append((side, int(sign), int(sh_i), own_ids))

        obj = cls.__new__(cls)
        obj.rig = rig
        obj.unit = unit_val
        obj.chest_i = chest_i
        obj.skirt = True if has_skirt else None
        obj.sides = []
        obj.angles = {}

        if has_skirt and parsed_meta:
            pcsr = data["points_csr"]
            rng_raw = data["ranges"]
            if not isinstance(pcsr, (list, tuple)) or len(pcsr) != 4 or rng_raw is None:
                raise ValueError("ArmGuard points_csr / ranges が不足しています")
            cdata = np.asarray(pcsr[0])
            cidx = np.asarray(pcsr[1])
            cind = np.asarray(pcsr[2])
            shape = pcsr[3]
            if not isinstance(shape, (list, tuple)) or len(shape) != 2:
                raise ValueError("ArmGuard points_csr.shape が不正です")
            rows, cols = int(shape[0]), int(shape[1])
            if rows <= 0 or cols != n_bones * 4:
                raise ValueError(f"ArmGuard points_csr.shape が不整合です: {shape}")
            if cdata.ndim != 1 or cidx.ndim != 1 or cind.ndim != 1:
                raise ValueError("ArmGuard points_csr 配列は1次元が必要です")
            if not np.isfinite(cdata).all() or len(cdata) != len(cidx) or len(cind) != rows + 1:
                raise ValueError("ArmGuard points_csr 配列の内容または長さが不正です")
            if len(cidx) and (cidx.min() < 0 or cidx.max() >= cols):
                raise ValueError("ArmGuard points_csr.indices が範囲外です")
            ranges = np.asarray(rng_raw)
            if ranges.ndim != 1 or len(ranges) != len(parsed_meta) + 2 or not np.issubdtype(ranges.dtype, np.integer):
                raise ValueError("ArmGuard.ranges の次元または長さが不正です")
            if int(ranges[0]) != 0 or int(ranges[-1]) != rows or np.any(np.diff(ranges) < 0):
                raise ValueError("ArmGuard.ranges の単調性または端点が不正です")
            points = csr_matrix((cdata.copy(), cidx.copy(), cind.copy()), shape=(rows, cols))
            obj._points = points
            obj._ranges = ranges.copy()
            for idx, (side, sign, sh_i, own_ids) in enumerate(parsed_meta, 1):
                arm = points[int(ranges[idx]):int(ranges[idx + 1])]
                obj.sides.append((side, sign, sh_i, own_ids, arm))
                obj.angles[side] = 0.
        return obj

    def apply(self, D, P, dt):
        """1コマ分の D (骨,3,3)・P (骨,3) に肩外転を適用。戻り値 (D, P, {L/R: deg})"""
        if self.skirt is None or not self.sides: return D, P, {}
        from .live_pose import clearance
        chest = D[self.chest_i]
        M = np.concatenate((D.transpose(0, 2, 1), P[:, None, :]), axis=1).reshape(-1, 3)
        samples=self._points@M
        fabric=samples[:self._ranges[1]]
        out_deg = {}
        up_k = 1. - np.exp(-max(dt, 1e-4) * 24.)
        dn_k = 1. - np.exp(-max(dt, 1e-4) * 7.)
        for i,(side, sign, sh_i, own, arm) in enumerate(self.sides,1):
            pivot = P[sh_i]
            hand=samples[self._ranges[i]:self._ranges[i+1]]
            need = float(clearance((hand - pivot) @ chest, (fabric - pivot) @ chest, sign, self.unit, _angle))
            need = min(need, np.radians(30))
            cur = self.angles[side]
            cur += (need - cur) * (up_k if need > cur else dn_k)
            if cur < 1e-4: cur = 0.
            self.angles[side] = cur
            if cur > 0.:
                Q = chest @ rot(X, sign * cur) @ chest.T
                P[own] = pivot + (P[own]-pivot) @ Q.T
                D[own] = Q @ D[own]
            out_deg[side] = round(float(np.degrees(cur)), 3)
        return D, P, out_deg
