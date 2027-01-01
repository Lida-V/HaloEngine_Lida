# Copyright (c) 2026 Lida
"""両手の剣。骨の揺れを解いた後、袖の通りと裾の留め具を整える。"""
import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter

from ..core.geom import Tree
from ..daily.check import frames
from . import seam, weapon
from ..move.tools import exp, ss5


def finish(s, plans):
    from .check import Regions
    use = [p for name, p in plans.items() if s.fighters[name].w == "剣"]
    if not use:
        return
    regions = Regions(s)
    # 骨の重みは場面で共有する。剣以外の人物がいるときはその人物に影響させない。
    if len(use) == len(plans) and seam.bind(regions, s.base.height/1.58):
        regions = Regions(s)
        s._cleared = True
    s.base.info.setdefault("face", s.base.face.name)
    for p in use:
        fit(s, p, regions)


def fit(s, p, r):
    attached = ornaments(s, p, r)
    if attached and getattr(s, "world", None) is not None:
        refit_floor(s, p, r, attached)
    report = dict(留め具=[dict(頂点数=len(ix), 追従先=name, 頂点=i) for ix, name, i in attached], 袖={})
    p.report["衣装追従"] = report
    for sf in r.surfaces:
        sides = [sd for sd in "LR" if (sf.part.name, "袖."+sd) in r.wide]
        if not sides or sf.weights is None:
            continue
        allow = gather(s.rig, p, sf, sides)
        if allow:
            report["袖"][sf.part.name] = press(s, p, r, sf, allow)
            join(s, p, r, sf, allow, report)


def join(s, p, r, sleeve, sides, report):
    axis = s.rig.i["UpperChest"]
    unit = s.base.height/1.58
    # 上着の内側の布も同じ量だけ押す。左右の結果は部品ごとに1つのキーにまとめる。
    layers = {a for a, zone, kind in r.names if zone == "胴" and kind == "服"}
    jobs = {}
    for top, side, *pair in seam.find(r, sleeve, sides, unit):
        jobs.setdefault(top, []).append((side, pair))
        report.setdefault("袖付け", []).append(dict(側=side, 袖=sleeve.part.name, 上着=top.part.name, 点=len(pair[0])))
    for top, pairs in jobs.items():
        surfaces = [sleeve, top] + [sf for sf in r.surfaces if sf not in (sleeve, top)
                                    and sf.weights is not None and (sf.part is s.base.face or sf.part.name in layers)]
        pieces = [sf.part for sf in surfaces]
        joins = []
        for side, pair in pairs:
            bands = list(seam.bands(s.rig, side, pieces, s.base.face))
            joints = [s.rig.i[j+"."+side] for j in ("UpperArm", "Forearm", "Hand")]
            arm = seam.elbow_band(s.rig, side, sleeve.part)
            joins.append((bands, pair, 1 if side == "L" else -1, joints, arm))
        for f, (M, w) in frames(s, p, range(p.F)):
            basis = M[axis, :, :3].astype(float)

            def chest(x):
                return (x-M[axis, :, 3])@basis/s.scale**2

            before = [chest(sf.vertices(M, w)) for sf in surfaces]
            points = [v.copy() for v in before]
            for bands, pair, sign, joints, arm in joins:
                shoulder, elbow, hand = (chest(M[k, :, :3]@s.rig.H[k]+M[k, :, 3]) for k in joints)
                plane = seam.close(points, bands, pair, sign, shoulder, elbow)
                seam.bend(points[0], arm, shoulder, elbow, hand, plane)
            for sf, old, new in zip(surfaces, before, points):
                delta = new-old
                at = np.flatnonzero((abs(delta) > .000001*unit).any(1))
                if len(at):
                    _store(sf, p, f, M, at, delta[at]@basis.T)


def gather(rig, p, sf, sides):
    """前腕の長さで袖口を決める。柄の反対の手が肘へ近づく分だけ、袖口を引く。"""
    part = sf.part
    delta = np.zeros_like(part.V)
    allow = {}
    for side in sides:
        other = "R" if side == "L" else "L"
        if "Forearm."+side not in rig.i:
            continue
        i, j, k = (rig.i[n] for n in ("Forearm."+side, "Hand."+side, "Hand."+other))
        axis = rig.H[j]-rig.H[i]
        length = np.linalg.norm(axis)
        if length < 1e-6:
            continue
        axis /= length
        rel = (part.V-rig.H[i])/length
        t = rel@axis
        # 上着と袖が同じ部品でも、腕と無関係な面や肩の縫い目は動かさない。
        bones = [b for b, name in enumerate(rig.names)
                 if name.endswith("."+side) and name.startswith(("UpperArm", "Forearm", "ElbowBend"))]
        own = (np.asarray(sf.weights[:, bones].sum(1)).ravel() > .01)
        if not np.any(own & (t > .4)):
            continue
        allow[side] = ss5(-.39, -.19, t)*own
        radial = rel-np.outer(t, axis)
        radius = np.linalg.norm(radial, axis=1)
        # 手甲の厚みを残し、ひだの前後関係を反転させずに余りを寄せる。
        target = .168+.105*(radius-.168)
        fold = radial*(target/np.maximum(radius, 1e-6)-1)[:, None]
        delta += length*(ss5(-.43, -.14, t)*own)[:, None]*(fold-np.outer(.179*ss5(.25, .93, t), axis))
        m = rig.i.get("Middle1."+other, k)
        palm = (p.P[k]+p.P[m])*.5-p.P[i]
        along = np.einsum("ij,ij->i", palm, p.P[j]-p.P[i])/length**2
        key = "AFXF_Cuff_"+side+"_"+part.name
        part.keys[key] = -np.outer(.284*length*np.clip(t/.93, 0., 1.)*own, axis).astype(np.float32)
        p.w[key] = gaussian_filter1d(1-ss5(.75, .94, along), .038*p.fps, mode="nearest")
        # 通常の裾よけは袖全体を回す。戦闘用の補正と二重に掛けない。
        key = "Pose.IPC.Sleeve."+side
        if key in part.keys:
            for suffix in ("", ".Arc"):
                p.w.pop(key+suffix, None)
    if allow:
        key = "AFXF_Gather_"+part.name
        part.keys[key] = delta.astype(np.float32)
        p.w[key] = np.ones(p.F)
    return allow


def press(s, p, r, sf, allow):
    """胸の座標で上着の前面を採り、腕を包む袖を上着の外へ戻す。"""
    part = sf.part
    axis = s.rig.i["UpperChest"]
    mask = np.array([zone in ("胴", "腰") and name != part.name for name, zone, kind in r.names])
    tri = r.tri[mask[r.group]]
    if not len(tri):
        return 0
    ids, t = np.unique(tri, return_inverse=True)
    t = t.reshape(-1, 3)
    groups = []
    for j, a in enumerate(r.surfaces):
        i = ids[(ids >= r.offset[j]) & (ids < r.offset[j+1])]-r.offset[j]
        if len(i):
            groups.append((a, i))
    weight = np.maximum.reduce(list(allow.values()))
    pick = np.flatnonzero(weight > 0)
    unit = s.base.height/1.58
    step = .007*unit
    u, v = np.mgrid[-32:33, -44:20]
    orig = np.stack((np.full(u.size, .48*unit), u.ravel()*step+s.rig.H[axis, 1],
                     v.ravel()*step+s.rig.H[axis, 2]), axis=1)
    direction = np.broadcast_to([-1., 0., 0.], orig.shape).copy()
    count = 0
    flare = np.linalg.norm(part.keys["AFXF_Gather_"+part.name][pick], axis=1)
    for f, (M, w) in frames(s, p, range(p.F)):
        Q = M[axis, :, :3]/s.scale

        def chest(x):
            return (x-M[axis, :, 3])@Q/s.scale

        obj = chest(np.vstack([a.vertices(M, w)[i] for a, i in groups]))
        # 腕で上着を押した分は下の層にも渡す。左右の袖で同じ場所を二度押さない。
        offset = np.zeros(len(obj))
        for side in allow:
            j,k=(s.rig.i[n+"."+side] for n in ("Forearm","Hand"))
            elbow, hand=(chest(M[n, :, :3]@s.rig.H[n]+M[n, :, 3]) for n in (j,k))
            e = hand-elbow
            radial = obj-elbow-np.outer(np.clip((obj-elbow)@e/max(e@e, 1e-10),0.,1.),e)
            dist = np.linalg.norm(radial,axis=1)/unit
            offset = np.maximum(offset,.029*unit*(1-ss5(.006,.075,dist))*ss5(.07,.14,obj[:,0]/unit))
        offset[offset<.00002]=0
        obj[:, 0] -= offset
        start = 0
        for a, i in groups:
            y = offset[start:start+len(i)]
            start += len(i)
            if a.weights is None or not y.any():
                continue
            at = i[y>0]
            delta = -np.outer(y[y>0],M[axis,:,0])
            _store(a, p, f, M, at, delta)
        d, _ = Tree(obj, t).ray(orig, direction, .51*unit)
        grid = np.where(np.isfinite(d), .48*unit-d, -.015*unit).reshape(u.shape)
        grid = gaussian_filter(maximum_filter(grid, 5), 1.4)
        x = chest(sf.vertices(M, w)[pick])
        raw = x.copy()
        # 袖の外側のゆとりは、反対の腕と柄までの余裕がある向きへ残す。
        blade = s.rig.i[weapon.BONE]
        origin = chest(M[blade,:,:3]@s.rig.H[blade]+M[blade,:,3])
        along = (s.rig.T[blade]-s.rig.H[blade])@M[blade,:,:3].T@Q
        along /= np.linalg.norm(along)
        cap = np.full(len(x), .055*unit)
        for side, gain in allow.items():
            joints = (s.rig.i[n+"."+side] for n in ("UpperArm", "Forearm", "Hand"))
            shoulder, elbow, hand = (chest(M[n, :, :3]@s.rig.H[n]+M[n, :, 3]) for n in joints)
            which = gain[pick] > 0
            y = x[which]
            e = hand-elbow
            other = "R" if side=="L" else "L"
            o, h = (s.rig.i[n+"."+other] for n in ("Forearm","Hand"))
            a, b = (chest(M[n, :, :3]@s.rig.H[n]+M[n, :, 3]) for n in (o,h))
            radial = y-elbow-np.outer((y-elbow)@e/max(e@e, 1e-10),e)
            other_rad = y-a-np.outer(np.clip((y-a)@(b-a)/max(np.sum((b-a)**2), 1e-10),0,1),b-a)
            air = np.linalg.norm(other_rad,axis=1)-.066*unit
            gap = np.linalg.norm(y-origin-np.outer(np.clip((y-origin)@along,-.15*unit,.16*unit),along),axis=1)
            free = ss5(0,.082*unit,air)*ss5(.095*unit,.15*unit,gap)*ss5(-.008*unit,.021*unit,radial[:,0])
            y += radial*(free*np.maximum(0,flare[which]-.04*unit)*.46/np.maximum(.01*unit,np.linalg.norm(radial,axis=1)))[:,None]
            for end in (shoulder, hand):
                e = end-elbow
                at = (y-elbow)@e/max(e@e, 1e-10)
                radial = y-elbow-np.outer(np.clip(at, 0., 1.), e)
                radius = np.linalg.norm(radial, axis=1)
                gap = (.031+.003*ss5(.4, .65, at))*unit
                y += radial*(np.maximum(0., gap-radius)/np.maximum(.005*unit, radius))[:, None]
            radial = y-elbow-np.outer(np.clip((y-elbow)@e/max(e@e, 1e-10),0.,1.),e)
            cap[which] = np.clip(np.linalg.norm(radial,axis=1)-.029*unit+.85*np.maximum(radial[:,0],0.),.004*unit,.055*unit)
            x[which] = y
        a = (x[:, 1]-s.rig.H[axis, 1])/step+32
        b = (x[:, 2]-s.rig.H[axis, 2])/step+44
        h = map_coordinates(grid, [a, b], order=1, cval=-.015*unit)
        push = np.minimum(cap, np.maximum(h+.006*unit-x[:, 0], 0.)*.94)
        x[:, 0] += push*weight[pick]*ss5(.065, .11, x[:, 0]/unit)*ss5(0., .09, h/unit)
        shift = (x-raw)*weight[pick, None]
        active = (abs(shift) > .00001).any(1)
        if not active.any():
            continue
        at = pick[active]
        delta = shift[active]@M[axis, :, :3].T
        _store(sf, p, f, M, at, delta)
        count += 1
    return count


def _store(sf, p, f, M, at, delta):
    """関節の曲げで行列がつぶれても、逆変換で変位を増幅しすぎない。"""
    A = (sf.weights[at]@M.reshape(len(M), 12)).reshape(-1, 3, 4)[:, :, :3]
    local = np.zeros_like(sf.part.V, np.float32)
    local[at] = (np.linalg.pinv(A, rcond=.05)@delta[..., None])[..., 0]
    # 胸から押す分と袖付けの差分を同一コマ・同一部品で合成する。
    # 共有キー本体には触れず、この人物のこのコマの重みだけを移す。
    prefix = "AFXF_Press_"+sf.part.name+"_"
    for old in list(p.w):
        if old.startswith(prefix) and old in sf.part.keys and p.w[old][f]:
            local += sf.part.keys[old]*p.w[old][f]
            p.w[old][f] = 0.
            if not p.w[old].any():
                del p.w[old]
    key = prefix+hashlib.sha256(local).hexdigest()[:16]
    sf.part.keys[key] = local
    p.w.setdefault(key, np.zeros(p.F))[f] = 1.


def refit_floor(s, p, r, attached):
    """留め具の位置に移った小片に、腰の位置で計算した床補正を重ねない。"""
    from ..daily.cloth import _on_floor
    sf = next(a for a in r.surfaces if a.part is s.base.face)
    part = sf.part
    ids = np.concatenate([ix for ix, _, _ in attached])
    for key in list(p.w):
        if not key.startswith("AFXF_FLOOR_") or key not in part.keys:
            continue
        delta = part.keys[key].copy()
        if not delta[ids].any():
            continue
        # 同じ人物を共有する相手側のキーはそのままにする。
        delta[ids] = 0
        weights = p.w.pop(key)
        if delta.any():
            new = "AFXF_FLOOR_Kept_"+hashlib.sha256(delta).hexdigest()[:16]
            part.keys[new] = delta
            p.w[new] = p.w.get(new, 0.)+weights
    for f, (M, weights) in frames(s, p, range(p.F)):
        x = sf.vertices(M, weights)
        for ix, name, anchor in attached:
            rest = x[ix].astype(float)
            rel = rest.copy()
            rel[:, 2] -= s.world.height(rest[:, 0], rest[:, 1])
            lift = _on_floor(rel, 0.)[:, 2]
            if lift.max() <= 1e-6:
                continue
            # 布と違い、先端だけを押すと飾りが縮む。付け根を通る水平軸で全体を傾ける。
            origin = s.base.parts[name].V[anchor]
            pin = np.linalg.norm(part.V[ix]-origin, axis=1).argmin()
            arm = rest-rest[pin]
            tip = arm[lift.argmax()]
            radius = np.linalg.norm(tip)
            if radius < 1e-6:
                continue
            axis = np.cross(tip, [0., 0., 1.])
            if np.linalg.norm(axis) < 1e-7:
                axis = np.array([1., 0., 0.])
            angle = np.arcsin(np.clip((tip[2]+lift.max())/radius, -1., 1.))
            angle -= np.arcsin(np.clip(tip[2]/radius, -1., 1.))
            turn = exp(axis*(angle/np.linalg.norm(axis)))
            delta = arm@turn.T-arm
            # 段差で反対側も当たる場合は、残りだけ一体で持ち上げる。
            delta[:, 2] += max(0., (lift-delta[:, 2]).max())
            _store(sf, p, f, M, ix, delta)


def ornaments(s, p, r):
    """裾の留め具と接している独立した小片。取付点の動きと回転だけを受け取る。"""
    from scipy.spatial import cKDTree
    from ..core.geom import components
    rig = s.rig
    unit = s.base.height / 1.58
    knee = min(rig.H[rig.i["LowerLeg."+sd], 2] for sd in "LR")
    low = s.base.face
    pelvis = low.W.get("Pelvis") if low.W else None
    if pelvis is None:
        return []
    below = (low.V[:, 2] < knee) & (pelvis > .999)
    if not below.any():
        return []
    use = [i for i, (_, zone, kind) in enumerate(r.names) if zone == "裾" and kind == "服"]
    ids = np.unique(r.tri[np.isin(r.group, use)])
    if not len(ids):
        return []
    tree = cKDTree(r.rest_v[ids]/s.scale)
    v, link = np.unique(low.V, axis=0, return_inverse=True)
    label = components(len(v), link[low.T])[link]
    picked = []
    for index in np.unique(label[below]):
        ix = np.flatnonzero(label == index)
        if len(ix) < 3 or not below[ix].all() or np.ptp(low.V[ix], axis=0).max() > .09*unit:
            continue
        distances, near = tree.query(low.V[ix])
        j = distances.argmin()
        if distances[j] > .002*unit or low.V[ix[j], 2] < low.V[ix, 2].max()-.008*unit:
            continue
        pos = ids[near[j]]
        i = np.searchsorted(r.offset, pos, side="right")-1
        source = r.surfaces[i]
        if source.weights is None:
            continue
        anchor = pos-r.offset[i]
        w = source.weights[anchor].toarray()[0]
        if w.sum() < .999 or source.part is low:
            continue
        # 取付点だけで変形を測り、飾りの長さを保つ。元の骨や判定部位は変えない。
        origin = source.part.V[anchor]
        bone = rig.i["Pelvis"]
        local = []
        tip = low.V[ix[np.argmax(np.linalg.norm(low.V[ix]-origin, axis=1))]]-origin
        kicks = []
        for f, (M, keys) in frames(s, p, range(p.F)):
            B = np.einsum("i,ijk->jk", w, M)
            A = M[bone]
            point = origin.copy()
            for k, val in keys.items():
                if val and k in source.part.keys:
                    point += source.part.keys[k][anchor]*val
            center = np.linalg.solve(A[:, :3], B[:, :3]@point+B[:, 3]-A[:, 3])
            u, _, vt = np.linalg.svd(np.linalg.solve(A[:, :3], B[:, :3]))
            if np.linalg.det(u@vt) < 0:
                u[:, -1] *= -1
            # すねを後ろへ引いたとき、靴の履き口が近づいたら留め具を軸に振り出す。
            arm = u@vt@tip
            kick = np.zeros(3)
            for sd in "LR":
                foot, shin = (np.linalg.solve(A[:, :3], M[b, :, :3]@rig.H[b]+M[b, :, 3]-A[:, 3])
                              for b in (rig.i["Foot."+sd], rig.i["LowerLeg."+sd]))
                line = shin-foot
                d = center+arm-foot
                t = np.clip(d@line/max(line@line, 1e-9), 0., 1.)
                radial = d-t*line
                distance = np.linalg.norm(radial)
                if distance < .101*unit:
                    kick += np.cross(arm, radial)*min(.48, (.101*unit-distance)/max(np.linalg.norm(arm),1e-6))/max(1e-8, np.linalg.norm(arm)*distance)
            kicks.append(kick)
            local.append(np.column_stack((u@vt, center-origin)))
        data = np.stack(local)
        turn = gaussian_filter1d(kicks, .027*p.fps, axis=0, mode="nearest")
        data[:, :, :3] = exp(turn)@data[:, :, :3]-np.eye(3)
        rel = np.column_stack((low.V[ix]-origin, np.ones(len(ix))))
        for a, b in np.ndindex(3, 4):
            delta = np.zeros_like(low.V, np.float32)
            delta[ix, a] = rel[:, b]
            key = "AFXF_Trim_"+hashlib.sha256(delta).hexdigest()[:16]
            low.keys[key] = delta
            p.w[key] = data[:, a, b]
        picked.append((ix, source.part.name, int(anchor)))
    return picked
