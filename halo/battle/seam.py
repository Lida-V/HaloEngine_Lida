# Copyright (c) 2026 Lida
"""剣の袖付け。袖と上着で共有する縁を、胸の座標で一緒に動かす。"""
import numpy as np
from scipy.spatial import cKDTree

from ..move.tools import ss5


def border(part):
    """UVで分かれた点をまとめ、一枚の面にだけ使われる辺を探す。"""
    v, first, ids = np.unique(part.V, axis=0, return_index=True, return_inverse=True)
    ids = ids.ravel()
    t = ids[part.T]
    edges = np.concatenate([t[:, [i, (i+1) % 3]] for i in range(3)])
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    ix = np.unique(edges[count == 1])
    return v[ix], first[ix], ids


def copies(ids, points):
    table = np.full(ids.max()+1, -1)
    table[ids[points]] = np.arange(len(points))
    at = np.flatnonzero(table[ids] >= 0)
    return at, table[ids[at]]


def find(r, sleeve, sides, unit):
    """肩の近くで互いに最近の縁だけを採る。縫い目のない袖には触れない。"""
    rig = r.rig
    v, first, ids = border(sleeve.part)
    if not len(v):
        return
    tree = cKDTree(v)
    tops = {a for a, zone, kind in r.names if zone == "胴" and kind == "服"}
    for top in r.surfaces:
        if top is sleeve or top.weights is None or top.part.name not in tops:
            continue
        u, second, other = border(top.part)
        if not len(u):
            continue
        d, j = cKDTree(u).query(v)
        same = (d < .0001*unit) & (tree.query(u)[1][j] == np.arange(len(v)))
        for side in sides:
            arm = rig.i["UpperArm."+side]
            elbow = rig.i["Forearm."+side]
            length = np.linalg.norm(rig.H[arm]-rig.H[elbow])
            near = np.linalg.norm(v-rig.H[arm], axis=1) < .80*length
            i = np.flatnonzero(same & near)
            if len(i) < 8 or np.ptp(v[i, 2]) < .25*length:
                continue
            yield top, side, first[i], second[j[i]], copies(ids, first[i]), copies(other, second[j[i]])


def bind(r, unit):
    """補正キーを補間しても縁が離れないよう、袖口側の部品に上着の4骨を写す。"""
    from ..modeling.weights import output_skin
    changed = False
    for sf in r.surfaces:
        sides = [sd for sd in "LR" if (sf.part.name, "袖."+sd) in r.wide]
        if not sides or sf.weights is None:
            continue
        for top, _, _, j, (at, index), _ in find(r, sf, sides, unit):
            source = output_skin(top.part, r.rig.i)
            current = output_skin(sf.part, r.rig.i)
            if all(np.array_equal(x[at], y[j[index]]) for x, y in zip(current, source)):
                continue
            sf.part.fitted_skin = tuple(x.copy() for x in current)
            for x, y in zip(sf.part.fitted_skin, source):
                x[at] = y[j[index]]
            changed = True
    return changed


def bands(rig, side, parts, skin=None):
    """肘から先と胴の中央へ滑らかに弱める。肌では肩の位置で両方を混ぜる。"""
    shoulder, elbow = (rig.H[rig.i[j+"."+side]] for j in ("UpperArm", "Forearm"))
    length = np.linalg.norm(elbow-shoulder)
    sign = 1 if side == "L" else -1
    for role, part in enumerate(parts):
        y = sign*part.V[:, 1]
        h = (part.V[:, 2]-shoulder[2])/length
        cuff = 1-ss5(.69, .98, (y-sign*shoulder[1])/length)
        chest = ss5(-1.40, -.99, h)*ss5(0, .23, y/length)
        indent = None
        if role == 0:
            gain, arm = cuff*(y > 0), 1.
        elif part is not skin:
            gain, arm = chest*(1-ss5(.21, .36, h)), 0.
        else:
            # 袖付けの上端は脇より肘に近い。肩の丸みが布を抜けないよう、上腕へ少し寄せる。
            gain = chest*cuff*(1-ss5(.21, .36, h))
            along = (y-sign*shoulder[1])/length
            depth = .36+.34*ss5(-.14, .06, h)
            indent = depth*ss5(-.18, .09, along)*(1-ss5(.42, .73, along))*ss5(-.40, -.05, h)
            arm = ss5(-.14, .14, along-.34*ss5(-.35, .05, h))
        at = np.flatnonzero(gain > 0)
        shaping = None
        if indent is not None:
            # 腕の通り道は縫い目の中心から肘へ向ける。肘より先は動かさない。
            root = ss5(-.04, .215, along)*(1-ss5(.50, .785, along))
            root *= ss5(-.70, -.57, h)*(1-ss5(.22, .32, h))
            shaping = along[at], indent[at], root[at]
        yield at, gain[at], arm if np.isscalar(arm) else arm[at], shaping


def close(points, weights, pair, sign, shoulder, elbow):
    """腕が胸を横切るときは縫い目を前へ向け、脇では布の厚みを残して押す。"""
    i, j, left, right = pair
    seam = (points[0][i]+points[1][j])*.5
    length = np.linalg.norm(elbow-shoulder)
    direction = (elbow-shoulder)/length
    swing = ss5(.1, .99, direction[0])*ss5(-.7, .3, -direction[1]*sign)
    normal = np.array([.10+.61*swing, sign, -.12+.15*direction[2]])
    normal /= np.linalg.norm(normal)
    center = shoulder+length*np.array([.145, .046*sign, -.29])
    origin = seam.mean(0)*.66+center*.34

    def push(t):
        # 最大値で切ると、ひだが全部同じ平面につぶれる。
        width = .081*length
        return width*np.logaddexp(0, (.012*length-t)/width)*(1-ss5(1.5, 3., t/width))

    for x, (at, gain, arm, shaping) in zip(points, weights):
        if shaping is not None:
            along, indent, root = shaping
            axis = shoulder+np.outer(along, elbow-shoulder)
            x[at] += (axis-x[at])*indent[:, None]
        t = (x[at]-origin)@normal
        x[at] += np.outer(gain*(arm*push(t)-(1-arm)*push(-t)), normal)
        if shaping is not None:
            center = seam.mean(0)
            center -= normal*((center-origin)@normal)
            path = elbow-center
            a = x[at]-center
            cross = np.outer(a@normal, path/max(path@normal, .26*length))-a
            cross -= np.outer(cross@normal, normal)
            x[at] += root[:, None]*(.40*cross+.023*length*normal)
    target = seam-np.outer((seam-origin)@normal, normal)
    for x, (at, index) in zip(points, (left, right)):
        x[at] = target[index]
    return origin, normal


def elbow_band(rig, side, part):
    a, b = (rig.H[rig.i[j+"."+side]] for j in ("UpperArm", "Forearm"))
    # T字の肘の前側だけ。上腕側の垂れたひだは、押すと胸元を抜ける。
    x, y, z = ((part.V-b)/np.linalg.norm(b-a)).T
    along = y if side == "L" else -y
    weight = ss5(-.36, -.245, along)*(1-ss5(.37, .51, along))
    weight *= ss5(-.05, .15, x)
    weight *= 1-(1-ss5(-.24, -.06, z))*(1-ss5(-.235, -.135, along))
    at = np.flatnonzero(weight > 0)
    return at, weight[at], 1-ss5(-.17, 0., along[at])


def bend(cloth, band, shoulder, elbow, hand, plane=None):
    """肘の内側。腕から頂点が離れていても、反対側の点との間の面が腕を切る。"""
    at, weight, root = band
    upper, lower = shoulder-elbow, hand-elbow
    length = np.linalg.norm(upper)
    fore = np.linalg.norm(lower)
    if min(length, fore) < 1e-7:
        return
    u, v = upper/length, lower/fore
    # 二等分線を高さとし、両腕の内側の接線より奥に布を置く。
    sine = np.linalg.norm(v-u)*.5
    cosine = np.linalg.norm(v+u)*.5
    if min(sine, cosine) < 1e-6:
        return
    bisect, across = (u+v)/(2*cosine), (v-u)/(2*sine)
    p = (cloth[at]-elbow)/length
    h, q, z = p@bisect, abs(p@across), abs(p@np.cross(bisect, across))
    depth = np.clip((.172+cosine*q)/sine-h, 0., .372)
    depth *= ss5(-.029, .069, h)*(1-ss5(.149, .24, z))*(1-ss5(.315, .48, q))
    depth *= weight*(1-ss5(.985, 1., sine))*ss5(.01, .12, sine)
    # 振りかぶると内側が頭を向く。肩より上では通常の袖のゆとりに戻す。
    depth *= 1-ss5(.23, .685, -u[2])
    delta = np.outer(length*depth, bisect)
    if plane is not None:
        # 胸の前で剣を受けると二等分線が上着を向く。今回押し込む分だけを
        # 縫い目の面で止め、肘の内側で腕に戻らないよう面に沿って後ろへ逃がす。
        origin, normal = plane
        over = .012*length-(cloth[at]+delta-origin)@normal
        back = normal*normal[0]-np.array([1., 0., 0.])
        amount = np.maximum(0., np.minimum(over, -(delta@normal)))
        delta += np.outer(root*amount, normal+.5*back)
    cloth[at] += delta

