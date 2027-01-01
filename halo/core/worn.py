# Copyright (c) 2026 Lida
"""人物の服と、揺れる骨の見つけ方。部品や骨の名前は使わず、骨の重みと形で見分ける。見つけられない物は notes が言葉で返す。
    python -m halo.core.worn <作品か素体>      種類の一覧と、見つからなかった物"""
import re

import numpy as np

SIDE = ("Shoulder", "UpperArm", "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little", "UpperLeg", "LowerLeg", "Foot", "Toe")
HUMAN = ("Root", "Pelvis", "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")
FACE = ("Eye", "Lid", "Lip", "Jaw", "Teeth", "Tooth", "Tongue", "Nose", "Nostril", "Brow", "Cheek", "Mouth", "Lash", "Face", "Chin")
AID = ("Axilla", "KneeBend", "ElbowBend", "CTRL", "IK", "Collider", "Twist")
LOOSE = .22         # 腕の骨の長さに対する、体に沿う布とみなす軸からの距離。これより外なら袖
SHARE = .6          # その種類とみなす、重みの割合
LONG = .035         # 揺れる列とみなす、いちばん短い長さ。背の高さに対する比
WIDE = 150          # 裾とみなす、腰のまわりの広がり 度。これより狭い物は、垂れた飾り
WRAP = 300          # 体をぐるりと包む布とみなす広がり 度
KIND = dict(top="胴の服", sleeve="袖", glove="手袋・腕に沿う布", skirt="裾", shorts="脚に沿う布", shoe="靴", hair="髪", other="そのほか")


def _group(rig):
    """骨 → 体のどこか。体の骨でなければ、いちばん近い体の骨の場所に「揺れ」を付ける"""
    zone = dict(Pelvis="腰", Hips="腰", Spine="胴", Chest="胴", UpperChest="胴", Neck="首", Head="頭", Shoulder="胴", UpperArm="腕", Forearm="前腕", UpperLeg="脚", LowerLeg="脚", Foot="足", Toe="足")
    out = {}
    for i, n in enumerate(rig.names):
        j, own = i, True
        while j >= 0:
            b = re.sub(r"\d*$", "", rig.names[j].split(".")[0]).replace("Twist", "").rstrip("0123456789")
            z = zone.get(b) or ("足" if b.startswith("Toe") else "手" if b in ("Hand", "Thumb", "Index", "Middle", "Ring", "Little") else None)
            if z:
                aid = own or rig.names[i].startswith(AID+FACE)
                out[n] = z if aid else z+"の揺れ"
                break
            j, own = rig.p[j], False
        else:
            out[n] = "腰"
    return out


def _between(rig, v):
    """股をくぐる面があるか。ズボン・下ばきは、両脚の間を布が通る。裾は通らない"""
    a, b = rig.H[rig.i["UpperLeg.L"]], rig.H[rig.i["UpperLeg.R"]]
    half = np.linalg.norm(a-b)/2
    q = v[(v[:, 2] < a[2]+.2*half) & (v[:, 2] > a[2]-4*half)]
    return int((np.linalg.norm(q[:, :2]-((a+b)/2)[:2], axis=1) < .5*half).sum()) >= 6


def kinds(base):
    """{部品の名前: top・sleeve・glove・skirt・shorts・shoe・hair・other}"""
    if getattr(base, "_worn", None) is not None:
        return base._worn
    r, g = base.rig, _group(base.rig)
    H = lambda n: r.H[r.i[n]]
    top, low = H("Pelvis")[2], H("Foot.L")[2]
    out = {}
    for p in base.parts.values():
        if not p.W or not len(p.T) or p is base.face or p.name in getattr(base, "helpers", ()) or not any(m.visible for m in p.mats):
            continue
        if any(getattr(m, "kind", "") not in ("", "skin", "hair", "cloth", "metal") for m in p.mats):       # 目・口・爪など
            continue
        u, s = np.unique(p.T), {}
        for n, w in p.W.items():
            if n in g:
                s[g[n]] = s.get(g[n], 0.)+float(np.asarray(w).ravel()[u].sum())
        t = sum(s.values())
        if t <= 0:
            continue
        s = {k: v/t for k, v in s.items()}
        of = lambda *k: sum(s.get(x, 0.) for x in k)
        v = p.V[u]
        around = lambda c: len(np.unique((np.degrees(np.arctan2(v[:, 1]-c[1], v[:, 0]-c[0]))//15).astype(int)))*15
        under = (np.percentile(v[:, 2], 2)-low)/(top-low)               # 腰を1、足首を0とした下端の高さ
        k = "other"
        if of("足") >= .45:
            k = "shoe"
        elif of("腕", "前腕", "手", "腕の揺れ", "前腕の揺れ", "手の揺れ") >= SHARE and of("手") < .5:
            far = 0.
            for sd in "LR":
                for x, y in (("UpperArm", "Forearm"), ("Forearm", "Hand")):
                    a, c = H(f"{x}.{sd}"), H(f"{y}.{sd}")
                    q = ((v-a)@(c-a))/((c-a)@(c-a))
                    m = (q > 0) & (q < 1.1) & (v[:, 1]*a[1] > 0)
                    if m.any():
                        far = max(far, float(np.percentile(np.linalg.norm(v[m]-a-q[m][:, None]*(c-a), axis=1), 90)/np.linalg.norm(c-a)))
            k = "sleeve" if far > LOOSE else "glove"
        elif of("腰", "脚", "腰の揺れ", "脚の揺れ") >= SHARE and under < .92:
            wide, legs = around(H("Pelvis")), _between(r, v)
            k = "shorts" if legs and of("脚") >= .5 and wide >= WRAP else "skirt" if wide >= (WRAP if of("脚") >= .5 else WIDE) and not (legs and of("脚") >= .5) else "other"
        elif of("頭", "頭の揺れ") >= SHARE and (of("頭の揺れ") >= .3 or around(H("Head")) >= 330 and len(u) > 500):
            k = "hair"
        elif of("胴", "腰") >= SHARE and of("胴") >= .3 and around(H("Spine")) >= WRAP:
            k = "top"
        out[p.name] = k
    base._worn = out
    return out


def covers(base, what):
    """体のその場所を覆う服の名前。what: arm 腕、trunk 胴、skirt 腰から垂れる裾。着物やワンピースのようなひと続きの服は、いくつにも入る"""
    if getattr(base, "_covers", None) is None or base._covers[0] is not kinds(base):
        r, k = base.rig, kinds(base)
        arm = [f"{n}.{sd}" for sd in "LR" for n in ("UpperArm", "Forearm")]
        out = dict(arm=[], trunk=[], skirt=[])
        for n, kind in k.items():
            p = base.parts[n]
            u = np.unique(p.T)
            v = p.V[u]
            w = lambda names: np.sum([np.zeros(len(u))]+[np.asarray(p.W[b]).ravel()[u] for b in names if b in p.W], 0)
            around = lambda q, c: len(np.unique((np.degrees(np.arctan2(q[:, 1]-c[1], q[:, 0]-c[0]))//15).astype(int)))*15 if len(q) else 0
            cloth = kind in ("top", "other") and not dangles(base, n)
            if kind in ("sleeve", "glove") or cloth and all((w([b for b in arm if b[-1] == sd]) > .5).mean() > .05 for sd in "LR"):
                out["arm"].append(n)
            if kind in ("top", "sleeve", "other") and around(v[w(("Spine", "Chest", "UpperChest")) > .8], r.H[r.i["Spine"]]) >= WRAP:
                out["trunk"].append(n)
            low = r.H[r.i["UpperLeg.L"]][2]-.25*np.linalg.norm(r.H[r.i["UpperLeg.L"]]-r.H[r.i["LowerLeg.L"]])
            if kind == "skirt" or cloth and around(v[v[:, 2] < low], r.H[r.i["Pelvis"]]) >= WRAP and not _between(r, v):
                out["skirt"].append(n)
        base._covers = k, out
    return base._covers[1][what]


def dangles(base, name):
    """小さい塊がいくつも垂れた飾りか（房・鎖・玉）。布は大きい塊なので、ならない"""
    from .geom import components, weld
    p = base.parts[name]
    if kinds(base).get(name, "other") != "other":
        return False
    u, s = np.unique(p.T), weld(p.V)
    c = components(s.max()+1, s[p.T])[s][u]
    tall = float(np.ptp(np.r_[base.rig.H, base.rig.T][:, 2]))
    size = [float(np.ptp(p.V[u][c == i], axis=0).max()) for i in np.unique(c)]
    return len(size) >= 5 and np.median(size) < .03*tall


def linings(base, names=None):
    """{裏地: 表地}。同じ形が、すぐ内側にもう1枚ある布。names: 調べる部品（省けば裾の全部）"""
    from scipy.spatial import cKDTree
    V = {n: base.parts[n].V[np.unique(base.parts[n].T)] for n in (covers(base, "skirt") if names is None else names)}
    tree = {n: cKDTree(v) for n, v in V.items()}
    tall = float(np.ptp(np.r_[base.rig.H, base.rig.T][:, 2]))
    axis = base.rig.H[base.rig.i["Pelvis"]][:2]
    out = {}
    for a in V:
        best = None
        for b in V:
            if a == b:
                continue
            d, i = tree[b].query(V[a])
            back = tree[a].query(V[b])[0]
            near = .012*tall
            if (d < near).mean() > .8 and (back < near).mean() > .8:
                depth = np.linalg.norm(V[a][:, :2]-axis, axis=1)-np.linalg.norm(V[b][i][:, :2]-axis, axis=1)
                if np.median(depth) < 0 and (best is None or d.mean() < best[0]):
                    best = d.mean(), b
        if best:
            out[a] = best[1]
    return {a: b for a, b in out.items() if b not in out}


def under(base):
    """脚に沿う布のうち、いちばん外にある物（下ばき）の名前。無ければ None"""
    names = [n for n, v in kinds(base).items() if v == "shorts"]
    if len(names) < 2:
        return names[0] if names else None
    from scipy.spatial import cKDTree
    r = base.rig
    def far(v):                                                     # 近い方の脚の軸からの距離
        d = []
        for sd in "LR":
            a, b = r.H[r.i["UpperLeg."+sd]], r.H[r.i["LowerLeg."+sd]]
            t = np.clip(((v-a)@(b-a))/((b-a)@(b-a)), 0, 1)
            d.append(np.linalg.norm(v-a-t[:, None]*(b-a), axis=1))
        return np.min(d, 0)
    V = {n: base.parts[n].V[np.unique(base.parts[n].T)] for n in names}
    tall = float(np.ptp(np.r_[r.H, r.T][:, 2]))
    def deep(n):                                                    # ほかの布より内側にある量
        out = [0.]
        for m in names:
            if m != n:
                d, i = cKDTree(V[m]).query(V[n])
                on = d < .03*tall
                if on.any():
                    out.append(float(np.median(far(V[m][i][on])-far(V[n][on]))))
        return max(out)
    def area(n):
        q = base.parts[n].V[base.parts[n].T]
        return float(np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1).sum())
    size = {n: area(n) for n in names}
    return min([n for n in names if size[n] > .35*max(size.values())], key=deep)            # 縁取りのような小さい物は除く


def chains(base):
    """揺れる骨の列を、つながりと重みから見つける → ([dict(kind, bones, inferred)], [使えなかった理由])。
    体・顔・補助の骨でない、1本につながった末端の列だけを拾う"""
    r, bad, one, rows = base.rig, [], [], []
    g = _group(r)
    heavy = {k for p in base.parts.values() for k, w in (p.W or {}).items() if np.any(np.asarray(w) > 0)}
    free = [i for i, n in enumerate(r.names) if g[n].endswith("揺れ") and not re.search(r"(?i)wing|羽|翼|breast|bust|胸|ear|耳", n)]
    kids = {i: [j for j in range(len(r.names)) if r.p[j] == i] for i in range(len(r.names))}
    tall = float(np.ptp(np.r_[r.H, r.T][:, 2]))
    used = set()
    for i in free:
        if i in used or r.p[i] in free and len(kids[r.p[i]]) == 1:
            continue
        ids = [i]
        while len(kids[ids[-1]]) == 1 and kids[ids[-1]][0] in free:
            ids.append(kids[ids[-1]][0])
        used.update(ids)
        ids = [j for j in ids if r.names[j] in heavy]
        names = [r.names[j] for j in ids]
        if not ids or kids[ids[-1]] and any(k in free for k in kids[ids[-1]]):
            continue
        size = sum(float(np.linalg.norm(r.T[j]-r.H[j])) for j in ids)
        if size < LONG*tall:
            continue
        if len(ids) < 2:
            one.append(names[0])
            continue
        if any(r.p[b] != a for a, b in zip(ids, ids[1:])) or any(np.linalg.norm(r.H[b]-r.T[a]) > .02*tall for a, b in zip(ids, ids[1:])):
            bad.append(f"{names[0]} からの骨は、つながっていないので揺らせません")
            continue
        z = g[names[0]]
        rows.append(dict(kind="hair" if z.startswith(("頭", "首")) else "skirt" if z.startswith(("腰", "脚")) else "cloth", bones=names, inferred=True))
    if one:
        bad.append(f"骨が1本だけの物は揺らせません（{'、'.join(one[:3])}{' など' if len(one) > 3 else ''} {len(one)} 本）")
    return rows, bad


def sleeves(base):
    """前腕のまわりに広く垂れる袖の名前。腕に沿う袖・手袋・上腕だけの袖は、体から退かす必要がないので入れない"""
    r, out, side = base.rig, [], {"L": False, "R": False}
    tall = float(np.ptp(np.r_[r.H, r.T][:, 2]))
    for n in covers(base, "arm"):
        V, wide = base.parts[n].V, False
        for sd in "LR":
            elbow, wrist = r.H[r.i["Forearm."+sd]], r.H[r.i["Hand."+sd]]
            axis = wrist-elbow
            t = (V-elbow)@axis/(axis@axis)
            far = np.linalg.norm(V-elbow-t[:, None]*axis, axis=1)[(t > .1) & (t < 1.3)]
            if len(far) >= 40 and np.percentile(far, 95) > .055*tall:
                wide = side[sd] = True
        if wide:
            out.append(n)
    return out if all(side.values()) else []


def setup(base):
    """髪・裾・袖と体の当たりの設定を、骨と形から作る。contact_chains.json と同じ項目。揺れる列が無ければ None"""
    rows = chains(base)[0]
    if not rows:
        return None
    k = kinds(base)
    swing = {b for c in rows if c["kind"] == "skirt" for b in c["bones"]}
    def moves(n):                                                   # 揺れる骨に付いている割合
        return float(np.sum([np.asarray(base.parts[n].W[b]).ravel() for b in swing & set(base.parts[n].W)], 0).mean()) if swing & set(base.parts[n].W) else 0.
    def area(n):
        q = base.parts[n].V[base.parts[n].T]
        return float(np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1).sum())
    inner = linings(base)
    outer = [n for n in covers(base, "skirt") if n not in inner and moves(n) > .3]
    cloth = []
    if outer:
        cloth = [max(outer, key=area)]
        cloth += [n for n, face in inner.items() if face == cloth[0]][:1]
    tops = [n for n, v in k.items() if v == "top" and "Pelvis" in base.parts[n].W]
    return dict(chains=rows, cloth_layers=cloth, sleeve_layers=[n for n in sleeves(base) if n not in cloth+tops], waist_layers=tops, waist_clearance_mm=10 if cloth and tops else 0,
                match_lining=len(cloth) == 2, inferred=True)


def notes(base, rows, contact=True):
    """揺れ・布の計算で、見つからなかった物を言葉にする。rows: 揺らす列、contact: 布と体の当たりの設定があるか"""
    k, have, out = kinds(base), {c["kind"] for c in rows}, []
    part = lambda x: "・".join([n for n, v in k.items() if v == x][:3])
    if "hair" in k.values() and "hair" not in have:
        out.append(f"髪（{part('hair')}）はありますが、揺れる骨が見つかりません。髪は頭と一緒に固く動きます")
    if "skirt" in k.values() and not have & {"skirt", "cloth"}:
        out.append(f"裾（{part('skirt')}）はありますが、揺れる骨が見つかりません。裾は体と一緒に固く動きます")
    if have & {"skirt", "cloth"} and not covers(base, "skirt"):
        out.append("腰から揺れる骨はありますが、裾の布を見分けられません。座る・物を取る動きで、裾の直しが働きません")
    wide = sleeves(base)
    if not contact and wide:
        out.append(f"広い袖（{'・'.join(wide[:3])}）と体の当たりを計算していないので、袖が体へ入っても退きません。貫通の検査（pierce）で確かめてください")
    if not base.chains and rows and any(c.get("inferred") for c in rows):
        out.append("揺れる骨の列は登録がないので、骨のつながりから見つけました："+"、".join(sorted({c["bones"][0] for c in rows})))
    return out+(chains(base)[1] if not base.chains else [])


if __name__ == "__main__":
    import sys
    from .base import Base
    sys.stdout.reconfigure(encoding="utf8")
    from ..dance import finish
    b = Base(sys.argv[1])
    for n, v in kinds(b).items():
        print(f"{KIND[v]:　<9}{n}")
    rows = b.chains or finish.rows(b)
    print("揺れる列", len(rows), [(c["kind"], c["bones"][0], len(c["bones"])) for c in rows])
    for x in notes(b, rows, bool(b.chains) or finish.bindings(b)):
        print("注意　", x)
