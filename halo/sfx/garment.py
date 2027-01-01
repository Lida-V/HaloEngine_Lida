# Copyright (c) 2026 Lida
"""着ている服の衣ずれ。解いた動き（揺れを含む）から、服の場所ごとの速さ・折れ・あおりを測って鳴らす。

作品の cloth.json（無くてよい）で、布の種類を決める：
    {"布": "絹", "部品": {"背中の羽": "羽", "靴": null}}      部品は名前の先頭で合わせる。null は鳴らさない
取り込んだ素体のように材質が全部「肌」の服は、部品に書いた物だけが鳴る。
書かなければ、名前に「羽」のある部品は羽、「革」は革、ほかは綿とみなす。
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree
from . import cloth
from .common import SR, spl

FILE = "cloth.json"
FACES = 70             # 部品ごとに見る面の数
LEAST = .02            # これより小さい部品は鳴らさない m²
NEAR = 7               # 1つの面が触れ合う相手として見る、近い面の数
QUIET = .6             # 衣ずれ全体の大きさ
HOP = .3               # 鳴る場所を動かすための区切り 秒
LIMB = ("UpperArm", "Forearm", "Hand", "Elbow", "Thumb", "Index", "Middle", "Ring", "Little")


def settings(folder, default=None):
    path = Path(folder)/FILE if folder else None
    d = {}
    if path and path.is_file():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{FILE}: JSON を読めません（{e}）") from e
    if not isinstance(d, dict) or set(d)-{"布", "部品"} or not isinstance(d.get("部品", {}), dict):
        raise ValueError(f"{FILE}: 使えるのは 布 と 部品")
    base, parts = default or d.get("布"), d.get("部品", {})
    for v in (base, *parts.values()):
        if v is not None and v not in cloth.FABRICS:
            raise ValueError(f"{FILE}: 布 {v!r} がありません。使えるのは {'、'.join(cloth.FABRICS)}")
    return dict(base=base, parts=parts)


def fabric(name, d):
    hit = [k for k in d["parts"] if name.startswith(k)]
    if hit:
        return d["parts"][max(hit, key=len)]
    return "羽" if "羽" in name or "Wing" in name else "革" if "革" in name or "Leather" in name else d["base"] or "綿"


def places(base, d, scale, faces=FACES):
    """服の面を選び、場所（裾の左右・腕・胴・羽）へ分ける → {(場所, 布): dict(V, S, area)}"""
    rig, out = base.rig, {}
    hang = {b for c in base.chains if c["kind"] != "hair" for b in c["bones"]}
    for name, p in base.parts.items():
        roles = {m.role for m in p.mats}
        if not p.W or name in getattr(base, "helpers", ()) or not len(p.T) or name.startswith("Weapon") or not ("cloth" in roles or name.startswith(tuple(d["parts"]))):
            continue
        kind = fabric(name, d)
        q = np.asarray(p.V, float)[p.T]
        size = np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)/2
        if kind is None or size.sum()*scale**2 < LEAST:
            continue
        names = list(p.W)
        full = np.stack([np.asarray(p.W[n], float) for n in names], 1)
        run = np.cumsum(size)
        pick = np.searchsorted(run, (np.arange(faces)+.5)/faces*run[-1]).clip(0, len(size)-1)      # 広い面ほど多く選ぶ
        T = p.T[pick]
        w = full[T]                                                      # (面, 3, 骨)
        w = w/np.maximum(w.sum(2, keepdims=True), 1e-9)
        top = [names[i] for i in w.sum(1).argmax(1)]
        each = size.sum()/faces/2                                       # 布は表と裏の2枚で作ってある
        y = q[pick].mean(1)[:, 1]
        for f, b in enumerate(top):
            stem, _, sd = b.partition(".")
            if stem.startswith(("Foot", "Toes", "Head")):                # 靴と頭の飾りは、足音と髪の側
                continue
            if b in hang: key = "裾左" if y[f] > 0 else "裾右"
            elif kind == "羽": key = "羽"+("左" if y[f] > 0 else "右")
            elif stem.startswith(LIMB) and sd: key = "腕"+("左" if sd == "L" else "右")
            else: key = "胴"
            row = out.setdefault((key, kind), dict(V=[], W=[], area=0.))
            row["V"].append(q[pick[f]])
            at = len(row["V"])-1
            for v, i in np.argwhere(w[f] > 1e-4):
                row["W"].append((at, v, rig.i[names[i]], w[f, v, i]))
            row["area"] += each
    for r in out.values():                                              # 全部の骨の動きを掛けると頂点が出る、1つの行列にまとめる
        V, a = np.array(r["V"]), np.array(r["W"], float)
        i, v, bone = a[:, :3].astype(int).T
        arm = np.c_[V[i, v]-rig.H[bone], np.ones(len(a))]*a[:, 3:]
        r["S"] = csr_matrix((arm.ravel(), (np.repeat(i*3+v, 4), (bone[:, None]*4+np.arange(4)).ravel())), (len(V)*3, len(rig.H)*4))
    return out


def measured(base, scale, plan, d, made=None):
    """→ [dict(name, fabric, area m², t, slide, bend, air, pos (コマ,3))]。値は面をならした実効値。
    slide  近くの布とのずれ。相手の面に貼り付いていたら動くはずの速度との差で測るので、硬い物を振っても、布ごと運んでも0
    bend   隣の面との回る速さの差（曲がりの変わる速さ）
    made は places() の結果。同じ服の人物が何人いても、面は1度だけ選べばよい"""
    rig, rows = base.rig, []
    D, P, root, F, fps = plan.D, plan.P, plan.root, plan.F, plan.fps
    t = np.arange(F)/fps
    cuts = [c.start for c in plan.cams if c.start]
    groups = sorted((made or places(base, d, scale)).items())
    if not groups:
        return rows
    M = np.concatenate([np.asarray(D, float), np.asarray(P, float)[..., None]], 3)                    # (骨, コマ, 3, 4)
    X = vstack([g["S"] for _, g in groups]).tocsr()@M.transpose(0, 3, 1, 2).reshape(len(M)*4, -1)
    X = X.reshape(-1, 3, F, 3).transpose(2, 0, 1, 3)
    X = np.einsum("fij,fnvj->fnvi", root[:, :3, :3], X)+root[:, None, None, :3, 3]                    # root は大きさも含む
    unit = lambda q: q/np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    speed = lambda q: np.gradient(q, axis=0)*fps
    c, a = X.mean(2), unit(X[:, :, 1]-X[:, :, 0])
    N = unit(np.cross(X[:, :, 1]-X[:, :, 0], X[:, :, 2]-X[:, :, 0]))
    A = np.stack([a, N, np.cross(a, N)], 3)                              # 面ごとの向き
    spin = np.einsum("fnij,fnkj->fnik", speed(A), A)
    spin = .5*(spin-spin.transpose(0, 1, 3, 2))
    move = speed(c)
    rub, fold = np.zeros(c.shape[:2]), np.zeros(c.shape[:2])
    k = min(NEAR+1, c.shape[1])
    who = np.arange(c.shape[1])[:, None]
    for f in range(F if k > 1 else 0):
        far, j = cKDTree(c[f]).query(c[f], k)
        touch = np.clip(1-(far-.06)/.12, 0, 1)*(j != who)                # 見る面は間引いてあるので、触れているかは広めに取る
        gap = move[f][:, None]-move[f][j]-np.einsum("nkij,nkj->nki", spin[f][j], c[f][:, None]-c[f][j])
        gap -= (gap*N[f][:, None]).sum(2, keepdims=True)*N[f][:, None]   # 面に沿うずれだけ
        turn = spin[f][:, None]-spin[f][j]
        rub[f] = (touch*np.sqrt((gap**2).sum(2))).max(1)
        fold[f] = (touch*np.sqrt((turn**2).sum((2, 3))/2)).max(1)
    press = np.abs((move*N).sum(2))
    at = 0
    for (name, kind), g in groups:
        s = slice(at, at+len(g["V"]))
        at = s.stop
        # 音の強さがそれぞれの速さの何乗で増えるかに合わせて、面をならす（一部だけ強くこすれる所を薄めない）
        slide, bend, air = ((np.minimum(v[:, s], top)**e).mean(1)**(1/e) for v, top, e in ((rub, 6., 2.6), (fold, 60., 1.5), (press, 20., 5.2)))
        for q in cuts:                                                   # カットの変わり目の跳びは動きではない
            for v in (slide, bend, air):
                v[max(0, q-1):q+1] = 0
        rows.append(dict(name=name, fabric=kind, area=float(g["area"]*scale**2), t=t, slide=slide, bend=bend, air=air, pos=c[:, s].mean(1)))
    return rows


def voices(rows, seconds, style=.5, seed=1, gain=1.):
    """場所ごとの動き → ([dict(t, wave (標本,), pos, name)], 要約)。長い音を短く重ねて切り、鳴る場所を布と一緒に動かす"""
    n = int(np.ceil(seconds*SR))
    made, total = [], np.zeros((n, 2))
    noise = {k: cloth.grain(1, k, 2**int(np.ceil(np.log2(max(n, 4*SR))))) for k in {r["fabric"] for r in rows}}
    push = 1+.5*style                                                    # 演出では、動きの大きい所をさらに強く、静かな所を静かに
    for i, r in enumerate(rows):
        v = []
        for name, much in (("slide", 1.), ("bend", 6.), ("air", 2.5)):
            x = cloth.smooth(r["t"], r[name], n)
            v.append(much*(x/much)**push if style else x)
        x = cloth.patch(seed*31+i, r["fabric"], r["area"], *v, noise=noise[r["fabric"]])
        made.append(x.mean(1))
        total += x
    from . import loudness
    db = spl(total)
    peak = np.sqrt(np.convolve(total.mean(1)**2, np.ones(480)/480, "same").max()) if len(rows) else 0
    # 普段の動きでは足音に隠れるくらいに置く。大きく動いたときと、演出を強めたときだけ前へ出る
    g = gain*QUIET*loudness(db, .6*style)/max(peak*3.2, 1e-9)             # 3.2 は、ざわめきの山と実効値の比の目安
    out, hop = [], int(HOP*SR)
    fade = np.sin(.5*np.pi*np.arange(hop)/hop)**2
    for r, x in zip(rows, made):
        for k in range(-1, n//hop+1):
            a, b = k*hop, (k+2)*hop
            w = np.concatenate([fade, 1-fade])
            i, j = max(a, 0), min(b, n)
            y = x[i:j]*w[i-a:j-a]*g
            if len(y) and np.abs(y).max() > 3e-4:
                f = min(len(r["pos"])-1, int(np.clip((i+j)/2/SR, 0, seconds)/max(1e-9, r["t"][1]-r["t"][0]))) if len(r["t"]) > 1 else 0
                out.append(dict(t=i/SR, wave=y.astype(np.float32), pos=r["pos"][f].tolist(), name=r["name"]))
    info = dict(spl=round(db, 1), places=[dict(name=r["name"], fabric=r["fabric"], area_m2=round(r["area"], 2), slide_max=round(float(r["slide"].max()), 2),
                                               bend_max=round(float(r["bend"].max()), 1), air_max=round(float(r["air"].max()), 2)) for r in rows])
    return out, info
