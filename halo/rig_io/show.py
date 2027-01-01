# Copyright (c) 2026 Lida
"""書き出したファイルを読み戻し、ファイルの中の形・材質・画像だけで描いて、元の人物と並べる。

    show.sheet("projects/lida", {"VRM": "a.vrm", "FBX": "b.fbx", "UE": "c.fbx"}, 姿勢, "図.png", under=True)

動きの確認の決まり（docs/動きと構造の検証.md）に合わせ、全身を切らずに写す。体の形は下ばき姿（under）で見る"""
import io
import numpy as np

from ..core.geom import Material, Part
from . import compare, names as K


def _image(b): from PIL import Image; return np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"))


def _tex(a): return a if a[..., 3].min() < 255 else a[..., :3].copy()


def vrm_parts(v, shape, look):
    """VRM の形 {部品: (点, 向き)}（glTF の座標）と、MToon の材質 → 描く部品"""
    memo, o, j = {}, [], v.j; d, line = max(look["shade_depth"], 1e-3), max(look["outline_mm"], 1e-3) * 1e-3
    def mat(i):
        if i not in memo:
            m = j["materials"][i]; t = m["extensions"]["VRMC_materials_mtoon"]; p = m["pbrMetallicRoughness"]; k = p.get("baseColorTexture"); a = None if k is None else _tex(_image(v.g.image(j["textures"][k["index"]]["source"]))); S = np.array(t["shadeColorFactor"]); skin = abs(t["shadingShiftFactor"]) < .05; memo[i] = Material(m["name"], tuple(p["baseColorFactor"][:3]), "skin" if skin else "cloth", a, alpha=p["baseColorFactor"][3], shadow=False, double=m["doubleSided"], ink=t.get("outlineWidthFactor", 0) / line if t.get("outlineWidthMode") != "none" else 0., ink_color=tuple(t.get("outlineColorFactor", (0, 0, 0))), shade=tuple(1 - (1 - S) / (d * (.8 if skin else 1))), emit=0.); memo[i].cutout = m.get("alphaMode") == "MASK"
        return memo[i]
    for n in v.nodes:
        if "mesh" not in n or n["name"] not in shape: continue
        me = j["meshes"][n["mesh"]]; V, N = shape[n["name"]]; T, M, L = [], [], []
        for p in me["primitives"]: t = v.g.acc(p["indices"]).reshape(-1, 3); T.append(t); M.append(np.full(len(t), len(L))); L.append(mat(p["material"]))
        o.append(_part(n["name"], V[:, [0, 2, 1]] * [1, -1, 1], N[:, [0, 2, 1]] * [1, -1, 1], np.concatenate(T), L, np.concatenate(M), v.g.acc(me["primitives"][0]["attributes"]["TEXCOORD_0"]).astype(float)))
    return o


def fbx_parts(v, shape):
    """FBX の形（cm）と、材質の色・画像 → 描く部品。トゥーンの設定は FBX に無いので、線なしで描く"""
    from . import fbx_node as X
    memo, o = {}, []; up = v.setting["UpAxis"] == 2; W = (lambda x: x) if up else (lambda x: x[:, [0, 2, 1]] * [1, -1, 1])
    def mat(i):
        if i not in memo:
            p = X.props70(v.obj[i]); a = None
            for t in v.into.get((i, "DiffuseColor"), []): a = _tex(_image(v.obj[v.of(t, "Video")[0]].value("Content")))
            memo[i] = Material(v.name[i], tuple(p["DiffuseColor"]), "cloth", a, alpha=p["Opacity"][0], shadow=False, ink=0.); memo[i].cutout = bool(v.into.get((i, "TransparentColor")))
        return memo[i]
    for i in v.meshes:
        n = v.name[i]
        if n in shape: m = v.mesh(i); V, N = shape[n]; o.append(_part(n, W(V) / 100, W(N), m["T"], [mat(k) for k in v.of(i, "Material")], m["mats"], m["uv"] * [1, -1] + [0, 1]))
    return o


def _part(name, V, N, T, mats, mat, uv): p = Part(name, V, T, mats, mat, uv=uv); p.N = N; p.col = np.ones((len(V), 3)); p.ink = np.ones(len(V)); p.weld = np.arange(len(V)); return p


def aim(X, yaw, pitch, size, margin=.04):
    """点 X（世界の座標）が全部入る、いちばん近い視点 → (ねらう点, 距離)"""
    from ..notes import FOV, orbit, perspective
    mid = (X.min(0) + X.max(0)) / 2; dist = 5.; Q = np.c_[X, np.ones(len(X))]; p = np.asarray(perspective(FOV, size[0] / size[1]), float)
    for _ in range(12): e, w = orbit(mid, yaw, pitch, dist); w = np.asarray(w, float); q = Q @ (p @ w).T; x = q[:, :2] / q[:, 3:]; lo, hi = x.min(0), x.max(0); m = (lo + hi) / 2; mid = mid + np.linalg.inv(w)[:3, :2] @ (m * dist / np.array([p[0, 0], p[1, 1]])); dist *= float((hi - lo).max() / 2 / (1 - margin))
    return mid, dist


def picture(R, parts, look, sky, yaw, size, pitch=3., clay=False):
    """部品（世界の座標、m）を、全身が切れない距離で描く。落ち影は、書き出したファイルに設定が無いので付けない"""
    from ..notes import FOV, orbit, perspective
    mid, dist = aim(np.concatenate([p.V[:: max(1, len(p.V) // 400)] for p in parts]), yaw, pitch, size); R.clear(); [R.add(q) for q in parts]; _, w = orbit(mid, yaw, pitch, dist); sky = dict(sky, clouds=0., stars=0., top="#e8eaee", horizon="#e8eaee", sun_color="#ffffff", sun_yaw=float((yaw - 14 + 180) % 360 - 180)); im = R.frame(w, perspective(FOV, size[0] / size[1]), sky, dict(look, preset="clay" if clay else "toon", bloom=0.), size, ss=2, head=mid, focus=mid, radius=max(1.3, dist * .25), vignette=0.); return (im * .74).astype(np.uint8) if clay else im


def shapes(kind, path, f, base, P, lift=None):
    """ファイルを読み、姿勢ごとの形を返す → (読み戻し, [形, …])。FBX・UE は、compare.reel で入れた動きの同じコマを読む"""
    if kind == "vrm":
        from . import vrm as W, vrm_read
        v = vrm_read.Vrm(path); q, _ = W.prepare(f, base); back = np.swapaxes(q.rest_pose["D"], 1, 2) if hasattr(q, "rest_pose") else None; o = []
        for G in P.values(): D, X, _ = compare.solve(f, base, G, False); o.append(v.pose({K.VRM[b]: W.Q @ (D[k] if back is None else D[k] @ back[k]) @ W.Q.T for k, b in enumerate(f.bones) if b in K.VRM}, W.Q @ (X[f.i["Pelvis"]] + [0, 0, q.lift])))
        return v, o
    from . import fbx_read
    v = fbx_read.Fbx(path); a = v.curves(next((k for k in v.stacks if v.name[k] == "poses"), v.stacks[0])); order = list(compare.poses(base)); return v, [v.pose(time=order.index(n) / 30., anim=a) for n in P]


def sheet(project, files, f, names, out, *, under=False, yaw=28, size=(430, 760), clay=False):
    """files {見出し: (方式 vrm／fbx, パス)} → 図。行は姿勢、列は 元・ファイル。戻り値はパス"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    from ..core.render import Renderer
    from ..notes import Scene
    from ..rehearse import look as L
    s = Scene(project); group = L.layers(s); part = K.parts([m.name for m in f.meshes]); s.hidden = set(group) if under else set(); off = s.off(); gone = {part[n] for n in off if n in part}; P = {n: g for n, g in compare.poses(s.base).items() if n in names}; W, H = size; im = Image.new("RGB", (W * (len(files) + 1), (H + 34) * len(P) + 40), "white"); d = ImageDraw.Draw(im); R = Renderer(); s.R = R; s.look_name = "clay" if clay else "toon"; look = dict(shade_depth=.55, outline_mm=.9) | dict(s.look)
    for r, (n, G) in enumerate(P.items()):
        D, X, _ = compare.solve(f, s.base, G); s.poses[n] = np.asarray(D)[:, None], (np.asarray(X) / f.scale)[:, None]; s.pose_name = n; s.size, s.yaw, s.pitch = size, float(yaw), 3.; s.target, s.dist = aim(L.points(s, D, X / f.scale, off), yaw, 3., size); im.paste(Image.fromarray(s.draw(size, ss=2)[..., :3]), (0, 40 + r * (H + 34) + 34)); d.text((8, 40 + r * (H + 34) + 4), n, fill="black", font=font(20))
    for c, (title, (kind, path)) in enumerate(files.items(), 1):
        d.text((W * c + 8, 8), title, fill="black", font=font(22, True)); v, S = shapes(kind, path, f, s.base, P)
        for r, q in enumerate(S): q = {k: x for k, x in q.items() if k not in gone}; im.paste(Image.fromarray(picture(R, vrm_parts(v, q, look) if kind == "vrm" else fbx_parts(v, q), s.look, s.sky, yaw, size, clay=clay)[..., :3]), (W * c, 40 + r * (H + 34) + 34))
    d.text((8, 8), "元（エンジン）", fill="black", font=font(22, True)); im.save(out); return str(out)
