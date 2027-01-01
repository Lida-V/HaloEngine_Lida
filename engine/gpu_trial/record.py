# Copyright (c) 2026 Lida
"""OS05 本体（Direct3D 11）の描画へ渡した入力を1コマ分そのまま控え、別の描画方式で再生できる形にする。

比べる範囲は、影2枚 → 空 → 不透明 → 輪郭線 → 半透明 → 縮小 → 仕上げ。
にじみ・接触の陰・照り返し・映り込みは、本体側も切ってから描く。
"""
import ctypes as ct
from pathlib import Path
import struct

import numpy as np

VTX = 84
KEEP = "hr_texture hr_material hr_mesh hr_item hr_update hr_update_part hr_bones hr_sky hr_lamps hr_show hr_render hr_size hr_clear hr_finish".split()
OTHER = "hr_tufts2 hr_grove_blocks hr_flow hr_flow_surf hr_weather hr_ice_tree hr_lighting hr_lighting2 hr_environment hr_rooms".split()
# 本体側も切る項目：にじみ、照り返し、環境の映り込み、ピント、映り、氷・水、接触の陰
OFF = (96, 112, 123, 131, 132, 154, 161, 191)


class Tape:
    """描画DLLの代わりに置き、必要な呼び出しだけを控えて本物へ渡す"""
    def __init__(s, d):
        s.__dict__.update(d=d, tex=[], mat=[], mesh=[], item=[], bones=np.zeros((0, 12), "f4"), hidden=set(), frame=None, size=None, extra=set(), sky=None, lamps=0)

    def __getattr__(s, k):
        f = getattr(s.d, k)
        if k in KEEP:
            return Call(s, k, f)
        if k in OTHER:
            return Call(s, k, f)
        return f


class Call:
    def __init__(s, t, k, f):
        s.__dict__.update(t=t, k=k, f=f)

    def __setattr__(s, a, v):
        setattr(s.f, a, v)

    def __call__(s, *a):
        t, k = s.t, s.k
        get = lambda p, n: ct.string_at(p, n)
        if k == "hr_render":
            f = np.frombuffer((ct.c_float * 192).from_address(ct.cast(a[0], ct.c_void_p).value), "f4")
            f[list(OFF)] = 0
            t.frame = f.copy()
        r = s.f(*a)
        if k in OTHER:
            if any(a):
                t.extra.add(k)
        elif k == "hr_size": t.size = a
        elif k == "hr_texture": t.tex.append((a[0], a[1], a[3], get(a[2], a[0] * a[1] * 4)))
        elif k == "hr_material": t.mat.append((get(a[0], 160), *a[1:]))
        elif k == "hr_mesh": t.mesh.append([a[0], bytearray(get(a[1], a[0] * VTX)), a[2], get(a[3], a[2] * 4)])
        elif k == "hr_item": t.item.append(list(a))
        elif k == "hr_update": t.mesh[a[0]][1][:] = get(a[1], t.mesh[a[0]][0] * VTX)
        elif k == "hr_update_part": t.mesh[a[0]][1][a[1] * VTX:(a[1] + a[2]) * VTX] = get(a[3], a[2] * VTX)
        elif k == "hr_bones": t.bones = np.frombuffer(get(a[1], a[0] * 48), "f4").reshape(-1, 12) if a[0] else t.bones[:0]
        elif k == "hr_show":
            for i in t.item:
                if i[0] == a[0]:
                    i[4] = i[4] & ~128 if a[1] else i[4] | 128
        elif k == "hr_sky": t.sky = (a[0], a[1], get(a[2], a[0] * a[1] * 16)) if a[2] else None
        elif k == "hr_lamps": t.lamps = a[0]
        elif k == "hr_finish": t.extra.add(k)
        return r


def mips(w, h, srgb, px):
    """線形の明るさで2×2を平均する。方式ごとの縮小の差を比較に混ぜない"""
    a = np.frombuffer(px, "u1").reshape(h, w, 4)
    out = [a]
    x = a.astype("f4") / 255
    if srgb:
        x[..., :3] = np.where(x[..., :3] <= .04045, x[..., :3] / 12.92, ((x[..., :3] + .055) / 1.055) ** 2.4)
    while max(x.shape[:2]) > 1:
        for ax in (0, 1):
            n = x.shape[ax]
            if n > 1:
                k = [slice(None)] * 3
                p, q = list(k), list(k)
                p[ax], q[ax] = slice(0, n // 2 * 2, 2), slice(1, n // 2 * 2, 2)
                x = (x[tuple(p)] + x[tuple(q)]) / 2
        y = x.copy()
        if srgb:
            y[..., :3] = np.where(y[..., :3] <= .0031308, y[..., :3] * 12.92, 1.055 * np.maximum(y[..., :3], 1e-9) ** (1 / 2.4) - .055)
        out.append(np.uint8(np.clip(y * 255 + .5, 0, 255)))
    return out


def view(t):
    """1枚ごとに変わる物：定数、骨、点の位置"""
    return dict(frame=t.frame.copy(), bones=t.bones.copy(), mesh={k: bytes(m[1]) for k, m in enumerate(t.mesh)})


def save(t, views, path):
    """共通の画像・材質・面と、1枚ごとの差を1つのファイルへ"""
    w, h, ss = t.size
    used = [i for i in t.item if not i[4] & 128]      # 影だけを落とす部品（16）は残す
    mesh = sorted({i[0] for i in used})
    mat = sorted({i[3] for i in used})
    tex = sorted({k for m in mat for k in t.mat[m][1:] if k >= 0})
    no = lambda s, k: s.index(k) if k in s else -1
    out = [struct.pack("<9I", 0x35305348, w, h, ss, len(tex), len(mat), len(mesh), len(used), len(views))]
    for k in tex:
        m = mips(*t.tex[k])
        out.append(struct.pack("<4I", t.tex[k][0], t.tex[k][1], t.tex[k][2], len(m)))
        out += [np.ascontiguousarray(x).tobytes() for x in m]
    for k in mat:
        p, *r = t.mat[k]
        cut = struct.unpack("<f", p[80:84])[0] == 3 and r[0] >= 0
        out += [p, struct.pack("<4i", *(no(tex, x) for x in r), cut)]
    for k in mesh:
        nv, _, ni, i = t.mesh[k]
        out += [struct.pack("<2I", nv, ni), views[0]["mesh"][k], i]
    for i in used:
        out.append(struct.pack("<5i", no(mesh, i[0]), i[1], i[2], no(mat, i[3]), i[4]))
    moved, last = 0, views[0]
    for v in views:
        new = [k for k in mesh if v["mesh"][k] != last["mesh"][k]]
        out += [v["frame"].astype("<f4").tobytes(), struct.pack("<2I", len(v["bones"]), len(new)), v["bones"].astype("<f4").tobytes()]
        for k in new:
            out += [struct.pack("<I", mesh.index(k)), v["mesh"][k]]
        moved, last = moved + len(new), v
    Path(path).write_bytes(b"".join(out))
    return dict(size=[w, h, ss], views=len(views), textures=len(tex), materials=len(mat), cutouts=sum(struct.unpack("<f", t.mat[k][0][80:84])[0] == 3 and t.mat[k][1] >= 0 for k in mat),
                meshes=len(mesh), items=len(used), see_through=sum(bool(i[4] & 8) for i in used), bones=len(t.bones), triangles=sum(i[2] for i in used) // 3,
                updated=moved, lamps=t.lamps, sky=bool(t.sky), other=sorted(t.extra), bytes=sum(map(len, out)))


def capture(folder):
    """エリースBody63を石の床に立たせ、トゥーンと写実を4方向ずつ描いて控える"""
    import json
    import sys
    from PIL import Image
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "tests")]
    from eng_elyse import character, verify
    from halo.core import render
    from halo import spec, stage
    real, tapes = render.dll, []
    render.dll = lambda: tapes.append(Tape(real())) or tapes[-1]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    st = stage.Stage(spec.normalize(dict(halo=1, name="OS05", character=character(), world=dict(ground=dict(type="stone", size=10, flat=5)))), folder)
    verify(st.base)
    views = []
    for look in ("toon", "real"):
        st.look["preset"] = look
        for n, yaw in enumerate((0, 45, 90, 180)):
            a = st.still(dict(motion=dict(type="idle"), t=.5, size=[640, 720], camera=dict(target="body", yaw=yaw, pitch=4)))
            t = next(x for x in tapes if x.frame is not None)
            a = np.asarray(a)
            Image.fromarray(a).save(folder / f"{look}{n}.png")
            views.append(view(t))
    info = save(t, views, folder / "scene.pack")
    (folder / "scene.json").write_text(json.dumps(info, indent=1), "utf8")
    return info


if __name__ == "__main__":
    print(capture(Path(__file__).resolve().parents[2] / "work/OS05/scene"))
