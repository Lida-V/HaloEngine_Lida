# Copyright (c) 2026 Lida
"""人物と背景を同じGLBに収める。配置物の親ノードは編集用IDを持つ。"""
import hashlib
import math
import os
import tempfile
from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from . import export, stage
from .core.coords import R_WORLD_GLB, world_to_glb
from .core.geom import normals, unit, lin
from .world.mesh import rotz
from .world.tracks import rest, sample


def _node(j, parent=None, **fields):
    index = len(j["nodes"])
    j["nodes"].append(fields)
    if parent is None: j["scenes"][0]["nodes"].append(index)
    else: j["nodes"][parent].setdefault("children", []).append(index)
    return index


def _channel(w, index, times, **values):
    j = w.j
    times = np.asarray(times, np.float32)
    if len(times) < 2: return
    if np.any(np.diff(times) <= 0): raise ValueError("GLBで区別できないほど近い配置キーがあります")
    ids = None
    for path, data in values.items():
        data = np.asarray(data, np.float32)
        if not np.isfinite(data).all(): raise ValueError(f"{index}: {path} が有限ではありません")
        if path == "rotation":
            negative = (data[1:] * data[:-1]).sum(1) < 0
            data = data * np.cumprod(np.r_[1, np.where(negative, -1, 1)], dtype=np.float32)[:, None]
        if np.allclose(data, data[0], rtol=0, atol=1e-8): continue
        if ids is None: ids = w.acc(times, "SCALAR", mm=True)
        if not j.get("animations"):
            j["animations"] = [dict(name="movie", channels=[], samplers=[])]
        anim = j["animations"][0]
        out = w.acc(data, "VEC4" if path=="rotation" else "VEC3")
        anim["channels"].append(dict(sampler=len(anim["samplers"]), target=dict(node=index, path=path)))
        anim["samplers"].append(dict(input=ids, output=out, interpolation="LINEAR"))


def _trs(values):
    xyz = world_to_glb(values[:, :3])
    half = np.radians(values[:, 3]) * .5
    quats = np.zeros((len(values), 4))
    quats[:, 1], quats[:, 3] = np.sin(half), np.cos(half)
    return dict(translation=xyz, rotation=quats, scale=np.repeat(values[:, 4:], 3, axis=1))


def _object(w, o, motion, end):
    first = _trs(sample(o, 0)[None])
    idx = _node(w.j, name=o["key"], extras=dict(type=o["type"], layoutId=o["key"]),
                **{k: a[0].tolist() for k, a in first.items()})
    if motion and "frames" in o:
        # glTFの四元数は短い弧を選ぶ。120度以内の区間に分けて回転方向と周回数を保つ。
        f = o["frames"]
        rows = [f[0]]
        for a, b in zip(f, f[1:]):
            count = max(1, math.ceil(abs(b[4]-a[4])/120))
            rows.extend(np.linspace(a, b, count+1)[1:])
        if np.float32(end) > np.float32(rows[-1][0]):
            rows.append(np.r_[end, rows[-1][1:]])
        frames = np.array(rows)
        _channel(w, idx, frames[:, 0], **_trs(frames[:, 1:]))
    return idx


def _mesh(w, material, p, N, a, b, tri, mat, obj, parent):
    V, n = p.V[a:b], N[a:b]
    if obj is not None:
        base = rest(obj)
        R = rotz(base[3])
        V = (V - base[:3]) @ R / base[4]
        n = n @ R
    def attr(data, kind, bounds=False):
        return w.acc(np.asarray(data, np.float32), kind, 34962, bounds)
    attrs = dict(POSITION=attr(world_to_glb(V), "VEC3", True), NORMAL=attr(world_to_glb(n), "VEC3"))
    if p.uv is not None: attrs["TEXCOORD_0"] = attr(p.uv[a:b], "VEC2")
    color, primitives = None, []
    for i in np.unique(mat):
        m = p.mats[i]
        if not m.visible: continue
        A = dict(attrs)
        if m.vcol and p.col is not None:
            if color is None: color = attr(np.clip(p.col[a:b, :3], 0, 1), "VEC3")
            A["COLOR_0"] = color
        if "TEXCOORD_0" not in A and any(x is not None for x in (m.texture, m.normal, m.orm)):
            A["TEXCOORD_0"] = attr(np.zeros((b-a, 2)), "VEC2")
        indices = (tri[mat == i] - a).ravel()
        if indices.min() < 0 or indices.max() >= len(V): raise ValueError(f"{p.name}: 配置の境界をまたぐ面です")
        primitives.append(dict(attributes=A, material=material(m, export.holes(p, m)),
                               indices=w.acc(indices.astype(np.uint32), "SCALAR", 34963)))
    if primitives:
        _node(w.j, parent, name=p.name, mesh=len(w.j["meshes"]))
        w.j["meshes"].append(dict(name=p.name, primitives=primitives))


def _geometry(w, world, parents):
    spans = defaultdict(list)
    for o in world.objects:
        for name, a, b in o["spans"]: spans[name].append((a, b, o))
    material = export.materials(w)
    for p in world.parts:
        if not len(p.T) or not any(m.visible for m in p.mats): continue
        export.check_geometry(p)
        N = normals(p.V, p.T, p.weld) if p.N is None else unit(p.N)
        N[np.linalg.norm(N, axis=1) < .5] = [0., 0., 1.]
        pieces = sorted(spans[p.name], key=lambda x:x[0])
        if not pieces:
            _mesh(w, material, p, N, 0, len(p.V), p.T, p.mat, None, None)
            continue
        # 同じ描画メッシュに入った複製を、一度の面の仕分けで分離する。
        ends = np.array([b for a,b,o in pieces])
        group = np.searchsorted(ends, p.T[:,0], side="right")
        order = np.argsort(group, kind="stable")
        if group.max() >= len(pieces): raise ValueError(f"{p.name}: 所属のない面です")
        offsets = np.r_[0, np.cumsum(np.bincount(group, minlength=len(pieces)))]
        for i, (a,b,o) in enumerate(pieces):
            ix = order[offsets[i]:offsets[i+1]]
            if len(ix): _mesh(w, material, p, N, a, b, p.T[ix], p.mat[ix], o, parents[o["key"]])


def _lights(j, world, parents):
    ext = "KHR_lights_punctual"
    if ext not in j.setdefault("extensionsUsed", []): j["extensionsUsed"].append(ext)
    lights = []
    j.setdefault("extensions", {})[ext] = dict(lights=lights)
    def add(kind, color, power, parent=None, **fields):
        c = np.maximum(np.asarray(color, float), 0.)
        peak = max(float(c.max()), 1.)
        _node(j, parent, name=f"{kind}.{len(lights)}", extensions={ext:dict(light=len(lights))}, **fields)
        lights.append(dict(type=kind, color=(c/peak).tolist(), intensity=float(power)*peak))
    sky = world.sky
    _, view = stage.orbit([0.,0.,0.], sky["sun_yaw"], sky["sun_pitch"], 1.)
    rot = Rotation.from_matrix(R_WORLD_GLB @ view[:3,:3].T).as_quat()
    add("directional", lin(sky["sun_color"]), sky["sun_power"], rotation=rot.tolist())
    owners = {o["light"]:o for o in world.objects if "light" in o}
    for i, (x,y,z,c,power,radius) in enumerate(getattr(world, "rest_lights", world.lights)):
        v, parent = np.array([x,y,z]), None
        if i in owners:
            o = owners[i]
            base = rest(o)
            v = (v-base[:3]) @ rotz(base[3]) / base[4]
            parent = parents[o["key"]]
        add("point", c, power, parent, translation=world_to_glb(v).tolist())
        if radius > 0: lights[-1]["range"] = float(radius)


def _camera(w, plan):
    views = np.concatenate([c.view for c in plan.cams])
    q = Rotation.from_matrix(R_WORLD_GLB @ views[:,:3,:3].transpose(0,2,1)).as_quat()
    pos = world_to_glb(np.concatenate([c.eye for c in plan.cams]))
    fov = math.radians(plan.cams[0].fov(0))
    w.j["cameras"] = [dict(type="perspective", perspective=dict(yfov=fov, znear=.03, zfar=1500.,
                           aspectRatio=plan.size[0]/plan.size[1]))]
    index = _node(w.j, name="Camera", camera=0, translation=pos[0].tolist(), rotation=q[0].tolist())
    _channel(w, index, np.arange(plan.F)/plan.fps, translation=pos, rotation=q)
    # glTFの標準ではレンズを動かせない。画角が変わる映像では、動くカメラの子にカットごとのカメラを置く。
    fovs = [np.array([c.fov(i) for i in range(c.n)]) for c in plan.cams]
    if max(np.abs(v-fovs[0][0]).max() for v in fovs) < 1e-6: return
    for k, (c, v) in enumerate(zip(plan.cams, fovs)):
        w.j["cameras"].append(dict(type="perspective", perspective=dict(w.j["cameras"][0]["perspective"], yfov=math.radians(v[0]))))
        extra = dict(shot=k, startFrame=int(c.start), endFrame=int(c.start+c.n-1))
        if np.ptp(v) > 1e-6: extra["yfov"] = np.radians(v).tolist()
        _node(w.j, index, name=f"Camera.shot{k}", camera=len(w.j["cameras"])-1, extras=extra)


def _ball(w, s, plan):
    """素材のボール。動画と同じ位置を1コマずつ書く。出ていないコマは大きさ0（補間させない）→ 書いた数"""
    from .move import ball
    at = [ball.where(s, plan, f) if s.base else None for f in range(plan.F)]
    on = np.array([a is not None for a in at])
    if not on.any(): return 0
    k = np.flatnonzero(on)
    near = k[np.abs(np.arange(plan.F)[:, None] - k).argmin(1)]      # 出ていない間は、いちばん近い出ているコマの位置で待つ
    p = ball.part(at[k[0]][1])
    j, m = w.j, p.mats[0]
    f4 = lambda a: np.ascontiguousarray(a, np.float32)
    prim = dict(attributes=dict(COLOR_0=w.acc(f4(p.col), "VEC3", 34962), POSITION=w.acc(f4(world_to_glb(p.V)), "VEC3", 34962, True), NORMAL=w.acc(f4(world_to_glb(unit(p.V))), "VEC3", 34962)),
                indices=w.acc(p.T.ravel().astype(np.uint32), "SCALAR", 34963), material=export.materials(w, True)(m, False))
    pos = world_to_glb(np.array([at[i][0] for i in near]))
    size = np.repeat(on[:, None], 3, 1) * np.array([at[i][1] for i in near])[:, None] / at[k[0]][1]
    i = _node(j, None, name=ball.NAME, mesh=len(j["meshes"]), translation=pos[0].tolist(), scale=size[0].tolist())
    j["meshes"].append(dict(name=ball.NAME, primitives=[prim]))
    t = np.arange(plan.F) / plan.fps
    turn = Rotation.from_matrix(R_WORLD_GLB @ np.array([at[i][2] for i in near]) @ R_WORLD_GLB.T).as_quat()
    _channel(w, i, t, translation=pos, rotation=turn, scale=size)
    if np.ptp(size) > 1e-8: j["animations"][0]["samplers"][-1]["interpolation"] = "STEP"
    return 1


def _scene_digest(path, length=None):
    """長さ・更新時刻が同じ別保存も識別する。大きなGLBは分割して読む。"""
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with open(path, "rb", opener=opener) as stream:
        if length is not None:
            # 拡張子だけで別の作業ファイルを上書きしない。
            head = stream.read(20)
            size = int.from_bytes(head[12:16], "little")
            if (head[:8] != b"glTF\x02\0\0\0" or head[16:] != b"JSON" or not size or size % 4
                    or int.from_bytes(head[8:12], "little") != length or length < 20 + size):
                raise ValueError(f"既存のファイルがGLBでないため残しました（{path}）")
            stream.seek(0)
        return hashlib.file_digest(stream, "sha256").digest()


def _scene_destination(path):
    """場面を組む前に、出力名と既存のファイルを照合する。"""
    from .graphics import save_state
    if os.path.basename(path) in ("", ".", ".."):
        raise IsADirectoryError(f"場面のGLBにはファイル名が必要です（{path}）")
    dest = Path(path).absolute()
    if dest.suffix.casefold() != ".glb":
        raise ValueError(f"場面の出力には .glb を指定してください（{path}）")
    parent = dest.parent.resolve()
    anchor = parent
    while not anchor.exists():
        if anchor == anchor.parent:
            raise FileNotFoundError(f"出力先のドライブを確認してください（{anchor}）")
        if anchor.suffix.casefold() in (".json", ".save"):
            raise ValueError(f"作品の設定や進行の名前でフォルダを作れません（{anchor}）")
        anchor = anchor.parent
    directory = anchor.stat()
    before = save_state(dest)
    original = _scene_digest(dest, before[2]) if before is not None else None

    def check():
        if (dest.parent.resolve() != parent or not os.path.samestat(directory, anchor.stat())
                or save_state(dest) != before):
            raise ValueError(f"場面の作成中に保存先が変わりました（{dest}）")

    def save(writer):
        from .file_move import move_new, swap
        from .graphics import _cleanup_temp
        data = export.glb_bytes(writer)
        check()
        parent.mkdir(parents=True, exist_ok=True)
        check()
        temp = None
        written = False
        try:
            with tempfile.NamedTemporaryFile(dir=parent, delete=False) as stream:
                owner = os.fstat(stream.fileno())
                temp = Path(stream.name)
                if before is not None and os.name != "nt":
                    os.fchmod(stream.fileno(), before[-1] & 0o777)
                if stream.write(data) != len(data):
                    raise OSError("場面GLBの書き込みが途中で止まりました")
                stream.flush()
                owner = os.fstat(stream.fileno())
                written = True
                os.fsync(stream.fileno())
            ready = save_state(temp)
            if (ready is None or ready[:3] != (owner.st_dev, owner.st_ino, len(data))
                    or _scene_digest(temp) != hashlib.sha256(data).digest() or save_state(temp) != ready):
                raise ValueError(f"一時出力が変わりました（{temp}）")
            check()
            if before is None:
                move_new(temp, dest)
            elif os.name == "nt":
                os.replace(temp, dest)
            else:
                swap(temp, dest)
                old, temp = temp, None  # 交換後は元の作品。失敗時の自動削除から外す。
                placed = save_state(dest)
                if placed is None or placed[:4] != ready[:4]:
                    raise ValueError(f"保存直後にGLBが変わりました。元の作品は {old} にあります")
                # 交換直前にリンクや読み取り専用に変わった原本も、開かずに元へ戻す。
                prior = old.lstat()
                try:
                    previous = save_state(old)
                except (ValueError, PermissionError):
                    previous = None
                if (previous is None or previous[:4] != before[:4] or previous[-1] != before[-1]
                        or _scene_digest(old) != original):
                    now = old.lstat()
                    if (save_state(dest) == placed and os.path.samestat(prior, now)
                            and prior.st_ctime_ns == now.st_ctime_ns):
                        swap(old, dest)
                        _cleanup_temp(old, owner, data, written=True)
                        raise ValueError(f"交換直前の別の保存を元に戻しました（{dest}）")
                    raise ValueError(f"交換直前に別の保存がありました（{dest}、{old}）")
                if save_state(old) != previous or save_state(dest) != placed:
                    raise ValueError(f"交換中に保存がありました（{dest}、{old}）")
                old.unlink()
                return
            temp = None
            placed = save_state(dest)
            if placed is None or placed[:4] != ready[:4]:
                raise ValueError(f"保存直後にGLBが変わりました（{dest}）")
        finally:
            if temp is not None:
                _cleanup_temp(temp, owner, data, written=written)

    return save


def write(path, s, motion=False, mode="replay"):
    """既存の人物出力と同じバッファ・クリップへ場面を追加する。"""
    save = _scene_destination(path)
    w, world = export.ExportWriter(), s.world
    j = w.j
    movie = s.spec.get("movie")
    plan = s.plan(movie["shots"], movie["fps"], movie["size"]) if movie and motion else None
    if plan is not None:
        from .swing import walk
        plan = walk(s, plan)        # 動画と同じ揺れにする
    if motion and not movie and not world.tracked:
        raise ValueError("--scene --motion には配置キーまたは movie.shots が必要です")
    info = dict(bones=0, weight_channels=0, non_commercial=[])
    if s.base:
        clips = []
        if plan is not None:
            # 姿勢に地面高を加える。骨格ではZが上で、GLB変換時にscaleが掛かる。
            pos = plan.P + plan.root[None, :, :3, 3] / s.scale
            clips.append(("movie", plan.D, pos, plan.fps, plan.w))
            info["non_commercial"] = plan.report.get("non_commercial", [])
            info["physics"] = [{k:v.get(k) for k in ("shot","motion","result","issues")}
                               for v in plan.report.get("shots", [])]
        base = s.base
        # 再開した工程では人物に出典が付かず、使い回した人物には別の場面の出典が残る。
        # 動画と同じ工程の記録を使う。出典欄のない旧記録は従来の人物側の値を保つ。
        if plan is not None and "credits" in plan.report:
            from .move.packs import credit_lines
            base = copy(base)
            base.credits = credit_lines(plan.report)
        info.update(export.glb(path, base, s.scale, clips, mode=mode, writer=w))
        # 出典を出力しない旧版の人物ライターでも、場面側で同じ記録を残す。
        if clips and getattr(base, "credits", None) and "credits" not in info:
            credits = list(base.credits)
            j["asset"].setdefault("copyright", " / ".join(credits))
            info["credits"] = credits
    j.setdefault("extras", {}).update(exportMode=mode, sceneExport=True, sky=world.sky)
    end = (plan.F-1)/plan.fps if plan is not None else 0.
    parents = {o["key"]:_object(w, o, motion, end) for o in world.objects}
    _geometry(w, world, parents)
    if not j["meshes"]: raise ValueError("場面に書き出せる面がありません")
    _lights(j, world, parents)
    if plan is not None:
        _camera(w, plan)
        info["balls"] = _ball(w, s, plan)
    for m in j["materials"]:
        p = m["pbrMetallicRoughness"]
        p["baseColorFactor"] = np.clip(p["baseColorFactor"],0,1).tolist()
    save(w)
    return info | dict(path=str(path), scene=True, mode=mode, parts=len(j["meshes"]), objects=len(parents),
                       materials=len(j["materials"]), lights=len(j["extensions"]["KHR_lights_punctual"]["lights"]),
                       clips=[a["name"] for a in j.get("animations",[])],
                       tracks=len(world.tracked) if motion else 0, world_notes=world.notes)
