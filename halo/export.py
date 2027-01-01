# Copyright (c) 2026 Lida
"""GLB の書き出し。骨・重み・表情・画像・動きつき。正面 +Z・左 +X・上 +Y・m。"""
import io
import os
from pathlib import Path
import numpy as np
from .core.geom import *
from .core.glb import Writer
from .core.render import REAL


def _img(a, lossy=True, keep=False):
    from PIL import Image
    b = io.BytesIO()
    arr = np.asarray(a, np.uint8)
    if keep:                                                                           # 透明な部分を持つ画像。JPEG には入らない
        Image.fromarray(arr).save(b, "PNG")
        return b.getvalue(), "image/png"
    if lossy:
        Image.fromarray(arr[..., :3]).save(b, "JPEG", quality=95)
        return b.getvalue(), "image/jpeg"
    Image.fromarray(arr[..., :3]).save(b, "PNG")
    return b.getvalue(), "image/png"


def holes(p, m):
    """画像の透明な部分を抜いて描く材質か。描画（core.render）と同じ決まり"""
    if m.texture is None or np.ndim(m.texture) != 3 or np.shape(m.texture)[2] != 4: return False
    if not p.W: return bool(m.cutout)
    from .world.rain_garment import cutout
    return cutout(m, p.name)


def materials(w, pbr=True):
    """人物と背景の材質・画像を同じ規則で登録する。"""
    j, tex, mat = w.j, {}, {}
    def add_tex(arr, key, lossy=True, keep=False):
        if key not in tex:
            b, t = _img(arr, lossy=lossy, keep=keep)
            j.setdefault("images", []).append(dict(bufferView=w.blob(b), mimeType=t))
            j.setdefault("textures", []).append(dict(source=len(j["images"]) - 1))
            tex[key] = len(j["textures"]) - 1
        return tex[key]
    def material(m, cut=False):
        """cut: 画像の透明な部分を抜いて描く材質（描画と同じ判定を holes で行う）"""
        if (id(m), cut) in mat: return mat[id(m), cut]
        if pbr:
            ro_def, mt_def = REAL.get(m.role, (.8, 0., 0., None))[:2]
            has_orm = m.orm is not None
            # glTF は factor * texture のため、orm 使用時に未指定なら factor=1.0 にしてテクスチャ値をそのまま効かせる
            rough = float(np.clip((1.0 if has_orm else ro_def) if m.rough is None else m.rough, 0.0, 1.0))
            metal = float(np.clip((1.0 if has_orm else mt_def) if m.metal is None else m.metal, 0.0, 1.0))
        else:
            rough = .45 if m.role == "metal" else .8
            metal = .6 if m.role == "metal" else 0.
        d = dict(name=m.name, doubleSided=bool(m.double), pbrMetallicRoughness=dict(baseColorFactor=[*map(float, m.color[:3]), float(m.alpha)], metallicFactor=metal, roughnessFactor=rough))
        if m.texture is not None:
            a = m.texture
            if m.iris: L = (np.asarray(a[..., :3], float) / 255 @ [.2126, .7152, .0722]); c = np.stack([np.interp(L, [0, .12, .34, .66, .95], [.05 * m.iris[0][q], .45 * m.iris[0][q], m.iris[0][q], m.iris[1][q], 1]) for q in range(3)], -1); a = (np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055).clip(0, 1) * 255).astype(np.uint8)
            k = ("bc", id(m.texture), id(m) if m.iris else 0, cut)
            d["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=add_tex(a, k, lossy=True, keep=cut))
        if pbr:
            if m.normal is not None:
                d["normalTexture"] = dict(index=add_tex(m.normal, ("nm", id(m.normal)), lossy=False))
            if m.orm is not None:
                oi = add_tex(m.orm, ("orm", id(m.orm)), lossy=False)
                d["pbrMetallicRoughness"]["metallicRoughnessTexture"] = dict(index=oi)
                d["occlusionTexture"] = dict(index=oi)
            if m.emit and m.emit > 0:
                em = [float(max(0.0, c * m.emit)) for c in m.color[:3]]
                peak = max(em)
                if peak > 1.0:
                    d["emissiveFactor"] = [v / peak for v in em]
                    d.setdefault("extensions", {})["KHR_materials_emissive_strength"] = dict(emissiveStrength=float(peak))
                    used = j.setdefault("extensionsUsed", [])
                    if "KHR_materials_emissive_strength" not in used: used.append("KHR_materials_emissive_strength")
                elif peak > 0.0:
                    d["emissiveFactor"] = em
        if cut: d.update(alphaMode="MASK", alphaCutoff=.5)
        elif m.alpha < 1: d["alphaMode"] = "BLEND"
        j["materials"].append(d); mat[id(m), cut] = len(j["materials"]) - 1; return mat[id(m), cut]
    return material


def _skin_weights(w_dict, rig_index, n_verts, k=4):
    """描画と同じ順序で出力用の骨を選ぶ。制作中の重みは書き換えない。"""
    from .modeling import skin_weights
    return skin_weights(w_dict, rig_index, n_verts, k)


def check_geometry(part):
    """番号を符号なしに変換する前に、元の頂点と材質の範囲を確認する。"""
    n = len(part.V)
    if part.V.shape != (n, 3) or (part.N is not None and part.N.shape != (n, 3)):
        raise ValueError(f"{part.name}: 頂点と法線の形が不正です")
    if not np.isfinite(part.V).all() or (part.N is not None and not np.isfinite(part.N).all()):
        raise ValueError(f"{part.name}: 頂点または法線に有限でない値があります")
    if part.uv is not None and part.uv.shape != (n, 2):
        raise ValueError(f"{part.name}: UVの数または形が不正です")
    for label, array, shape, limit in (("三角形", part.T, (len(part.T), 3), n),
                                       ("材質", part.mat, (len(part.T),), len(part.mats))):
        if (array.shape != shape or array.dtype.kind not in "iu"
                or (array.size and (array.min() < 0 or array.max() >= limit))):
            raise ValueError(f"{part.name}: {label}の配列の形または番号が不正です")


def _positive(value, label):
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer))
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{label}は正の有限値で指定してください")


class ExportWriter(Writer):
    """人物・場面・静止物の数値はGLBに詰める精度でも検査する。"""
    def acc(self, a, *args, **kwargs):
        if not np.isfinite(a).all():
            raise ValueError("GLBの配列に有限でない値があります")
        return super().acc(a, *args, **kwargs)

    def sparse(self, d):
        # NaN は動いた点の選別で消えるため、しきい値を当てる前に止める。
        limit = np.finfo(np.float32).max
        if not np.isfinite(d).all() or (d.size and (d.min() < -limit or d.max() > limit)):
            raise ValueError("GLBの変形には32ビットで表せる有限な値が必要です")
        return super().sparse(d)


def _check_glb_layout(doc, length):
    """自前のWriterは1配列につき1区画。大きな配列は展開せず、宣言と実際の配置を比べる。"""
    from .core.glb import CT, NC
    views = doc.get("bufferViews", [])
    arrays = doc.get("accessors", [])
    if not isinstance(views, list) or not isinstance(arrays, list):
        raise ValueError("GLBの区画または配列の一覧が不正です")
    cursor = 0
    for i, view in enumerate(views):
        if (not isinstance(view, dict) or type(view.get("buffer")) is not int or view["buffer"] != 0
                or type(view.get("byteOffset")) is not int or view["byteOffset"] != cursor
                or type(view.get("byteLength")) is not int or view["byteLength"] <= 0
                or "byteStride" in view):
            raise ValueError(f"GLBの区画 {i} の位置または長さが不正です")
        cursor = (cursor + view["byteLength"] + 3) & ~3
    if cursor != length:
        raise ValueError("GLBの区画とバイナリの長さが一致しません")

    def check_size(ref, size, index):
        slot = ref.get("bufferView") if isinstance(ref, dict) else None
        if (type(slot) is not int or not 0 <= slot < len(views)
                or "byteOffset" in ref or views[slot]["byteLength"] != size):
            raise ValueError(f"GLBの配列 {index} と参照先の長さが一致しません")

    for i, array in enumerate(arrays):
        if (not isinstance(array, dict) or type(array.get("count")) is not int or array["count"] <= 0
                or type(array.get("componentType")) is not int or array["componentType"] not in CT
                or not isinstance(array.get("type"), str) or array["type"] not in NC):
            raise ValueError(f"GLBの配列 {i} の型または件数が不正です")
        width = np.dtype(CT[array["componentType"]]).itemsize * NC[array["type"]]
        if "sparse" not in array:
            check_size(array, array["count"] * width, i)
            continue
        sparse = array["sparse"]
        if (not isinstance(sparse, dict) or "bufferView" in array
                or type(sparse.get("count")) is not int or not 0 < sparse["count"] <= array["count"]
                or not isinstance(sparse.get("indices"), dict)
                or type(sparse["indices"].get("componentType")) is not int
                or sparse["indices"]["componentType"] != 5125):
            raise ValueError(f"GLBの変形配列 {i} の頂点番号または件数が不正です")
        check_size(sparse["indices"], sparse["count"] * 4, i)
        check_size(sparse.get("values"), sparse["count"] * width, i)


def glb_bytes(writer):
    """自前の出力はJSONとバイナリの2区画。宣言長を実際の境界と照合する。"""
    from .graphics import read_for_save
    raw = writer.to_bytes()
    size = int.from_bytes(raw[12:16], "little")
    end = 20 + size
    if (raw[:8] != b"glTF\x02\0\0\0" or int.from_bytes(raw[8:12], "little") != len(raw)
            or raw[16:20] != b"JSON" or size % 4 or end + 8 > len(raw)):
        raise ValueError("GLBの長さまたはJSONの区画が不正です")
    doc = read_for_save(raw[20:end].decode("utf8"))
    length = int.from_bytes(raw[end:end+4], "little")
    if (raw[end+4:end+8] != b"BIN\0" or length % 4 or end + 8 + length != len(raw)
            or doc.get("buffers") != [{"byteLength": length}]
            or type(doc["buffers"][0]["byteLength"]) is not int):
        raise ValueError("GLBのバイナリの長さまたは区画が不正です")
    _check_glb_layout(doc, length)
    return raw


class GlbOutput:
    """組み立て開始時の保存先を記録し、書き上がりを照合してから入れ替える。"""
    def __init__(self, path):
        from .file_move import parent_guard
        from .portable import _output_state
        if os.path.basename(path) in ("", ".", ".."):
            raise IsADirectoryError(f"GLBの出力先にはファイル名を指定してください（{path}）")
        self.path = Path(path)
        self.check_parent = parent_guard(self.path, "GLB", ValueError)
        self.before = _output_state(self.path)
        if self.before is not None and self.path.suffix.lower() != ".glb":
            raise ValueError(f"GLB以外のファイルには上書きできません: {self.path}")
        if self.path.name.lower().endswith(".json"):
            raise ValueError(f"作品の設定ファイルには保存できません。.glb を指定してください（{path}）")

    def save(self, writer):
        from .portable import save_documents
        raw = glb_bytes(writer)
        self.check_parent()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.check_parent()
        save_documents({self.path: raw}, {self.path: self.before}, {})


def glb(path, base, scale=1., clips=(), keys=None, mode="replay", pbr=True, *, writer=None, weight_eps=1e-4):
    """clips: [(名前, D, P, fps[, 表情の時系列])]。5項目のときは姿勢補正も含める。
    mode: "replay"（従来互換・全ターゲット）/ "standard"（外部ツール互換・AFXF_* を除外）。
    pbr: True で rough / metal / emit / normal / orm（＋REAL[role]既定値）を glTF PBR 項目へ出力。
    weight_eps: 表情重みを 0 化する絶対値閾値（既定 1e-4、0.0 で全値保持）。"""
    if mode not in ("standard", "replay"):
        raise ValueError(f"mode: {mode!r} は使えません。使えるのは standard, replay")
    if isinstance(weight_eps, bool) or not isinstance(weight_eps, (int, float, np.floating, np.integer)):
        raise ValueError(f"weight_eps は有限な 0 以上の数値にしてください: {weight_eps!r}")
    weight_eps = float(weight_eps)
    if not np.isfinite(weight_eps) or weight_eps < 0.0:
        raise ValueError(f"weight_eps は有限な 0 以上の数値にしてください: {weight_eps!r}")
    _positive(scale, "GLBの倍率")
    output = GlbOutput(path) if writer is None else None
    w = ExportWriter() if writer is None else writer; j = w.j; j["extras"] = dict(exportMode=mode); rig = base.rig; yz = lambda v: np.asarray(v, float)[..., [1, 2, 0]]; f4 = lambda a: np.ascontiguousarray(a, np.float32); H = yz(rig.H) * scale; nb = len(rig.names)
    for i, n in enumerate(rig.names): p = rig.p[i]; j["nodes"].append(dict(name=n, translation=(H[i] - (H[p] if p >= 0 else 0)).tolist()))
    for i in range(nb):
        k = [c for c in range(nb) if rig.p[c] == i]
        if k: j["nodes"][i]["children"] = k
    B = np.tile(np.eye(4), (nb, 1, 1)); B[:, :3, 3] = -H; j["skins"] = [dict(joints=list(range(nb)), inverseBindMatrices=w.acc(f4(B.transpose(0, 2, 1).reshape(nb, 16)), "MAT4"))]; top = [i for i in range(nb) if rig.p[i] < 0]
    material = materials(w, pbr)
    from .modeling.weights import output_skin
    excluded_targets = 0
    for n, p in base.parts.items():
        if n in getattr(base, "helpers", []): continue
        check_geometry(p)
        V = yz(p.V) * scale; N = yz(unit(p.N) if p.N is not None else normals(p.V, p.T, p.weld)); J, q = output_skin(p,rig.i)
        if (J.shape != (len(V), 4) or q.shape != J.shape or J.dtype.kind not in "iu"
                or (J.size and (J.min() < 0 or J.max() >= min(nb, 65536))) or np.any(q < 0)):
            raise ValueError(f"{n}: GLBの骨番号または重みが不正です")
        at = dict(POSITION=w.acc(f4(V), "VEC3", 34962, True), NORMAL=w.acc(f4(N), "VEC3", 34962), JOINTS_0=w.acc(np.ascontiguousarray(J, np.uint8 if nb < 256 else np.uint16), "VEC4", 34962), WEIGHTS_0=w.acc(f4(q), "VEC4", 34962))
        if p.uv is not None: at["TEXCOORD_0"] = w.acc(f4(p.uv), "VEC2", 34962)
        cand = [k for k in p.keys if keys is None or k in keys]
        if mode == "standard":
            kn = [k for k in cand if not k.startswith("AFXF_")]
            excluded_targets += len(cand) - len(kn)
        else:
            kn = cand
        for k in kn:
            if np.shape(p.keys[k]) != p.V.shape:
                raise ValueError(f"{n}/{k}: 変形の頂点数または形が一致しません")
        tg = [dict(POSITION=w.sparse(yz(p.keys[k]) * scale)) for k in kn]; prim = []; col = None
        for i in np.unique(p.mat):
            a = dict(at)
            if p.mats[i].vcol and p.col is not None: col = w.acc(f4(np.c_[p.col[:, :3], np.ones(len(V))]), "VEC4", 34962) if col is None else col; a["COLOR_0"] = col
            d = dict(attributes=a, indices=w.acc(np.ascontiguousarray(p.T[p.mat == i].ravel(), np.uint32), "SCALAR", 34963), material=material(p.mats[i], holes(p, p.mats[i])))
            if tg: d["targets"] = tg
            prim.append(d)
        me = dict(name=n, primitives=prim)
        if kn: me["weights"], me["extras"] = [0.] * len(kn), dict(targetNames=kn)
        j["meshes"].append(me); j["nodes"].append(dict(name=n, mesh=len(j["meshes"]) - 1, skin=0)); top.append(len(j["nodes"]) - 1)
    j["scenes"][0]["nodes"] = top
    from scipy.spatial.transform import Rotation as R
    weight_channels = 0
    p_arr = np.asarray(rig.p, dtype=np.int64)
    has_p = p_arr >= 0
    cp = np.flatnonzero(has_p)
    cp_par = p_arr[cp]
    for clip in clips:
        name, D, P, fps = clip[:4]
        _positive(fps, f"{name}のfps")
        if (D.ndim != 4 or D.shape[0] != nb or D.shape[2:] != (3, 3) or not D.shape[1]
                or P.shape != D.shape[:2] + (3,) or not np.isfinite(D).all() or not np.isfinite(P).all()):
            raise ValueError(f"{name}: 骨の回転・位置の形または数値が不正です")
        F = D.shape[1]
        times = f4(np.arange(F) / fps)
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"{name}: GLBでコマの時刻を区別できません")
        t = w.acc(times, "SCALAR", None, True); ch, sm = [], []
        # 全骨分のローカル回転・位置を一括変換し、Rotation.from_matrix の呼び出しを1回化
        L_all = D.copy()
        x_all = P.copy()
        if len(cp):
            Dp = D[cp_par]
            L_all[cp] = np.swapaxes(Dp, -1, -2) @ D[cp]
            x_all[cp] = np.einsum("bfji,bfj->bfi", Dp, P[cp] - P[cp_par])
        # Q = I[[1, 2, 0]] のため Q @ L @ Q.T は軸並べ替えと厳密一致
        M_all = L_all[:, :, [1, 2, 0], :][:, :, :, [1, 2, 0]]
        q_all = R.from_matrix(M_all.reshape(nb * F, 3, 3)).as_quat().reshape(nb, F, 4)
        if F > 1:
            dots = (q_all[:, 1:] * q_all[:, :-1]).sum(axis=2)
            signs = np.cumprod(np.concatenate([np.ones((nb, 1)), np.where(dots < 0, -1.0, 1.0)], axis=1), axis=1)
            q_all = q_all * signs[:, :, None]
        ptp_x = np.ptp(x_all, axis=1).max(axis=1)
        x_glb = f4(x_all[..., [1, 2, 0]] * scale)
        q_f32 = f4(q_all)
        for i in range(nb):
            sm.append(dict(input=t, output=w.acc(q_f32[i], "VEC4"), interpolation="LINEAR")); ch.append(dict(sampler=len(sm) - 1, target=dict(node=i, path="rotation")))
            if not has_p[i] or ptp_x[i] > 1e-5: sm.append(dict(input=t, output=w.acc(x_glb[i], "VEC3"), interpolation="LINEAR")); ch.append(dict(sampler=len(sm) - 1, target=dict(node=i, path="translation")))
        if len(clip) == 5:
            # Renderer.pose と同じく、姿勢補正と表情を加算。各メッシュのキー順にコマごとに並べる。
            values = dict(base.drive(D))
            for key, v in clip[4].items():
                values[key] = np.asarray(v) + values.get(key, 0.)
            for node, obj in enumerate(j["nodes"]):
                if "mesh" not in obj: continue
                names = j["meshes"][obj["mesh"]].get("extras", {}).get("targetNames", [])
                if not names: continue
                weights = np.zeros((F, len(names)), np.float32)
                for col, key in enumerate(names):
                    if key in values: weights[:, col] = np.ravel(values[key])
                if not np.isfinite(weights).all(): raise ValueError(f"{name}/{obj['name']}: 表情に有限でない値があります")
                if weight_eps > 0.0:
                    weights[np.abs(weights) <= weight_eps] = 0
                if not weights.any(): continue
                sm.append(dict(input=t, output=w.acc(weights.ravel(), "SCALAR"), interpolation="LINEAR"))
                ch.append(dict(sampler=len(sm) - 1, target=dict(node=node, path="weights")))
                weight_channels += 1
        j.setdefault("animations", []).append(dict(name=name, channels=ch, samplers=sm))
    credits = list(getattr(base, "credits", ())) if len(clips) else []      # 出典の表示が要る動きを、この人物で使った
    if credits: j["asset"]["copyright"] = " / ".join(credits)
    if output is not None:
        output.save(w)
    return dict(path=str(path), mode=mode, pbr=bool(pbr), excluded_targets=excluded_targets, parts=len(j["meshes"]), bones=nb, materials=len(j["materials"]), expressions=len({k for m in j["meshes"] for k in m.get("extras", {}).get("targetNames", [])}), weight_channels=weight_channels, clips=[c[0] for c in clips], **(dict(credits=credits) if credits else {}))
