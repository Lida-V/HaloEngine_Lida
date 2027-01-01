"""Halo が出力した人物GLBのフレーム再生。座標は世界の m、正面は -Y。
離散コマに焼いた表情と視点補正をそのまま使う。カメラによる再補正は行わない。
"""
import hashlib
import io
import numpy as np
from scipy.spatial.transform import Rotation

from .geom import Material, Part
from .glb import Glb


class Replay:
    """専用の1スキン、共有頂点、全チャンネル同一時刻のGLBを扱う。"""

    def __init__(self, path, clip=0):
        g = Glb(path)
        j = g.j
        if len(j.get("skins", [])) != 1 or not j.get("animations"):
            raise ValueError("人物1体の動き付きGLBを指定してください")
        skin = j["skins"][0]
        anim = j["animations"][clip]
        joints = skin["joints"]
        nodes = j["nodes"]
        self.bones = [nodes[i]["name"] for i in joints]
        inv = g.acc(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
        parents = {c:i for i in joints for c in nodes[i].get("children", [])}
        self.times = None
        tracks = {}
        for channel in anim["channels"]:
            sampler = anim["samplers"][channel["sampler"]]
            target = channel["target"]
            t = g.acc(sampler["input"]).ravel()
            if self.times is None:
                self.times = t
            if not np.array_equal(t,self.times) or not len(t) or np.any(np.diff(t)<=0):
                raise ValueError("アニメーションの時刻列が揃っていません")
            key = (target["node"], target["path"])
            if key in tracks or key[1] not in ("translation","rotation","weights"):
                raise ValueError(f"未対応または重複したチャンネル {key}")
            tracks[key] = g.acc(sampler["output"]).reshape(len(t),-1)
        if self.times is None:
            raise ValueError("コマがありません")
        self.frames = len(self.times)
        # 全骨の四元数を一括で回転行列へ変換（scipy の呼び出し回数を骨数→1回化）
        n_j = len(joints)
        q_all = np.stack([tracks[i, "rotation"] for i in joints], axis=0)
        R_all = Rotation.from_quat(q_all.reshape(n_j * self.frames, 4)).as_matrix().reshape(n_j, self.frames, 3, 3)
        world = {}
        for ji, i in enumerate(joints):
            local = np.empty((self.frames, 4, 4), dtype=R_all.dtype)
            local[:, :3, :3] = R_all[ji]
            local[:, :3, 3] = tracks.get((i, "translation"), nodes[i]["translation"])
            local[:, 3, :3] = 0.0
            local[:, 3, 3] = 1.0
            world[i] = world[parents[i]] @ local if i in parents else local
        self.matrices = (np.stack([world[i] for i in joints], 1) @ inv)[:, :, :3]
        self.parts, self.skin, self.weights = {}, {}, {}
        materials = {}
        # 復号済み画像の再利用は __init__ 内のローカル辞書に限定し、解放後の残留や別 GLB との混入を防ぐ
        decoded_by_src = {}
        decoded_by_digest = {}
        img_stats = {"requests": 0, "decode_calls": 0, "src_hits": 0, "digest_hits": 0}
        def material(i):
            if i not in materials:
                from PIL import Image
                spec = j["materials"][i]
                pbr = spec["pbrMetallicRoughness"]
                color = pbr["baseColorFactor"]
                texture = None
                if "baseColorTexture" in pbr:
                    src = j["textures"][pbr["baseColorTexture"]["index"]]["source"]
                    img_stats["requests"] += 1
                    if src in decoded_by_src:
                        img_stats["src_hits"] += 1
                        texture = decoded_by_src[src].copy()
                    else:
                        raw = g.image(src)
                        digest = (len(raw), hashlib.sha256(raw).digest())
                        if digest in decoded_by_digest:
                            img_stats["digest_hits"] += 1
                            arr = decoded_by_digest[digest]
                        else:
                            img_stats["decode_calls"] += 1
                            with Image.open(io.BytesIO(raw)) as im:
                                arr = np.asarray(im.convert("RGB")).copy()
                            decoded_by_digest[digest] = arr
                        decoded_by_src[src] = arr
                        texture = arr.copy()
                materials[i] = Material(spec["name"],tuple(color[:3]),texture=texture,
                                        alpha=color[3],double=spec.get("doubleSided",False))
            return materials[i]

        for i,node in enumerate(nodes):
            if "mesh" not in node: continue
            mesh = j["meshes"][node["mesh"]]
            name = mesh["name"]
            primitives = mesh["primitives"]
            a = primitives[0]["attributes"]
            if name in self.parts or node.get("skin")!=0 or any(
                    p["attributes"]["POSITION"]!=a["POSITION"] for p in primitives):
                raise ValueError(f"未対応の部品構成 {name}")
            triangles, slots, mats = [], [], []
            col = None
            for k,p in enumerate(primitives):
                tri = g.acc(p["indices"]).reshape(-1,3)
                triangles.append(tri)
                slots.append(np.full(len(tri),k))
                mat = material(p["material"])
                if "COLOR_0" in p["attributes"]:
                    mat.vcol = True
                    col = g.acc(p["attributes"]["COLOR_0"])[:,:3]
                mats.append(mat)
            keys = mesh.get("extras",{}).get("targetNames",[])
            targets = primitives[0].get("targets",[])
            w = tracks.get((i,"weights"),np.zeros((self.frames,len(keys))))
            if len(keys)!=len(targets) or w.shape[1]!=len(keys) or len(set(keys))!=len(keys):
                raise ValueError(f"表情数不一致 {name}")
            offsets = {key:g.acc(target["POSITION"]) for key,target in zip(keys,targets)}
            self.parts[name] = Part(name,g.acc(a["POSITION"]),np.vstack(triangles),mats,
                                    np.concatenate(slots),keys=offsets,col=col,
                                    uv=g.acc(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else None)
            self.skin[name] = g.acc(a["JOINTS_0"]),g.acc(a["WEIGHTS_0"])
            self.weights[name] = w
        self.image_load_stats = img_stats

    def vertices(self, frame):
        """各部品の変形後の頂点。姿勢補正を含むモーフを掛けてから骨を適用する。"""
        if not 0 <= frame < self.frames: raise IndexError(frame)
        matrices = self.matrices[frame]
        points = {}
        for name, part in self.parts.items():
            w_frame = self.weights[name][frame]
            v = part.V
            copied = False
            for scale, delta in zip(w_frame, part.keys.values()):
                if scale:
                    if not copied:
                        v = part.V.copy()
                        copied = True
                    v += scale * delta
            joints, weights = self.skin[name]
            if weights.shape[1] == 4:
                # 4スロット重み付き行列ブレンドを展開し、4次元中間テンソルと einsum を回避
                m = matrices[joints[:, 0]] * weights[:, 0, None, None]
                m += matrices[joints[:, 1]] * weights[:, 1, None, None]
                m += matrices[joints[:, 2]] * weights[:, 2, None, None]
                m += matrices[joints[:, 3]] * weights[:, 3, None, None]
            else:
                m = np.einsum("ij,ijab->iab", weights, matrices[joints])
            p = (m[:, :, :3] @ v[:, :, None])[..., 0] + m[:, :, 3]
            points[name] = p[:, [0, 2, 1]] * [1, -1, 1]
        return points

    def show(self, renderer, frame):
        for name, vertices in self.vertices(frame).items():
            renderer.add(self.parts[name], V=vertices)
