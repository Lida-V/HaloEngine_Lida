"""制作専用。人物・弾性メッシュ・破壊の動きを通常のGLBに保存。実行時の物理設定は変更しない。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..core import coords
from ..core.glb import Glb, Writer
from .settings import unique


def read(path):
    return json.loads(path.read_text("utf-8-sig"), object_pairs_hook=unique)


def actor(source, out, settings=None, fem=None):
    from .. import spec
    from ..film.output_match import Frames, write_glb, compare_glb, PASS
    from ..stage import Stage
    from .actor import mounted
    from .settings import load, movie, PROFILE

    scene = spec.normalize(read(source/"project.json"))
    clip = scene["movie"]
    if not clip["shots"] or not scene.get("character"):
        raise ValueError("人物とモーションのある作品を指定してください")
    # 共有の映像用演算を呼ぶ。追加の肌の変形だけは選択されたときに限る。
    cfg = None
    if settings is not None:
        if settings == "profile" and not (source/PROFILE).is_file():
            raise ValueError("作品の人物設定が未保存です")
        cfg = movie(load(source)) if settings == "profile" else read(Path(settings))
    stage = Stage(scene, source, plan_only=True)
    plan = stage.plan(clip["shots"], clip["fps"], clip["size"])
    if fem is not None:
        if settings is not None:
            raise ValueError("局所変形と全身FEMの二重適用はできません")
        from .fem.body import mounted as volume_motion
        simulation = volume_motion(stage, plan, read(fem))
    else:
        simulation = mounted(stage, plan, cfg)
    with simulation as (p, report):
        frames = Frames(stage, p)
        write_glb(frames, out)
        check, _ = compare_glb(frames, out)
        if check["result"] != PASS:
            raise ValueError(f"人物の再生結果が不一致です {check['structure'][:2]} {check['counts']}")
        return dict(frames=p.F, fps=p.fps, chains=len(stage.base.chains), fem=report if fem is not None else None,
                    vertices=check["vertices"], replay_error_mm=check["max"]["surface"]["mm"],
                    motion_ok=bool(plan.report["ok"]), softbody=report["enabled"],
                    soft_frames=sum(k.startswith("SB01.") for k in p.w))


class Animation:
    def __init__(self, name, frames, fps):
        self.w = Writer()
        self.clip = dict(name=name, channels=[], samplers=[])
        self.w.j["animations"] = [self.clip]
        self.time = self.w.acc(np.arange(frames, dtype=np.float32)/float(fps), "SCALAR", mm=True)

    def surface(self, name, vertices, faces, targets=None):
        w = self.w
        node = len(w.j["nodes"])
        xyz = w.acc(np.asarray(vertices, np.float32), "VEC3", 34962, True)
        idx = w.acc(np.asarray(faces, np.uint32).ravel(), "SCALAR", 34963)
        part = dict(attributes=dict(POSITION=xyz), indices=idx)
        if targets:
            part["targets"] = targets
        w.j["nodes"].append(dict(name=name, mesh=len(w.j["meshes"])))
        w.j["scenes"][0]["nodes"].append(node)
        w.j["meshes"].append(dict(name=name, primitives=[part]))
        return node

    def track(self, node, path, values, kind):
        output = self.w.acc(np.asarray(values, np.float32), kind)
        self.clip["channels"].append(dict(sampler=len(self.clip["samplers"]), target=dict(node=node, path=path)))
        self.clip["samplers"].append(dict(input=self.time, output=output, interpolation="LINEAR"))


def mesh(source, out, poses, settings):
    from . import deform
    cfg, path = read(settings), read(poses)
    if not isinstance(cfg, dict) or not {"fps", "regions"} <= cfg.keys() or cfg.keys()-{"fps","regions","arm","max_mm"}:
        raise ValueError("fps、regions、任意のarmとmax_mmを指定してください")
    if not isinstance(path, list) or not 3 <= len(path) <= 600:
        raise ValueError("短いカットに分けて3〜600コマの姿勢を指定してください")
    with np.load(source, allow_pickle=False) as data:
        v, faces = data["vertices"], data["faces"]
        weights = data["weights"] if "weights" in data else None
    if v.ndim == 2:
        v = np.broadcast_to(v, (len(path), *v.shape))
    if (v.ndim != 3 or v.shape[0] != len(path) or v.shape[2] != 3 or v.size > 12_000_000
            or faces.ndim != 2 or not len(faces) or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= v.shape[1]):
        raise ValueError("verticesは世界座標m、facesは0始まりの三角形で指定してください")
    moved, report = deform(v, path, weights=weights, **cfg)
    if not report["contact_ok"]:
        raise ValueError("平面への押し残しがあります。変位上限・固定範囲を確認してください")
    anim = Animation("deformation", len(path), cfg["fps"])
    points = coords.world_to_glb(moved)
    # 先頭の形を基準に、隣り合う2コマを線形補間できる標準モーフへ変換する。
    targets = [dict(POSITION=anim.w.sparse(row-points[0])) for row in points[1:]]
    node = anim.surface("mesh", points[0], faces, targets)
    anim.track(node, "weights", np.eye(len(path), dtype=np.float32)[:, 1:].ravel(), "SCALAR")
    anim.w.j["asset"]["extras"] = dict(attribution=report["attribution"])
    anim.w.save(out)
    return report


def fracture(source, out):
    from scipy.spatial.transform import Rotation
    from ..vfx.fracture import Structure, HZ
    cfg = read(source)
    if not isinstance(cfg, dict) or not any(k in cfg for k in ("building", "vault", "blocks")) or not cfg.get("hits"):
        raise ValueError("building・vault・blocksのいずれかと打撃列hitsを指定してください")
    wall = Structure(cfg)
    steps = round(wall.q["duration"]*HZ)
    anim = Animation("fracture", steps+1, HZ)
    poses = np.empty((steps+1, wall.n, 12))
    for f in range(steps+1):
        body = wall.seek(f/HZ)
        poses[f,:,:3] = body[:,:3]
        # 破片は各行が局所軸。列ベクトルで作用する回転に戻す。
        poses[f,:,3:] = body[:,9:18]
    from itertools import product
    corners = np.array(list(product((-1.,1.), repeat=3)))
    faces = [[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
             [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]
    for i, seq in enumerate(poses.transpose(1,0,2)):
        vertices = coords.world_to_glb(corners*wall.initial[i,18:21])
        node = anim.surface(f"piece.{i}", vertices, faces)
        positions = coords.world_to_glb(seq[:,:3])
        anim.w.j["nodes"][node]["translation"] = positions[0].tolist()
        if not wall.broken[i]:
            continue
        matrix = coords.rot_world_to_glb(seq[:,3:].reshape(-1,3,3).transpose(0,2,1))
        q = Rotation.from_matrix(matrix).as_quat()
        # 等価な四元数の符号をそろえて補間時の回転の飛びを防ぐ。
        sign = np.where((q[:-1]*q[1:]).sum(1) < 0, -1., 1.)
        q[1:] *= np.cumprod(sign)[:,None]
        anim.track(node, "translation", positions, "VEC3")
        anim.track(node, "rotation", q, "VEC4")
    if not wall.broken.any():
        raise ValueError("破断がありません。打撃位置と部材の接合強さを確認してください")
    anim.w.save(out)
    return dict(frames=steps+1, fps=HZ, pieces=wall.n, released=int(wall.broken.sum()),
                secondary=int(wall.secondary), contacts=int(wall.contacts))


def inspect(path):
    """保存済みGLBの全アニメーション曲線を読み戻す。演算器は呼ばない。"""
    glb = Glb(path)
    j = glb.j
    clip, = j["animations"]
    counts = {}
    times = {}
    for ch in clip["channels"]:
        node = j["nodes"][ch["target"]["node"]]
        kind = ch["target"]["path"]
        s = clip["samplers"][ch["sampler"]]
        if s["input"] not in times:
            t = glb.acc(s["input"]).ravel()
            if len(t)<2 or not np.isfinite(t).all() or t[0]!=0 or np.any(np.diff(t)<=0):
                raise ValueError("時刻列が不正です")
            times[s["input"]] = t
        t = times[s["input"]]
        y = glb.acc(s["output"])
        if kind=="weights":
            width = len(j["meshes"][node["mesh"]]["primitives"][0]["targets"])
        else:
            width = {"rotation":4, "translation":3, "scale":3}[kind]
        if not width or y.size!=len(t)*width or not np.isfinite(y).all():
            raise ValueError("アニメーションの長さまたは値が不正です")
        if kind=="rotation" and not np.allclose(np.linalg.norm(y.reshape(-1,4),axis=1), 1., atol=1e-5):
            raise ValueError("回転が正規化されていません")
        counts[kind] = counts.get(kind, 0)+1
    if not counts or any(not np.array_equal(t, next(iter(times.values()))) for t in times.values()):
        raise ValueError("共通のアニメーション時刻列がありません")
    return dict(channels=counts, frames=len(t), seconds=float(t[-1]))


def bake(kind, source, out, **options):
    from ..motion_studio.head_clip import _publish
    if out.suffix.lower()!=".glb" or out.exists():
        raise ValueError("新規の.glbを指定してください")
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder)/"clip.glb"
        if kind=="solid":
            from .fem.volume import solid
            report = solid(source,tmp,**options)
        else:
            report = {"actor": actor, "mesh": mesh, "fracture": fracture}[kind](source, tmp, **options)
        result = inspect(tmp)
        if report["frames"]!=result["frames"] or not np.isclose((report["frames"]-1)/report["fps"], result["seconds"]):
            raise ValueError("保存前後で時刻が一致しません")
        result.update(report, kind=kind, output=str(out))
        json.dumps(result, allow_nan=False)
        _publish(tmp, out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for mode, title in (("actor","作品の骨・表情・揺れ"), ("mesh","任意メッシュの局所変形"),
                        ("solid","四面体FEMの動解析"), ("fracture","組積み構造の破壊"), ("inspect","保存済みの曲線検査")):
        p = sub.add_parser(mode, help=title)
        p.add_argument("source", type=Path)
        if mode!="inspect":
            p.add_argument("--out", type=Path, required=True)
        if mode=="actor":
            group = p.add_mutually_exclusive_group()
            group.add_argument("--settings", help="追加の肌や衣装の設定JSON、または人物設定を読む profile")
            group.add_argument("--fem", type=Path, help="全身の二次変形を四面体で解く設定JSON")
        if mode=="mesh":
            p.add_argument("--poses", required=True, type=Path)
            p.add_argument("--settings", required=True, type=Path)
    args = vars(parser.parse_args())
    try:
        result = inspect(args["source"]) if args["kind"]=="inspect" else bake(**args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (ValueError, KeyError, IndexError, TypeError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
