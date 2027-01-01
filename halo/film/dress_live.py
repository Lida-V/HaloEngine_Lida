"""リダの --compact --balance 出力を補正し、保存後の全コマで採否を決める。"""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import argparse
import json
import numpy as np

from ..core.glb import Glb, Writer
from ..core.replay import Replay
from ..shade.cloth_gate import choose_live
from ..shade.cloth_live import inset, bind_fold
from ..shade.hem_fit import Crossing, PAIRS
from ..shade.weave_strain import stretches


def measure(parts, scale, vertices, count):
    """ゲームとGLB再生で同じ静止形基準を使う。"""
    checks = {k: Crossing([parts[n] for n in pair], scale) for k, pair in PAIRS.items()}
    tri = {
        n: s.part.T[
            s.faces[
                s.part.mat[s.faces]
                == next(i for i, m in enumerate(s.part.mats) if m.name == n)
            ]
        ]
        for n, s in parts.items()
    }
    base = {
        n: s.part.V[t].astype(float) * scale for n, t in tri.items() for s in [parts[n]]
    }
    result = []
    for i in range(count):
        v = vertices(i)
        row = {}
        for k, pair in PAIRS.items():
            stats, _, _ = checks[k].measure([v[n] for n in pair])
            del stats["visible"]
            stats["stretch"] = max(
                float(stretches(base[n], v[n][tri[n]])[:, 1].max()) for n in pair
            )
            row[k] = stats
        result.append(row)
    return result


def summary(rows):
    return {
        k: dict(
            active=sum(r[k]["active"] for r in rows),
            total=sum(r[k]["total"] for r in rows),
            depth=max(r[k]["depth"] for r in rows),
            stretch=max(r[k]["stretch"] for r in rows),
        )
        for k in PAIRS
    }


def replay(path):
    r = Replay(path)
    surfaces = {}
    for n in list(r.parts):
        if n not in ("段3", "段4", "前"):
            del r.parts[n]
            continue
        p = r.parts[n]
        if (len(p.V), len(p.T)) != {
            "段3": (6460, 10857),
            "段4": (7810, 13628),
            "前": (4148, 7164),
        }[n]:
            raise ValueError("リダの標準衣装が必要です")
        p.weld = np.unique(p.V, axis=0, return_inverse=True)[1].ravel()
        surfaces[n] = SimpleNamespace(part=p, tri=p.T, faces=np.arange(len(p.T)))
    return r, measure(surfaces, 1.0, r.vertices, r.frames)


def rewrite(source, r, path, hem):
    g = Glb(source)
    writer = Writer()
    writer.j = g.j
    writer.b.write(g.bin)
    meshes = {m["name"]: m for m in g.j["meshes"]}

    def replace(n, key, x):
        a = writer.acc(
            np.ascontiguousarray(x),
            "VEC3" if x.shape[1] == 3 else "VEC4",
            34962,
            mm=key == "POSITION",
        )
        for p in meshes[n]["primitives"]:
            p["attributes"][key] = a

    p = r.parts["段3"]
    v = inset(p.V[:, [2, 0, 1]])[:, [1, 2, 0]]
    replace("段3", "POSITION", v.astype("f"))
    # 法線は変形の逆転置で移す。UV境界の分割と元の滑らかな法線を保つ。
    a = meshes["段3"]["primitives"][0]["attributes"]
    normal = g.acc(a["NORMAL"]).astype(float)
    x = p.V[:, [2, 0, 1]].astype(float)
    grad = np.stack(
        [(inset(x + b)[:, 0] - inset(x - b)[:, 0]) / 2e-6 for b in np.eye(3) * 1e-6],
        axis=1,
    )
    normal[:, 2] /= grad[:, 0]
    normal[:, :2] -= normal[:, 2, None] * grad[:, 1:]
    replace(
        "段3",
        "NORMAL",
        (normal / np.linalg.norm(normal, axis=1, keepdims=True)).astype("f"),
    )
    if hem:
        j, w = r.skin["段4"]
        dense = np.zeros((len(w), r.matrices.shape[1]))
        np.add.at(dense, (np.arange(len(w))[:, None], j), w)
        weights = bind_fold(r.parts["段4"].V[:, [2, 0, 1]], dense)
        idx = np.argsort(-weights, axis=1, kind="stable")[:, :4]
        replace("段4", "JOINTS_0", idx.astype("uint16"))
        replace(
            "段4", "WEIGHTS_0", np.take_along_axis(weights, idx, axis=1).astype("f")
        )
    writer.save(path)


def convert(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    r, before = replay(source)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "candidate.glb"
        rewrite(source, r, path, any(row["hem"]["active"] for row in before))
        result, after = replay(path)
        if not np.array_equal(result.matrices, r.matrices) or not np.array_equal(
            result.times, r.times
        ):
            raise ValueError("骨格か時刻が変化しました")
        if not choose_live(before, after):
            raise ValueError("補正を見送りました", summary(before), summary(after))
        with dest.open("xb") as f:
            f.write(path.read_bytes())
    return dict(frames=len(before), before=summary(before), after=summary(after))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    print(json.dumps(convert(a.source, a.dest), ensure_ascii=False, allow_nan=False))
