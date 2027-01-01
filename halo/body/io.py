# Copyright (c) 2026 Lida
"""素体の保存と読み込み。core/base.py の Base がそのまま読める形（base.json＋base.npz）に、四角面・目印を添える。

assets/base/<名前>/
  base.json・base.npz   Base が読む物。部品は1つで、材質 Skin.Body（体）と Skin.Head（頭・首の上半分）に分ける。姿勢の補正は Pose. で始まるキー
  marks.json            halo-face へ渡す目印と首の輪（骨格の座標 正面 +X・本人の左 +Y・上 +Z、単位 m）
  quads.npz             F 四角面・uv・W・body（体の点の番号）・body_faces・ring（首の輪）・split（描画用の点 → 元の点）"""
import json
import numpy as np
from ..core.base import Base
from ..core.geom import ROOT, Material, Part, tris
PART = "Face.Skin"   # 頭と体の1枚の肌。base.json の "face" に書くので、Base.face はこの部品を返す
MATS = ("Skin.Body", "Skin.Head")
COLOR = (1., .80, .70)


def split_uv(F, uv):
    """UV の切れ目で点を分ける。戻り値 (元の点の番号, 新しい四角面, UV)"""
    k = np.round(np.concatenate([F.reshape(-1, 1), uv.reshape(-1, 2)], 1), 5); _, a, b = np.unique(k, axis=0, return_index=True, return_inverse=True); return F.ravel()[a], b.reshape(-1, 4), uv.reshape(-1, 2)[a]


def to_part(V, F, uv, W, names, fixes, mat, color=COLOR, name=PART, face=None):
    from .fix import PREFIX
    i, Q, u = split_uv(F, uv); T, src = tris(Q); return Part(name, V[i], T, [Material(m, color, "skin") for m in MATS], mat[src], uv=u, col=np.ones((len(i), 3)), ink=np.ones(len(i)), W={n: W[i, k] for k, n in enumerate(names) if W[:, k].any()}, keys={k: v[i] for k, v in (face or {}).items()} | {PREFIX + k: v[i] for k, v in fixes.items()}, weld=i)


def save(b, name, root=None):
    """b: Body か join の戻り値。戻り値は保存したフォルダ。前からある素体（body が書いた物以外）は上書きしない"""
    d = (root or ROOT / "assets/base") / name; f = d / "base.json"
    if f.is_file() and json.loads(f.read_text("utf8")).get("made_by") != "halo.body": raise FileExistsError(f"{d} は halo.body が作った物ではないので上書きしません")
    d.mkdir(parents=True, exist_ok=True); p = b.part(); bn = list(p.W); o = {"0_V": p.V.astype(np.float32), "0_T": p.T.astype(np.int32), "0_uv": p.uv.astype(np.float32), "0_col": p.col.astype(np.float32), "0_mat": p.mat.astype(np.uint8), "0_W": np.stack([p.W[n] for n in bn], 1).astype(np.float32)}
    for a, q in enumerate(p.keys.values()): h = np.flatnonzero(np.abs(q).max(1) > 1e-7); o[f"0_k{a}i"], o[f"0_k{a}d"] = h.astype(np.int32), q[h].astype(np.float32)
    L = lambda v: np.asarray(v).tolist(); info = dict(name=name, made_by="halo.body", face=p.name, dims=vars(b.d), parts=[dict(name=p.name, mats=list(MATS), bones=bn, keys=list(p.keys))], images={}, materials={m: dict(color=[*COLOR, 1.], image=None, vcol=False) for m in MATS}, bones=b.rig.b, landmarks={k: L(v) for k, v in b.landmarks.items()})
    np.savez_compressed(d / "base.npz", **o); f.write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); np.savez_compressed(d / "quads.npz", F=b.F, uv=b.uv.astype(np.float32), W=b.W.astype(np.float32), V=b.V, body=b.body, body_faces=b.body_faces, ring=b.ring, split=p.weld)
    m = {k: L(v) for k, v in b.face_marks.items() if k != "neck_ring"}; m |= dict(about="座標は骨格の座標（正面 +X・本人の左 +Y・上 +Z）、単位 m。eye_rim は目尻から上回り 24点、mouth_rim は上の中央から本人の左回り 16点", neck_ring=dict(count=len(b.ring), start="前の中央", order="前の中央 → 本人の左 → 後ろの中央（20番目）→ 本人の右 → 前へ戻る。上から見て反時計回り", points=L(b.V[b.ring]), vertices=L(b.ring)))
    (d / "marks.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), "utf8"); return d


def load(name):
    """core の Base として読む。made_by が halo.body なので、骨格は BodyRig、補正の量は base.drive(D) になる"""
    return Base(name)
