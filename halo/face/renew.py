# Copyright (c) 2026 Lida
"""規則から作った標準の素体（std_full・_small・_tall）の、頭の部分だけを今の作り方で作り直す。
   python -m halo.face.renew [standard small tall]      省くと3つとも
顔の作り（表情・あご・歯・目など）を直したら回す。体の形・重み・姿勢の補正（Pose.*）は、保存してある物のまま変えない。
書く前に、変わった項目の一覧を返す（体の側に違いが出たら、書かずに止まる）"""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np
from ..core.geom import ROOT, tris
A = ROOT / "assets/base"


def _put(f, to, wait=60):
    """別の処理が読んでいる間は置き換えられないので、少し待ってやり直す（途中で止まると、新旧のファイルが混ざる）"""
    for i in range(wait * 2):
        try: return os.replace(f, to)
        except PermissionError:
            if i == wait * 2 - 1: raise
            time.sleep(.5)


def key(z, P, i, k):
    d = np.zeros_like(z[f"{i}_V"]); 
    if k in P[i]["keys"]: a = P[i]["keys"].index(k); d[z[f"{i}_k{a}i"]] = z[f"{i}_k{a}d"]
    return d


def renew(kind="standard", body=None, dry=False):
    from .. import body as B
    from .. import face
    name = "std_full" + ("" if kind == "standard" else f"_{kind}"); old = A / name; tmp = f"_renew{os.getpid()}_{kind}"; b = body or B.build(kind); h = face.head(b.V, tris(b.F)[0], b.face_marks, density="mid")
    try:
        d, _ = face.save(b, h, tmp); X, Y = [dict(np.load(p / "base.npz")) for p in (old, d)]; I, J = [json.loads((p / "base.json").read_text("utf8")) for p in (old, d)]; P, Q = I["parts"], J["parts"]
        if P[0]["name"] != Q[0]["name"] or X["0_V"].shape != Y["0_V"].shape or not np.array_equal(X["0_T"], Y["0_T"]): raise RuntimeError(f"{name}：肌の網目が前と違います。体から作り直してください（tests/face_full.py {kind} --save）")
        far = np.abs(X["0_V"] - Y["0_V"]).max(1); tri = np.load(d / "head.npz")["tri"]; head = np.zeros(len(far), bool); head[np.unique(Y["0_T"][tri >= 0])] = True
        if far[~head].max() > 1e-5: raise RuntimeError(f"{name}：体の形が前と {far[~head].max() * 1000:.2f}mm 違います。体の担当の変更が混ざるので、書かずに止めました")
        keep = [k for k in P[0]["keys"] if k.startswith("Pose.")]; K = [k for k in Q[0]["keys"] if not k.startswith("Pose.")] + keep; Z = {}; log = [("Face.Skin", "形", round(float(far.max()) * 1000, 2))] * bool(far.max() > 1e-5)
        for a, k in enumerate(K): v = key(X, P, 0, k) if k in keep else key(Y, Q, 0, k); e = float(np.abs(v - key(X, P, 0, k)).max() * 1000); log += [("Face.Skin", k, round(e, 2))] * (e > .01); j = np.flatnonzero(np.abs(v).max(1) > 1e-7); Z[f"0_k{a}i"], Z[f"0_k{a}d"] = j.astype(np.int32), v[j].astype(np.float32)
        Z |= {k: X[k] if k in X and k not in ("0_V", "0_col") else v for k, v in Y.items() if k.startswith("0_") and not k.startswith("0_k")}; Z |= {k: v for k, v in Y.items() if not k.startswith("0_")}; Q[0] = P[0] | dict(keys=K, mats=Q[0]["mats"])
        for p in Q[1:]:
            n = [q["name"] for q in P]; j = Q.index(p)
            if p["name"] not in n or X[f"{n.index(p['name'])}_V"].shape != Y[f"{j}_V"].shape or np.abs(X[f"{n.index(p['name'])}_V"] - Y[f"{j}_V"]).max() > 1e-5: log.append((p["name"], "作り直した"))
        if not dry:
            J = I | {k: v for k, v in J.items() if k not in ("name", "bones")}; J["parts"], J["name"] = Q, name; J.pop("oral", None); np.savez_compressed(d / "base.npz", **Z); (d / "base.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), "utf8")
            for f in d.iterdir(): _put(f, old / f.name)
        return name, log
    finally: shutil.rmtree(A / tmp, ignore_errors=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--dry"]
    for k in a or ("standard", "small", "tall"): n, L = renew(k, dry="--dry" in sys.argv); print(n, len(L), "項目が変わった", L[:40])
