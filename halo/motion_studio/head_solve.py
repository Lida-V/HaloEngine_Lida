# Copyright (c) 2026 Lida
"""中立時の3D目印で位置を合わせ、同じ座標系の表情目印から線形係数を求める。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import head_basis, reference_fit


def solve(model, indices, neutral, target, *, identity=None, penalty_mm=1.):
    """位置・一様な縮尺・個人差を固定。係数1あたりの罰則をmmで指定する。"""
    if type(penalty_mm) not in (int,float) or not 1.e-9 <= penalty_mm <= 1000:
        raise ValueError("penalty_mm は1e-9〜1000の範囲にしてください")
    template, identities, expressions, _ = head_basis._load_model(model)
    ids = reference_fit.load_indices(indices, len(template))
    rest = reference_fit.load_marks(neutral)
    goal = reference_fit.load_marks(target)
    if len(goal) > 512 or not goal.keys() <= ids.keys():
        raise ValueError("表情の目印は頂点番号が分かる512点までです")
    if len(set(ids.values())) != len(ids):
        raise ValueError("同じ頂点に複数の目印があります")
    if not len(expressions):
        raise ValueError("表情の基底がありません")
    controls = head_basis._load_params(identity) if identity is not None else {}
    if not isinstance(controls, dict) or set(controls) - {"identity"}:
        raise ValueError("固定する形状の指定にはidentityだけを使います")
    coeff = head_basis._coefficients(controls,"identity",len(identities))
    baseline = template.astype(np.float64)
    with np.errstate(over="ignore",invalid="ignore"):
        for i in np.flatnonzero(coeff):
            baseline += identities[i].astype(np.float64)*coeff[i]
    if not np.isfinite(baseline).all():
        raise ValueError("中立形状の座標が範囲外です")
    fit, aligned = reference_fit.fit_reference(baseline,ids,rest)
    if fit["reflection_suppressed"]:
        raise ValueError("中立の目印が左右反転しています")
    select = [ids[k] for k in goal]
    delta = (np.asarray(list(goal.values())) - aligned[select]) * 1000
    # 変位に並進は適用しない。小さい特異値を抑え、見えない成分はゼロに寄せる。
    linear = np.asarray(fit["transform"])[:3,:3]
    columns = (expressions[:,select,:].astype(np.float64) @ linear.T) * 1000
    design = columns.reshape(len(expressions),-1).T
    if not np.isfinite(design).all() or not np.any(design):
        raise ValueError("指定した目印で測れる表情の変位がありません")
    u, sigma, vt = np.linalg.svd(design, full_matrices=False)
    factor = sigma / (sigma**2 + penalty_mm**2)
    expression = vt.T @ (factor * (u.T @ delta.ravel()))
    residual = (design @ expression).reshape(-1,3) - delta
    errors = np.linalg.norm(residual,axis=1)
    params = dict(identity=coeff.tolist(), expression=expression.tolist())
    report = dict(neutral_rms_mm=fit["rms_mm"], penalty_mm=penalty_mm,
                  before_rms_mm=float(np.linalg.norm(delta)/math.sqrt(len(goal))),
                  after_rms_mm=float(np.linalg.norm(errors)/math.sqrt(len(goal))),
                  error_mm=dict(zip(goal,errors.tolist())), transform=fit["transform"],
                  rank=int(np.sum(sigma > sigma[0]*max(design.shape)*np.finfo(float).eps)))
    if not np.isfinite(expression).all() or not np.isfinite(errors).all():
        raise ValueError("表情係数を求められません")
    return params, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model","indices","neutral","target","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--identity",type=Path)
    parser.add_argument("--penalty-mm",type=float,default=1.)
    args = vars(parser.parse_args())
    output = args.pop("output")
    try:
        params, report = solve(**args)
        text = json.dumps(params,allow_nan=False)
        info = json.dumps(report,ensure_ascii=False,allow_nan=False)
        with output.open("x",encoding="utf8") as f:
            f.write(text+"\n")
        print(info)
    except (ValueError,OSError,np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
