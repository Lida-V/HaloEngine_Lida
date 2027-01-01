# Copyright (c) 2026 Lida
"""設定画からの材質の下地。1枚の絵で反射率や粗さは確定できない。
観測値と、絵に近付けるための仮の材質値を区別する。入力と作品は変更しない。
"""
import re
import numpy as np
from scipy.ndimage import binary_erosion
from ..core.geom import lin
from .fabric import FABRICS

# 低光沢時の粗さと、強いハイライトを観測した時に試す下限
ROUGH = {"cloth": (.87, .48), "leather": (.62, .24), "velvet": (.98, .72), "metal": (.52, .14),
         "wood": (.73, .31), "rock": (.88, .54), "bark": (.94, .71), "soil": (.96, .64),
         "terrain": (.94,.62), "snow": (.87,.55), "ice": (.34,.09)}
FABRIC = {"cloth": "cotton", "leather": "leather", "velvet": "velvet"}


def _read(image, box, mask, label, tolerance):
    from PIL import Image
    if label is not None and (not mask or not isinstance(label, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", label)):
        raise ValueError("--label には --mask と #RRGGBB の色が必要です")
    if type(tolerance) is not int or not 0 <= tolerance <= 255 or (tolerance and not label):
        raise ValueError("--tolerance は --label 指定時に 0〜255 の整数を指定してください")
    with Image.open(image) as im:
        w, h = im.size
        if box is None: box = (0, 0, w, h)
        if len(box) != 4 or any(type(i) is not int for i in box):
            raise ValueError("--box には X Y 幅 高さの整数を指定してください")
        x, y, dx, dy = box
        if min(x,y) < 0 or min(dx,dy) <= 0 or x+dx > w or y+dy > h:
            raise ValueError(f"--box {box} が範囲外です。{w}×{h}画素の中で左上X Y 幅 高さを指定してください")
        bounds = x, y, x+dx, y+dy
        rgba = np.asarray(im.crop(bounds).convert("RGBA"))
    valid = rgba[...,3] >= 128
    if mask:
        with Image.open(mask) as m:
            if m.size != (w,h): raise ValueError(f"--mask は入力と同じ{w}×{h}画素にしてください")
            region = m.crop(bounds).convert("RGBA")
        a = np.asarray(region)
        valid &= a[...,3] >= 128
        if label:
            for i, target in enumerate(bytes.fromhex(label[1:])):
                valid &= (a[...,i] >= max(0, target-tolerance)) & (a[...,i] <= min(255, target+tolerance))
        else:
            valid &= np.asarray(region.convert("L")) >= 128
    n = int(valid.sum())
    if n < 64: raise ValueError(f"有効な画素が{n}個です。範囲とマスクを確認し、64画素以上選んでください")
    return rgba[...,:3], valid, list(box), n


def _sample(mask):
    # 全画素の浮動小数点配列は作らない。標本は同じ入力なら毎回同じ。
    index = np.flatnonzero(mask)
    if len(index) > 65536:
        index = np.random.default_rng(0).choice(index, 65536, replace=False)
    return np.divmod(index, mask.shape[1])


def _observe(image, valid):
    y, x = _sample(valid)
    rgb = image[y,x].astype(float)
    color = "#%02x%02x%02x" % tuple(np.rint(np.median(rgb, 0)).astype(int))
    luma = np.array([.2126,.7152,.0722])
    low, mid, high, peak = np.percentile(rgb @ luma, (5,50,95,99))
    y, x = _sample(binary_erosion(valid))
    direction, grain, edge = 0., 0., 0.
    if len(y) >= 32:
        # 透明部・隣の材質との境界を除外。勾配の方向の偏りと細かな凹凸の手掛かりを分ける。
        c, l, r, u, d = (image[y+j,x+i] @ luma for i,j in ((0,0),(-1,0),(1,0),(0,-1),(0,1)))
        dx, dy = (r-l)*.5, (d-u)*.5
        a, b, z = np.mean(dx*dx), np.mean(dy*dy), np.mean(dx*dy)
        direction = np.hypot(a-b, 2*z) / (a+b+1e-6)
        edge = np.mean(np.hypot(dx,dy))
        grain = np.mean(np.abs(c - (l+r+u+d)*.25))
    return dict(color=color, linear_rgb=lin(color).round(6).tolist(), samples=len(rgb),
                interior_samples=len(y), luma_p05_p50_p95_p99=np.round([low,mid,high,peak],2).tolist(),
                directionality=round(float(direction),4), fine=round(float(grain),4), edge=round(float(edge),4))


def _rank(o):
    # 候補を比べるための規則。重みは確率ではない。色・明暗・細部の各寄与も記録する。
    low, mid, high, peak = o["luma_p05_p50_p95_p99"]
    red, green, blue = bytes.fromhex(o["color"][1:])
    def unit(v): return max(0., min(1., v))
    contrast = unit((high-low)/145)
    highlight = unit((peak-mid-23)/112)
    neutral = 1-unit((max(red,green,blue)-min(red,green,blue))/100)
    warm = unit((red-blue)/64)*unit((green-blue+12)/34)
    grain = unit(o["fine"]/6)
    lines = o["directionality"]*unit(o["edge"]/3)
    dark = unit((140-mid)/115)
    smooth = 1-grain
    cracks = unit((mid-low - (high-mid))/36)
    granular = grain * (1-lines)
    scores = {
        "cloth": {"明るい布地": .23*(1-dark), "緩やかな明暗": .28*(1-contrast), "滑らかさ": .19*smooth},
        "leather": {"暖色": .20*warm, "粒状の起伏": .24*grain, "起伏の上の光沢": .39*highlight*grain, "暗い地色": .13*dark},
        "velvet": {"暗い地色": .38*dark, "滑らかさ": .23*smooth, "柔らかい反射": .18*(1-highlight)},
        "metal": {"明部の輝き": .45*highlight, "明暗差": .33*contrast, "低彩度": .15*neutral},
        "wood": {"筋の方向性": .36*lines, "暖色の筋": .30*warm*lines, "滑らかな筋": .20*(1-cracks)*smooth*lines},
        "rock": {"粒状感": .47*granular, "低彩度": .32*neutral, "方向の分散": .17*(1-lines)},
        "bark": {"筋の方向性": .27*lines, "暗い溝": .39*cracks*lines, "暗い暖色": .32*warm*dark},
        "soil": {"暖色": .29*warm, "艶の少ない粒": .46*granular*(1-highlight), "方向の分散": .18*(1-lines)}
    }
    ranked = sorted(scores, key=lambda k: sum(scores[k].values()), reverse=True)
    return ranked, scores, .72*highlight+.28*contrast


def _separate(image, valid):
    """境界の外を混ぜず広い明暗を推定する。色の比を保ち、補正は最大2倍。"""
    import cv2
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask = valid.astype(np.float32)
    sigma = max(2., min(28., min(mask.shape) / 16))
    def blur(x): return cv2.GaussianBlur(x, (0, 0), sigma)
    weight = blur(mask)
    trend = blur(y*mask) / np.maximum(weight, 1e-5)
    inside = binary_erosion(valid) & (weight >= .45) & (trend > 4)
    if inside.sum() < 64:
        return dict(保留="明暗を推定できる内部が64画素未満", 内部px=int(inside.sum()))
    gain = np.clip(np.median(trend[inside]) / np.maximum(trend, 4), .5, 2.)
    corrected = np.clip(np.rint(image * gain[..., None]), 0, 255).astype(np.uint8)
    obs = _observe(corrected, inside)
    ranked = _rank(obs)[0]
    low, _, high, peak = obs["luma_p05_p50_p95_p99"]
    if obs["interior_samples"] < 32 or peak-low < 8: ranked = []
    return dict(内部px=int(inside.sum()), ぼかし半径px=round(sigma, 2),
                元の内部=_observe(image, inside), 補正後=obs, 補正後候補=ranked[:3])


def estimate(image, *, box=None, mask=None, label=None, tolerance=0, kind=None, separate=False):
    """左上原点、box=(x,y,幅,高さ) px。kind が既知ならその候補を優先。"""
    if kind is not None and kind not in ROUGH:
        raise ValueError("--kind は " + ", ".join(ROUGH) + " から指定してください")
    roi, valid, area, n = _read(image, box, mask, label, tolerance)
    observed = _observe(roi, valid)
    ranked, scores, gloss = _rank(observed)
    warnings = ["色は光・影を含む領域の中央値です。粗さと金属度は描画の初期値です。",
                "候補の得点は明暗や模様の手掛かりの和です。正解の確率には換算できません。"]
    low, mid, high, peak = observed["luma_p05_p50_p95_p99"]
    if observed["interior_samples"] < 32 or peak-low < 8:
        ranked = []
        warnings.append("内部の画素数または明暗差が不足し、材質を判別できません。種類が分かる場合は --kind で指定できます。")
    if high >= 254: warnings.append("白に近い画素が多く、背景や白飛びの影響が考えられます。")
    if high-low > 155: warnings.append("明暗差が大きいため、別の材質や輪郭が混ざっていないか確認してください。")

    def entry(k):
        start, end = ROUGH[k]
        rough = round(start + gloss*(end-start), 3)
        fabric = FABRIC.get(k)
        role = "cloth" if fabric else "metal" if k == "metal" else "world"
        material = dict(role=role, color=observed["color"], rough=rough, metal=float(k == "metal"), solid={"kind": k})
        out = dict(kind=k, material=material)
        if fabric:
            material["fuzz"] = FABRICS[fabric][1]
            out["outfit"] = dict(main=observed["color"], fabric=fabric)
        if ranked and k in scores:
            out["score"] = round(sum(scores[k].values()), 3)
            out["evidence"] = {name:round(v,3) for name,v in scores[k].items()}
        return out

    candidates = [entry(k) for k in ranked[:3]]
    gap = candidates[0]["score"]-candidates[1]["score"] if candidates else 0.
    ambiguous = not candidates or gap < .10 or candidates[0]["score"] < .50
    if candidates and ambiguous: warnings.append("上位候補の差が小さい、または根拠が弱いため自動選択を保留しました。")
    pick = entry(kind) if kind else None if ambiguous else candidates[0]
    if kind and kind not in scores:
        warnings.append("積層材質は種類指定のみ対応し、描画色と粗さは各層の生成値を使います。")
    extra = {}
    if separate:
        diagnostics = _separate(roi, valid)
        extra["明暗分離"] = diagnostics
        warnings.append("広い模様も明暗の補正を受けます。色と粗さの初期値は元の画像から計算しています。")
        if not kind and pick and diagnostics.get("補正後候補", [])[:1] != [pick["kind"]]:
            warnings.append("明暗を抑えると候補が変わるか根拠が不足するため、自動選択を保留しました。")
            pick = None
    return dict(box=area, pixels=n, label=label, tolerance=tolerance, observed=observed, candidates=candidates,
                selection="specified" if kind else "tentative" if pick else "undetermined",
                suggestion=pick, warnings=warnings, **extra)
