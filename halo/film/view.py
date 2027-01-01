# Copyright (c) 2026 Lida
"""カメラの角度に合わせた顔の形の補正。素体の AFXF_* の項目を、頭から見たカメラの向きで混ぜる。
左右は、カメラが本人の左（骨格の +Y）にあるとき正で、_L の項目を使う（tests/film_check.py で絵と数値で確かめた）。"""
import numpy as np
from ..core.geom import ss
from . import dims as M
STOPS = (0, 30, 45, 60, 90, 120)
TURN, FRONT = "AFXF_TongueOut_", tuple(f"AFXF_{k}" for k in ("Design30", "Design45", "Design60", "Design90", "High25", "Low12", "Low25", "Low40", "HighOblique25_"))      # 出した舌に足す分の名前と、その元になる項目（face/tongue.py）


def angles(rig, D, P, root, eye, pivot=None):
    """頭から見たカメラの (左右, 上下) 度。D (骨,F,3,3)・P (骨,F,3)、eye (F,3) は世界。
    pivot: 測る中心。素体（Base）か film.marks(素体) を渡すと顔の中心、骨格の座標の点でもよい"""
    pivot = M.OLD_PIVOT if pivot is None else np.asarray(pivot, float) if isinstance(pivot, (np.ndarray, list, tuple)) else M.of(pivot).face; i = rig.i["Head"]; F = len(eye); root = np.broadcast_to(root, (F, 4, 4)); q = np.linalg.solve(root[:, :3, :3], (eye - root[:, :3, 3])[..., None])[..., 0]; v = np.einsum("fji,fj->fi", D[i], q - P[i]) + rig.H[i] - pivot
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))


def mouth(face):
    """表情 {項目: 値} の、口の開き 0〜1。閉じた口は 0、「い」で半分ほど、「う・え・お・あ」で 1"""
    g = lambda k: np.asarray(face.get(k, 0.), float); return np.clip((g("jawOpen") + (g("mouthLowerDownLeft") + g("mouthLowerDownRight")) / 4) / .35, 0, 1)


def weights(yaw, pitch, smile=0., nose=None, gain=1., tongue=0., blink=None, lips=0., frown=0., grit=0.):
    """→ {項目: (F,)}。smile は mouthSmile の左右の平均、nose は鼻先から見た (左右, 上下)、tongue は舌を出した量（補正が、伸びた舌の先まで唇と同じように掛かる分を足す）、blink は目を閉じる量の (左, 右)、lips は口の開き（mouth の値）、frown は mouthFrown の左右の平均、grit は mouthGrit。表情 {項目: 値} から全部を決めるときは shown を使う"""
    yaw, pitch = np.atleast_1d(np.asarray(yaw, float)), np.atleast_1d(np.asarray(pitch, float)); a = np.abs(yaw); out = {}; pole = np.clip((90 - np.abs(pitch)) / 30, 0, 1)   # 真上・真下では左右の角度が決まらないので弱める
    for lo, mid, hi in zip(STOPS, STOPS[1:], STOPS[2:]):
        k = np.interp(a, [lo, mid, hi], [0, 1, 0]) * pole * gain
        for s, m in (("L", yaw >= 0), ("R", yaw < 0)): out[f"AFXF_Design{mid}_{s}"] = k * m
    for s, m in (("L", yaw >= 0), ("R", yaw < 0)): out[f"AFXF_Design135_{s}"] = np.interp(a, [100, 135, 180], [0, 1, 0]) * pole * gain * m      # 後ろ側（髪の外形）
    out["AFXF_Design180"] = np.interp(a, [135, 180], [0, 1]) * pole * gain
    side = 1 - ss(60, 105, a); out["AFXF_High25"] = np.clip(pitch / 25, 0, 1) * side * gain; out["AFXF_Low25"] = np.clip(-pitch / 25, 0, 1) * side * gain; out["AFXF_Low40"] = np.clip((-pitch - 25) / 15, 0, 1) * side * gain; out["AFXF_Low12"] = np.interp(-pitch, [0, 12, 25], [0, 1, 0]) * side * gain; out |= {f"AFXF_LowTurn40_{s}": np.clip((-pitch - 25) / 15, 0, 1) * side * ss(8, 24, a) * m * gain for s, m in (("L", yaw >= 0), ("R", yaw < 0))}; out |= {f"AFXF_LowTurn25_{s}": np.clip(-pitch / 25, 0, 1) * (1 - np.clip((-pitch - 25) / 15, 0, 1)) * side * ss(8, 24, a) * m * gain for s, m in (("L", yaw >= 0), ("R", yaw < 0))}
    out |= {f"AFXF_LowTurn12_{s}": out["AFXF_Low12"] * ss(8, 24, a) * m for s, m in (("L", yaw >= 0), ("R", yaw < 0))}      # 浅く見上げた斜めで、奥の側のあごの線をしまう
    out |= {f"AFXF_LowFar40_{s}": ss(27, 29, -pitch) * ss(8, 22, a) * (1 - ss(58, 74, a)) * m * gain for s, m in (("L", yaw >= 0), ("R", yaw < 0))}      # 斜めに見上げた顔の、奥のほおの下の影（face/jawline.py の shade）
    above = np.clip((pitch - 2) / 20, 0, 1) * ss(12, 34, a) * (1 - ss(52, 74, a)) * gain; out["AFXF_HighOblique25"] = above; low = pitch if nose is None else np.atleast_1d(np.asarray(nose[1], float)); above = np.clip(low / 22, 0, 1) * ss(12, 34, a) * (1 - ss(52, 74, a)) * gain; out |= {f"AFXF_HighOblique25_{s}": above * m for s, m in (("L", yaw >= 0), ("R", yaw < 0))}      # 左右同じ形の項目と、奥の側だけを動かす項目（face/makeup.py の high_side。頬と口の高さで効くので、鼻から見た上下で測る。寄りのカメラでは、頭の中心から見た角度より何度も上になる）
    grin = np.clip(smile, 0, 1) * ss(6, 38, a) * (1 - ss(62, 86, a)) * pole * gain; out |= {f"AFXF_SmileOblique45_{s}": grin * m for s, m in (("L", yaw >= 0), ("R", yaw < 0))}      # 斜めから見た笑顔の口（同 smile_side）
    out |= {f"AFXF_LowerLip{q}_{s}": out[f"AFXF_Design{q}_{s}"] * lips for q in (30, 45, 60, 90) for s in "LR"} | {f"AFXF_LowerLipSmile45_{s}": out[f"AFXF_SmileOblique45_{s}"] * lips for s in "LR"}      # 斜めから見て、下唇を内側へ寄せる（face/makeup.py の under_lip）。閉じた口で寄せると合わせ目がずれるので、口の開きに比例させる
    shut = frown * (1 - ss(0, .2, np.asarray(lips, float)))
    turn = [(f"Frown{q}", shut, np.interp(a, [lo, q, hi], [0, 1, 0])) for lo, q, hi in ((0, 25, 45), (25, 45, 60), (45, 60, 75), (60, 75, 90), (75, 90, 130))]      # 向きに比例して混ぜる（止まる所と急に変わる所を作ると、顔を回したときに口が動いて見える）
    for n, v, w in (*turn, ("Grit45", grit, np.interp(a, [0, 45, 90], [0, 1, 0]))): sad = np.clip(v, 0, 1.5) * w * pole * gain; out |= {f"AFXF_{n[:-2]}Oblique{n[-2:]}_{s}": sad * m for s, m in (("L", yaw >= 0), ("R", yaw < 0))}      # 斜めから見た、への字の口と食いしばった口（face/makeup.py の mood_side）。への字の補正は閉じた口の形なので、口が開くほど弱める（残すと、下唇の肌が口の中へ出る）
    ny, np_ = (a, np.abs(pitch)) if nose is None else (np.abs(np.atleast_1d(nose[0])), np.abs(np.atleast_1d(nose[1]))); out["AFXF_SmileProfile"] = np.clip(smile, 0, 1) * ss(58, 91, ny) * (1 - ss(103, 141, ny)) * (1 - ss(24, 62, np_)) * gain
    if blink is not None:      # 閉じかけの間だけ、奥の目の目頭を隠す（face/eye_art.py の half）。開いた目と閉じきった目では 0
        for s, m, t in (("L", yaw >= 0, blink[1]), ("R", yaw < 0, blink[0])): h = ss(0, .25, np.asarray(t, float)) * (1 - ss(.9, 1., np.asarray(t, float))) * m * pole * gain; out |= {f"AFXF_HalfBlink45_{s}": h * np.interp(a, [15, 45, 60], [0, 1, 0]), f"AFXF_HalfBlink60_{s}": h * np.interp(a, [45, 60, 80], [0, 1, 0])}
    if np.any(tongue):
        from ..face.tongue import ride
        t = ride(tongue); out |= {TURN + k[5:]: v * t for k, v in out.items() if k.startswith(FRONT)}
    return out


def shown(yaw, pitch, face, nose=None, gain=1.):
    """表情 face {項目: 値} の顔を、その向きから見るときに足す補正の全部。表情ごとの補正を増やしても、呼ぶ側を直さずに済むように、ここで表情を読み分ける"""
    g = lambda k: np.asarray(face.get(k, 0.), float); two = lambda k: (g(k + "Left") + g(k + "Right")) / 2
    return weights(yaw, pitch, two("mouthSmile"), nose, gain, g("tongueOut"), [np.clip(g(f"eyeBlink{s}") + g(f"eyeBlinkSmile{s}"), 0, 1) for s in ("Left", "Right")], mouth(face), two("mouthFrown"), g("mouthGrit"))


def seen(rig, D, P, root, eye, face, gain=1., marks=None, part=None, px=None):
    """ゲームや窓の1コマ分。D (骨,1,3,3)・P (骨,1,3) の人物を eye (世界の点) から見るときに、表情 face {項目: 数} へ足す {項目: 数}。静止画・動画の correct と同じ値に、鼻の印（部品 part、px は 1mm の画素数）を消す量を加える"""
    from ..shade import nose
    m = M.of(marks); e = np.asarray(eye, float)[None]; r = np.asarray(root, float)[None]; look = lambda o: angles(rig, D, P, r, e, o); a = look(m); o = shown(*a, face, look(m.nose if m else M.OLD_NOSE), gain)
    if part is not None: o[nose.HIDE] = nose.hide(a[0], part, px)
    return {k: v for k, v in ((k, float(np.ravel(v)[0])) for k, v in o.items()) if abs(v) > 1e-4}


def correct(shots, rig, D, P, root, face, gain=1., marks=None):
    """カットの列（[Shot]）と表情（face_weights の結果）から、全コマの補正を作る。marks: 素体か film.marks(素体)"""
    m = M.of(marks); eye = np.concatenate([s.eye for s in shots]); F = len(eye); r = np.broadcast_to(root, (F, 4, 4)); see = lambda *o: angles(rig, D[:, :F], P[:, :F], r, eye, *o)
    return shown(*see(m), {k: np.broadcast_to(np.ravel(v), F) if np.size(v) == 1 else np.asarray(v, float)[:F] for k, v in face.items()}, see(m.nose if m else M.OLD_NOSE), gain)
