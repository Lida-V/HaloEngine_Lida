# Copyright (c) 2026 Lida
"""体ごとに違う寸法と、顔ごとに違う表情の強さ。寸法は素体の目印（landmarks）・骨・顔の点から決め、強さは base.json の "expression" を読む。骨格の座標（休止の姿勢）。"""
from dataclasses import dataclass, field
import numpy as np
HAIR = .35     # 胸から上を写すとき、頭頂の上にあける髪のぶん（頭の高さに対する割合）


LOOK = dict(In=17.4, Out=13.9, Up=11.3, Down=11.3)   # 視線の項目が 1 のときの瞳の角度。base.json に "look" が無い素体で使う
SIDES = ("Left", "Right")


@dataclass(frozen=True)
class Limits:
    """顔ごとの表情の強さ。base.json に書いていない物は、この値を使う"""
    gain: dict = field(default_factory=lambda: {"mouthSmile": 1.5})   # 項目（Left・Right を除く名前）を何倍まで効かせるか。書かない項目は 1。【仮】1.5 は試験用の素体1体の絵で決めた値
    eye_yaw: float = 13.       # 目だけで動かす範囲 度。超えるぶんは頭が回る
    eye_pitch: float = 9.
    happy_eye: str | None = None   # 閉じた笑いの目（∩）の項目の名前。書かなければ、素体に eyeBlinkSmile があればそれ、無ければまばたきの項目で閉じる
    mood: bool = True               # 笑った目・怒りと悲しみのまぶた・平らにすぼめる口を持つ素体か（標準の頭は持つ。取り込んだ素体には無いので、前からの組み合わせを使う）
    drawn: bool = False             # 絵の口（face/oral.py の drawn）を持つ素体か。歯が上唇の裏の高い所にあるので、口を開くときは上唇も上げる
    grit: bool = True               # 歯を食いしばる口（mouthGrit）を持つ素体か
    look: dict = field(default_factory=lambda: dict(LOOK))   # 視線の項目が 1 のときの瞳の角度 度
    def top(s, k): return s.gain.get(k.removesuffix("Left").removesuffix("Right"), 1.)


def limits(x=None):
    """素体（Base）か、base.json の "expression" と同じ形の辞書 → Limits。素体では "look"（{"In", "Out", "Up", "Down"} 度）も読む。
    {"gain": {"mouthSmile": 1.5}, "eye_range": {"yaw": 13, "pitch": 9}, "happy_eye": null}。知らない名前と範囲の外は止める"""
    if isinstance(x, Limits): return x
    d = Limits(); info = {} if x is None or isinstance(x, dict) else getattr(x, "info", {}); e = x if isinstance(x, dict) else info.get("expression"); own = None if x is None or isinstance(x, dict) else {k for p in x.parts.values() for k in p.keys}; at = "base.json の expression"
    def known(t, names, where):
        if not isinstance(t, dict): raise ValueError(f"{where}: 項目の表にしてください")
        bad = sorted(set(t) - set(names))
        if bad: raise ValueError(f"{where}: 知らない項目 {', '.join(bad)}。使えるのは {', '.join(names)}")
    def number(v, lo, hi, where):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise ValueError(f"{where}: {v!r} は使えません。{lo}〜{hi} の数にしてください")
        return float(v)
    look = info.get("look")
    if look is None: look = d.look
    else:
        known(look, tuple(LOOK), "base.json の look"); lost = [k for k in LOOK if k not in look]
        if lost: raise ValueError(f"base.json の look: {', '.join(lost)} がありません。In, Out, Up, Down を全部書いてください")
        look = {k: number(look[k], 1, 60, f"base.json の look.{k}") for k in LOOK}
    e = {} if e is None else e; ym, pm = min(look["In"], look["Out"]), min(look["Up"], look["Down"])   # 目が左右・上下の両側へ届く角度
    known(e, ("gain", "eye_range", "happy_eye"), at); g = e.get("gain", {}); r = e.get("eye_range", {}); h = e.get("happy_eye", "eyeBlinkSmile" if own is not None and "eyeBlinkSmileLeft" in own else None); known(r, ("yaw", "pitch"), f"{at}.eye_range")
    if not isinstance(g, dict): raise ValueError(f"{at}.gain: 項目の表にしてください")
    if own is not None:
        bad = [k for k in g if k not in own and k + "Left" not in own or k.endswith(SIDES) and k.removesuffix("Left").removesuffix("Right") + "Left" in own]
        if bad: raise ValueError(f"{at}.gain: 素体に無い項目 {', '.join(bad)}（Left・Right は付けない）")
    if h is not None and (not isinstance(h, str) or own is not None and any(h + s not in own for s in SIDES)): raise ValueError(f"{at}.happy_eye: 素体に {h}Left と {h}Right がありません")
    return Limits({**d.gain, **{k: number(v, 0, 3, f"{at}.gain.{k}") for k, v in g.items()}}, number(r.get("yaw", min(d.eye_yaw, ym)), 0, ym, f"{at}.eye_range.yaw"), number(r.get("pitch", min(d.eye_pitch, pm)), 0, pm, f"{at}.eye_range.pitch"), h, own is None or "eyeLidSadLeft" in own, bool((info.get("oral") or {}).get("drawn")), own is None or "mouthGrit" in own, look)


def strength(x): return x.limits if isinstance(x, Marks) else limits(x)


@dataclass(frozen=True)
class Marks:
    height: float           # 地面から頭頂まで
    crown: np.ndarray       # 頭頂
    face: np.ndarray        # 頭頂とあご先の中間。構図で「顔」が指す点で、カメラの角度を測る中心にもなる
    eyes: np.ndarray        # 両目の中間
    nose: np.ndarray        # 鼻先
    chest: np.ndarray       # 構図で「胸」が指す点
    bust: float             # 「胸から上」の中心を、胸(0)〜顔(1) のどこに置くか
    sole: float             # 足の甲の骨の中ほどから足の裏まで
    sizes: dict             # 構図の対象の高さ
    limits: Limits = field(default_factory=Limits)   # 表情の強さ


def marks(base):
    """素体（Base）→ Marks。landmarks の eye nose chin と、骨 Head UpperChest Chest Pelvis Hand Middle Foot を使う。
    頭頂は顔の部品のいちばん高い点（髪は数えない）。休止の姿勢で地面は z=0 とみなす"""
    L, r, V = base.landmarks, base.rig, base.face.V; miss = [n for n in ("eye", "nose", "chin") if n not in L]
    if miss: raise ValueError(f"素体に目印 {', '.join(miss)} がありません（base.landmarks）")
    H, T, i = r.H, r.T, r.i; crown = V[V[:, 2].argmax()] * [1, 0, 1]; chin, eye, nose = (np.asarray(L[n], float) for n in ("chin", "eye", "nose")); h = float(crown[2]); head = h - chin[2]
    if not .03 * h < head < .6 * h: raise ValueError(f"頭の高さ {head:.3f} が身長 {h:.3f} に合いません。目印 chin を確かめてください")
    face = np.array([(crown[0] + chin[0]) / 2, 0, (h + chin[2]) / 2]); chest = H[i["UpperChest"]] + [.027 * h, 0, .013 * h]; low = (H[i["Chest"]][2] + H[i["Pelvis"]][2]) / 2; top = h + HAIR * head
    hand = 1.47 * np.linalg.norm(T[i["Middle3.L"]] - H[i["Hand.L"]]); foot = 1.64 * np.linalg.norm(T[i["Foot.L"]] - H[i["Foot.L"]])   # 骨の長さ → 指先・かかとまで含めて写る大きさ
    s = dict(face=head, bust=top - low, body=h, hips=.285 * h, hand_l=hand, hand_r=hand, foot_l=foot, foot_r=foot, feet=foot, chest=.285 * h, clear=.75 * np.ptp(V[V[:, 2] > chin[2], 0]))
    return Marks(h, crown, face, np.array([eye[0] - .67 * abs(eye[1]), 0, eye[2]]), nose * [1, 0, 1], chest, float(((top + low) / 2 - chest[2]) / (face[2] - chest[2])), float((H[i["Foot.L"]][2] + T[i["Foot.L"]][2]) / 2), {k: float(v) for k, v in s.items()}, limits(base))


def of(x): return x if x is None or isinstance(x, Marks) else marks(x)


# 素体を渡さない呼び方のための値（最初の試験用の素体に合わせた物）。新しい呼び出しでは使わない
OLD_HEAD, OLD_CROWN = np.array([.045, 0, .0726]), np.array([.045, 0, 1.4994])
OLD_PIVOT, OLD_NOSE, OLD_EYES = np.array([.0695, 0, 1.3906]), np.array([.1479, 0, 1.3445]), np.array([.10, 0, 1.3683])
