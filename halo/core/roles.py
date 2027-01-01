# Copyright (c) 2026 Lida
"""材質の役割。素体の base.json の "roles"（材質名 → 役割）から引き、書いていない材質は名前から見分ける。
光の受け方・輪郭線・外から見えない面かどうかは、読む側が役割から決める。"""
ROLES = ("skin", "skin_plain", "socket", "iris", "sclera", "cornea", "glint", "lid_shade", "lash", "line", "brow", "oral", "teeth", "tongue", "nail")
FLAT = ("iris", "sclera", "cornea", "glint", "lid_shade", "lash", "line", "brow")   # 光を受けない
NOLINE = FLAT + ("skin_plain", "socket", "oral", "teeth", "tongue")                 # 輪郭線を出さない
INSIDE = ("oral", "teeth", "tongue", "socket", "lid_shade")                         # 外から見えない面
NAMES = (("Iris", "iris"), ("Sclera", "sclera"), ("Cornea", "cornea"), ("Glint", "glint"), ("LidShade.", "socket"), ("LidShade", "lid_shade"), ("Lash.Fold", "line"), ("Mouth.Line", "line"), ("Lash", "lash"), ("Brow", "brow"),
         ("Teeth", "teeth"), ("Mouth.Tongue", "tongue"), ("Oral", "oral"), ("Mouth", "oral"), ("Socket", "socket"), ("Orbital", "socket"), ("Face.Orbit", "skin_plain"), ("Body_Nails", "nail"))

# わざと重ねた薄い面（部品名の頭 → 理由）。形を作る面ではなく、上に重ねて見せる線や色。形の決まり（重複・裏返り・縁・自分との交差）は当てず、検査は X08 に分けて数える
OVERLAY = {"Mouth.ProfileInk": "開いた口を横から見たときの線。口を閉じている間は1本に畳んである", "Nose.Line": "斜めから見た鼻の線の帯。左右どちらからも見えるように両面で、正面では1本に畳んである", "Mouth.Line": "口の線の絵を貼る帯。口を閉じると上下が重なる", "Jaw.Line": "首を上げたときに出る、あごの線。ふだんは肌の下へ1本に畳んである", "Jaw.Shade": "斜めに見上げたときに出る、奥のほおの下の影。ふだんは肌の中へ畳んである", "Cheek.Blush": "照れの赤み。濃さの違う同じ面を何枚も重ね、休止では肌の下へ沈めてある"}


def overlay(part):
    """わざと重ねた面なら、その理由。作った部品は part.overlay = "理由" でも書ける"""
    return getattr(part, "overlay", None) or next((w for a, w in OVERLAY.items() if part.name.startswith(a)), None)


def guess(name): return next((r for a, r in NAMES if name.startswith(a)), "skin")


def table(info):
    """base.json の内容 → {材質名: 役割}。知らない役割と、素体に無い材質名は、書き間違いとして止める"""
    own = info.get("roles") or {}; names = list(info["materials"])
    bad = [f"{n}: {r}" for n, r in own.items() if r not in ROLES]; lost = [n for n in own if n not in names]
    if bad: raise ValueError(f"base.json の roles に知らない役割があります（{'、'.join(bad)}）。使えるのは {'、'.join(ROLES)}")
    if lost: raise ValueError(f"base.json の roles に、素体に無い材質があります（{'、'.join(lost)}）")
    return {n: own.get(n) or guess(n) for n in names}
