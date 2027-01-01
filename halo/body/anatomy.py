# Copyright (c) 2026 Lida
"""骨と筋肉の目印。体の関節の位置から、鎖骨・肩甲骨・肋骨・骨盤・ひざの皿などの場所を割り出す。

使い道
  - form.json の筆：path に数字の代わりに名前を書ける。{"on": "back", "path": ["肩甲骨の上の角", ["肩甲骨の内の縁", -0.4, 0], "肩甲骨の下の角"], …}
    （名前だけ、または [名前, 左右へ cm, 上へ cm]。on が top のときは [名前, 左右へ, 前へ]）。体の寸法を変えても、筆が骨に付いて行く
  - 検査 check(b)：骨が皮膚から出ていないか、骨の上の肉が厚すぎないか
  - 比率 shoulders(b)：肩先の厚み・肋骨の幅・わきから腰への細り方が、人の骨格として成り立つか（腕を下ろした姿で測る）
  - 図 figure(b)：`python -m halo measure` で docs/参考/骨格/骨と筋肉.png、作品を渡すと parts/骨と筋肉.png

値の出どころ
  SCAPULA・CLAVICLE … 参考動画「肩の動き確認アプリ」（kAFLc5nN3DjZxWnO.mp4）の画面の数字を読んだ物。前へ上げる動きの、行きと帰り
  骨の長さの比 … 参考動画「肩を回す」（esXzjMYuae5Nb79F.mp4）の骨の図を画素で測った物（上腕骨の長さが 1）。斜めから見た図なので、おおよそ
  肋骨の下の縁・骨盤・ひざ … 一般の解剖の比率からの【仮】。設定画に描かれている所は、設定画を優先する
  お腹・お尻・ももの筋肉 … どの骨からどの骨へ付くかは体表解剖の資料（docs/参考/骨格/README.md の一覧）。体の上での場所は関節の位置からの割合で【仮】"""
import numpy as np
# 腕の上がり（真下が0度）→ (外上への回り, 内への向き, 前への倒れ)。前への倒れは、上の縁が前へ倒れる向きが正
SCAPULA = np.array([[7, 14, 25, 12], [21, 20, 27, 8], [27, 22, 29, 7], [65, 31, 32, -2], [158, 59, 20, -22], [169, 60, 20, -23]], float)
# 腕の上がり → (後ろへ, 上へ)
CLAVICLE = np.array([[7, 25, 0], [21, 25, 4], [27, 26, 4], [65, 29, 6], [158, 46, 11], [169, 47, 12]], float)
LINES = {"鎖骨": ("鎖骨の内の端", "鎖骨の外の端"), "肩甲骨": ("肩甲骨の上の角", "肩甲骨の内の縁", "肩甲骨の下の角", "肩甲骨の外の縁", "肩の先", "肩甲骨の内の縁"), "背骨": ("首の付け根の骨", "背骨の胸", "背骨の腰", "仙骨"), "胸骨": ("胸骨の上", "胸骨の下"), "肋骨の下の縁": ("胸骨の下", "肋骨の下の前", "肋骨の下の横"),
         "骨盤": ("仙骨", "骨盤の上の縁", "骨盤の前の角", "恥骨"), "ひざの皿": ("ひざの皿の上", "ひざの皿の下", "すねの出っ張り"), "すね": ("すねの出っ張り", "内くるぶし")}
MUSCLES = {"三角筋の前の縁": ("鎖骨の外の1/3", "三角筋の付く所"), "三角筋の後ろの縁": ("肩甲骨の棘の中ほど", "三角筋の付く所"), "僧帽筋の上の縁": ("首の後ろ", "肩の先"), "僧帽筋の下の縁": ("肩甲骨の内の縁", "背骨の腰"), "広背筋の外の縁": ("わきの後ろ", "肋骨の下の横"), "大胸筋の下の縁": ("わきの前", "胸の下", "胸骨の下"),
           "腹直筋の外の縁": ("肋骨の下の前", "へその横", "恥骨の横"), "外腹斜筋の下の縁": ("肋骨の下の横", "骨盤の上の縁", "骨盤の前の角"), "脊柱起立筋の外の縁": ("背中の起立筋の上", "腰の起立筋", "腰のくぼみ"),
           "大殿筋の上の縁": ("腰のくぼみ", "お尻の横のくぼみ"), "大殿筋の下の縁": ("尾骨", "お尻の外の付け根"), "中殿筋の前の縁": ("骨盤の上の縁", "ももの付け根の横"), "大腿筋膜張筋": ("骨盤の前の角", "ももの外の上"), "縫工筋": ("骨盤の前の角", "ももの内の中ほど", "ひざの内"),
           "大腿直筋": ("骨盤の前の角", "ももの前の中ほど", "ひざの皿の上"), "ハムストリングの外": ("坐骨", "ひざの裏の外"), "ハムストリングの内": ("坐骨", "ひざの裏の内")}
BACK = {"三角筋の後ろの縁", "僧帽筋の上の縁", "僧帽筋の下の縁", "広背筋の外の縁", "脊柱起立筋の外の縁", "大殿筋の上の縁", "大殿筋の下の縁", "ハムストリングの外", "ハムストリングの内", "お尻の付け根の線", "仙骨の三角", "肩甲骨", "背骨"}      # 後ろから見える物
FRONT = {"三角筋の前の縁", "大胸筋の下の縁", "腹直筋の外の縁", "外腹斜筋の下の縁", "大腿筋膜張筋", "縫工筋", "大腿直筋", "鼠径の線", "白線", "鎖骨", "胸骨", "肋骨の下の縁", "ひざの皿", "すね"}      # 前から見える物
# 面に出る折れ目・くぼみ（筋肉の縁ではない線）。網目の輪は、この線に沿わせる
FOLDS = {"鼠径の線": ("骨盤の前の角", "ももの付け根の前", "恥骨の横"), "お尻の付け根の線": ("お尻の付け根の内", "お尻の付け根の中", "お尻の付け根の外"), "白線": ("胸骨の下", "へそ", "恥骨"), "仙骨の三角": ("腰のくぼみ", "尾骨")}
# 皮膚までの深さ mm の目安（細身〜ふつうの体）【仮】
DEPTH = {"鎖骨の内の端": ("front", 2, 14), "鎖骨の外の1/3": ("front", 2, 32), "肩甲骨の内の縁": ("back", 2, 24), "肩甲骨の下の角": ("back", 2, 26), "肩甲骨の棘の中ほど": ("back", 2, 28), "ひざの皿の上": ("front", 1, 14), "ひざの皿の下": ("front", 1, 14), "すねの出っ張り": ("front", 1, 14)}


def _at(T, e): return [float(np.interp(e, T[:, 0], T[:, k])) for k in range(1, T.shape[1])]


def blade(g, U, R, arm):
    """左肩の目印を胸郭の軸で求める。右肩は原点と結果の左右を反転する。"""
    angles = _at(SCAPULA, arm)
    up, inn, tip = np.radians(angles)
    A = g + np.array([-.03, .0, .09]) * R
    L = np.array([np.sin(inn), np.cos(inn), 0.])
    D = np.array([-np.sin(tip), 0., -np.cos(tip)])
    D -= L * (D @ L)
    D /= np.linalg.norm(D)
    lat = L * np.cos(up) - D * np.sin(up)
    dn = D * np.cos(up) + L * np.sin(up)
    T = A - lat * .45 * R
    return angles, dict(tip=A, medial=T, bottom=T + dn * .42 * U + lat * .03 * R,
                        top=T - dn * .13 * U + lat * .05 * R, outer=g + dn * .10 * U - lat * .06 * R)


def landmarks(b, arm=15.):
    """{名前: 左半身の位置 m}。arm は腕の上がり（度）。肩甲骨の向きだけに効く（立ち姿の背中を作るときは 15、T字の骨を描くときは 90）"""
    from ..core.geom import Tree
    r, p = b.rig, b.face; H = lambda n: np.asarray(r.H[r.i[n]], float); g, elb = H("UpperArm.L"), H("Forearm.L"); U = float(np.linalg.norm(elb - g)); arm_ = U; tor = H("Neck")[2] - H("UpperLeg.L")[2]; R = min(U, 1.55 * g[1]); U = min(U, .54 * tor); d = np.radians;      # 腕の長い絵柄では、肩甲骨の横幅は肩幅、縦と肋骨は胴の長さに合わせる
    _, points = blade(g, U, R, arm); back, lift = _at(CLAVICLE, 15.); tree = Tree(p.V, p.T)
    def skin(q, side):      # 前後の面の x
        s = 1. if side == "front" else -1.; t = tree.ray(np.array([[s * .6, q[1], q[2]]]), np.array([[-s, 0., 0.]]) + 0., 1.2)[0][0]; return s * (.6 - t) if t < 1.2 else None
    M = {}; A = points["tip"]; M["肩の関節"] = g; M["肩の先"] = A
    C = A + np.array([.03, -.05, .0]) * U; n = .065 * U; I = C + np.array([np.tan(d(back)) * (C[1] - n), n - C[1], -np.tan(d(lift)) * (C[1] - n)]); x = skin(I, "front"); I[0] = I[0] if x is None else min(I[0], x - .005); M["鎖骨の内の端"], M["鎖骨の外の端"], M["鎖骨の外の1/3"] = I, C, I + (C - I) * .67
    M["肩甲骨の内の縁"], M["肩甲骨の下の角"], M["肩甲骨の上の角"] = points["medial"], points["bottom"], points["top"]
    M["肩甲骨の棘の中ほど"] = (points["medial"] + A) / 2
    M["肩甲骨の外の縁"] = points["outer"]
    neck, pel, chest = H("Neck"), H("Pelvis"), H("Chest"); sp = lambda z, o: np.array([(skin([0, 0, z], "back") or chest[0]) + o, 0., z]); top = I[2]; c7 = top + .16 * U; M["首の後ろ"] = sp(c7 + .22 * U, .010); M["首の付け根の骨"] = sp(c7, .008); M["背骨の胸"] = sp(top - .32 * U, .012); M["背骨の腰"] = sp(top - .95 * U, .014)
    fr = lambda y, z, o: np.array([(skin([0, y, z], "front") or chest[0]) - o, y, z]); M["胸骨の上"] = fr(0., top - .02 * U, .006); M["胸骨の下"] = fr(0., top - .56 * U, .012); M["胸の下"] = fr(.30 * U, top - .64 * U, .010); M["肋骨の下の前"] = fr(.17 * U, top - .80 * U, .012); w = .36 * U; M["肋骨の下の横"] = np.array([chest[0], w, top - .98 * U])
    M["わきの前"], M["わきの後ろ"] = g + np.array([.10, .10, -.12]) * U, g + np.array([-.10, .10, -.12]) * U; M["三角筋の付く所"] = g + (elb - g) * .48
    h, kn, an = H("UpperLeg.L"), H("LowerLeg.L"), H("Foot.L"); t, s = np.linalg.norm(kn - h), np.linalg.norm(an - kn); M["股の関節"], M["ひざの関節"] = h, kn; M["骨盤の前の角"] = np.array([h[0] + .07 * t, h[1] * 1.25, h[2] + .17 * t]); M["骨盤の上の縁"] = np.array([h[0] - .06 * t, h[1] * 1.45, h[2] + .26 * t]); M["仙骨"] = sp(h[2] + .16 * t, .014); M["恥骨"] = fr(0., h[2] - .02 * t, .02); M["ももの付け根の横"] = np.array([h[0], h[1] * 1.7, h[2] - .01 * t])
    for n, k in (("ひざの皿の上", .035), ("ひざの皿の下", -.055), ("すねの出っ張り", -.13)): M[n] = fr(kn[1] + (an[1] - kn[1]) * max(-k, 0), kn[2] + k * s, .006 if "皿" in n else .005)
    M["内くるぶし"] = an + np.array([.0, -.07, .02]) * s
    # お腹・腰・お尻・もも。前後の面の上に置く（面が無ければ関節の前後に）
    f_ = lambda y, z, o=.004: np.array([(lambda x: h[0] + .10 * t if x is None else x - o)(skin([0, y, z], "front")), y, z]); b_ = lambda y, z, o=.004: np.array([(lambda x: h[0] - .10 * t if x is None else x + o)(skin([0, y, z], "back")), y, z]); hy, hz = h[1], h[2]
    crest = M["骨盤の上の縁"][2]; M["へそ"] = f_(0., crest + .01 * t); M["へその横"] = f_(.085 * t + .25 * hy, crest + .01 * t); M["恥骨の横"] = f_(.35 * hy, hz + .01 * t)
    M["腰のくぼみ"] = b_(.52 * hy, hz + .17 * t); M["尾骨"] = b_(.004, hz + .01 * t); M["腰の起立筋"] = b_(.62 * hy, crest + .10 * t); M["背中の起立筋の上"] = b_(.42 * hy, top - .55 * U)
    M["お尻の横のくぼみ"] = np.array([h[0] - .08 * t, hy * 1.62, hz + .02 * t]); M["お尻の外の付け根"] = np.array([h[0] - .07 * t, hy * 1.55, hz - .13 * t]); M["坐骨"] = np.array([h[0] - .10 * t, hy * .62, hz - .09 * t])
    for n, y, z in (("お尻の付け根の内", .38, -.135), ("お尻の付け根の中", .85, -.155), ("お尻の付け根の外", 1.30, -.125)): M[n] = b_(hy * y, hz + z * t)
    M["ももの付け根の前"] = f_(hy * .95, hz + .055 * t); M["ももの外の上"] = np.array([h[0] + .02 * t, hy * 1.72, hz - .16 * t]); q = lambda k, dy: h + (kn - h) * k + np.array([0, dy * hy, 0]); M["ももの前の中ほど"] = f_(q(.5, .12)[1], q(.5, 0)[2]); M["ももの内の中ほど"] = f_(q(.5, -.35)[1], q(.5, 0)[2]); M["ひざの内"] = kn + np.array([-.02 * t, -.42 * hy, .02 * t]); M["ひざの裏の外"], M["ひざの裏の内"] = b_(kn[1] + .28 * hy, kn[2]), b_(kn[1] - .28 * hy, kn[2]); return M


def place(b, path, on, arm=15.):
    """筆の path の名前を、[左右, 高さ] cm（on なし：[前後, 左右, 高さ]）へ直す"""
    if not any(isinstance(q, str) or isinstance(q[0], str) for q in path): return path
    M = landmarks(b, arm); out = []
    for q in path:
        n, d = (q, (0, 0)) if isinstance(q, str) else (q[0], q[1:]) if isinstance(q[0], str) else (None, None)
        if n is None: out.append(q); continue
        if n not in M: raise ValueError(f"骨の目印 {n} はありません。使えるのは {'、'.join(M)}")
        p = M[n] * 100; out.append([p[1] + d[0], p[0] + d[1]] if on == "top" else [p[1] + d[0], p[2] + d[1]] if on else [p[0], p[1] + d[0], p[2] + d[1]])
    return out


def check(b, arm=15.):
    """[{目印, 深さmm, 目安, 言葉}]。深さは、前（後ろ）から見た皮膚と骨の間"""
    from ..core.geom import Tree
    p = b.face; T = Tree(p.V, p.T); M = landmarks(b, arm); out = []
    for n, (side, lo, hi) in DEPTH.items():
        s = 1. if side == "front" else -1.; q = M[n]; t = T.ray(np.array([[s * .6, q[1], q[2]]]), np.array([[-s, 0., 0.]]) + 0., 1.2)[0][0]; e = (s * s * (.6 - t) - s * q[0]) * 1000 if t < 1.2 else float("nan"); out.append(dict(目印=n, 深さmm=round(float(e), 1), 目安=[lo, hi], 言葉="" if lo <= e <= hi else "骨が皮膚に近すぎる・外に出ている" if e < lo else "骨の上の肉が厚い"))
    return out


def _down(b, arms=70.):
    """腕を下ろした姿の肌の点"""
    from ..see import stand
    r, p = b.rig, b.face; D, P, root = stand(r, arms); out = np.zeros_like(p.V); t = np.clip((arms - 40) / 38, 0, 1); V = p.V + sum((k * f for n, k in p.keys.items() for a, f in (("Pose.arm_down40", 1 - t), ("Pose.arm_down78", t)) if n.startswith(a)), np.zeros_like(p.V))
    for n, w in p.W.items():
        i = r.i[n]; k = np.flatnonzero(w > 0); out[k] += w[k, None] * ((V[k] - r.H[i]) @ D[i, 0].T + P[i, 0])
    return out


def shoulders(b):
    """[{項目, 今, 目安, 言葉}]。肩の関節までの横幅を 1 とした比。目安の中心は、参考動画（kAFLc5nN3DjZxWnO.mp4）の 6.2 秒、真正面のコマを画素で測った値"""
    p, r = b.face, b.rig; g = np.asarray(r.H[r.i["UpperArm.L"]], float); V = _down(b); arm = np.clip(sum((w for n, w in p.W.items() if n.startswith(("UpperArm", "Forearm", "Hand"))), np.zeros(len(V))), 0, 1); tor = lambda z: (lambda q: V[q][:, 1].max() if q.any() else np.nan)((np.abs(V[:, 2] - z) < .007) & (arm < .35) & (V[:, 1] > .02) & (V[:, 0] < .06))
    out = [dict(項目="肩先の外側／肩の関節", 今=float(V[(np.abs(V[:, 2] - g[2] + .04) < .012) & (V[:, 1] > g[1] * .9)][:, 1].max() / g[1]), 目安=[1.12, 1.42], 言葉="肩の関節が内側すぎるか、肩先の肉が厚すぎる")]
    U = .54 * (r.H[r.i["Neck"]][2] - r.H[r.i["UpperLeg.L"]][2]); Z = np.arange(g[2] - .05, g[2] - .50 * U - .05, -.01); w = np.array([tor(z) for z in Z]); ok = np.isfinite(w); Z, w = Z[ok], w[ok]; out.append(dict(項目="胴の幅／肩の関節（わきの下）", 今=float(np.nanmax(w[:4]) / g[1]), 目安=[.72, 1.02], 言葉="肋骨の幅が肩に合っていない"))
    k = np.maximum.accumulate(w[::-1])[::-1] - np.minimum.accumulate(w); i = int(np.argmax(k)); out.append(dict(項目="わきの下のふくらみ mm", 今=float(k[i] * 1000), 目安=[0, 6], 言葉=f"わき（高さ {Z[i] * 100:.0f}cm）でくびれ、その下がふくらんでいる。わきから腰へは、まっすぐ細くなる"))
    M = landmarks(b); out.append(dict(項目="肩甲骨の内の縁と背骨の間 mm", 今=float(M["肩甲骨の内の縁"][1] * 1000), 目安=[28, 95], 言葉="左右の肩甲骨が背骨に寄りすぎ・離れすぎ"))
    for q in out: q["今"] = round(q["今"], 2); q["言葉"] = "" if q["目安"][0] <= q["今"] <= q["目安"][1] else q["言葉"]
    return out


def figure(b, title="骨と筋肉の目印", arm=90., views=((0, "正面"), (90, "真横"), (180, "後ろ"), (145, "斜め後ろ")), size=(760, 1000), names=True):
    """体の網目に、骨（青）・筋肉の縁（赤）・折れ目（緑）を重ねた図"""
    import cv2
    from ..flow import BLUE, GREEN, INK, RED, polys, text, wire
    V, F = polys(b.face); M = landmarks(b, arm); top = float(b.face.V[:, 2].max()); sp = top * .98; c = np.array([0, 0, top * .50]); L = [(18, 12, 28, title, (30, 34, 44))]; out = []
    say = {0: ("鎖骨の内の端", "胸骨の下", "肋骨の下の前", "骨盤の前の角", "へその横", "ももの付け根の前", "ももの前の中ほど", "ひざの皿の下", "三角筋の付く所"), 180: ("肩甲骨の内の縁", "肩甲骨の下の角", "腰の起立筋", "骨盤の上の縁", "腰のくぼみ", "お尻の横のくぼみ", "お尻の付け根の中", "ひざの裏の外", "肩の先")}
    for i, (yaw, t) in enumerate(views):
        im = wire(V, F, yaw=yaw, size=size, at=c, span=sp, tint=np.full((len(F), 3), 246), poles=False, line=.3); a = np.radians(yaw); r = np.array([-np.sin(a), np.cos(a), 0]); k = size[1] / sp; P = lambda q: (int(round(size[0] / 2 + (q - c) @ r * k)), int(round(size[1] / 2 - (q[2] - c[2]) * k)))
        for G, col, w in ((FOLDS, GREEN, 2), (MUSCLES, RED, 2), (LINES, BLUE, 3)):
            for k_, ns in G.items():
                if k_ in (BACK if np.cos(a) > .5 else FRONT if np.cos(a) < -.5 else ()): continue
                for sg in (1, -1): cv2.polylines(im, [np.array([P(M[n] * [1, sg, 1]) for n in ns], np.int32)], False, col, w, cv2.LINE_AA)
        for sg in (1, -1): [cv2.circle(im, P(M[n] * [1, sg, 1]), 5, INK, -1, cv2.LINE_AA) for n in ("肩の関節", "股の関節", "ひざの関節")]
        L.append((i * size[0] + 18, 52, 18, t, (90, 96, 108)))
        if names: L += [(i * size[0] + P(M[n])[0] + 8, P(M[n])[1] - 10, 15, n, (20, 60, 130)) for n in say.get(yaw, ())]
        out.append(im)
    return text(np.concatenate(out, 1), L)


ROUND = {"UpperArm": ("Forearm", (.12, .24, .36, .5, .65, .8), (.86, 1.18)), "LowerLeg": ("Foot", (.2, .35, .5, .65), (.78, 1.12))}      # 骨: (次の骨, 測る割合, 丸さの範囲)


def roundness(b):
    """腕とすねの断面の丸さ [{骨, 割合, 幅, 厚み, 比, 範囲, 点}]。比＝もう一方の幅÷前後の幅で、1 が真円。正面の絵と真横の絵へ別々に合わせると、どちらの図も合ったまま板のように平たくなる。回して見るまで気づけないので、数で見張る"""
    p, r = b.face, b.rig; V, T = p.V, p.T; out = []
    for n, (nx, at, lim) in ROUND.items():
        for sd in "LR":
            a, c = np.asarray(r.H[r.i[f"{n}.{sd}"]], float), np.asarray(r.H[r.i[f"{nx}.{sd}"]], float); ax = c - a; size = np.linalg.norm(ax); ax /= size; fw = np.array([1., 0, 0]); fw -= ax * ax[0]; fw /= np.linalg.norm(fw); si = np.cross(ax, fw); X = V - a; h = X @ ax; off = np.linalg.norm(X - h[:, None] * ax, axis=1); near = ((off < .1) & (V[:, 1] * (1 if sd == "L" else -1) > .004))[T].all(1)
            for t in at:
                d = h - t * size; cut = np.flatnonzero(near & (d[T].min(1) < 0) & (d[T].max(1) > 0)); P = []
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    u, v = T[cut, i], T[cut, j]; m = d[u] * d[v] < 0; k = (d[u[m]] / (d[u[m]] - d[v[m]]))[:, None]; P.append(X[u[m]] + (X[v[m]] - X[u[m]]) * k)
                P = np.concatenate(P) if P else np.zeros((0, 3))
                if len(P) < 12: continue
                f_, s_ = P @ fw, P @ si; deep, wide = float(np.ptp(f_)), float(np.ptp(s_)); tip = [int(cut_) for cut_ in {int(np.argmin(np.linalg.norm(X - P[q], axis=1))) for q in (f_.argmin(), f_.argmax(), s_.argmin(), s_.argmax())}]
                out.append(dict(骨=f"{n}.{sd}", 割合=t, 前後=round(deep * 100, 1), 幅=round(wide * 100, 1), 比=round(wide / deep, 2), 範囲=lim, 点=tip))
    return out
