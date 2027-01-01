# Copyright (c) 2026 Lida
"""体の大きな形を、高さごとの表で直す。projects/<名前>/form.json に手順を並べる（上から順に当てる）。

  {"posture": {"z": [0, 90, 104, 125], "x": [0, 26, 38, 0]}}                       立ち姿の前後の曲がり。その高さの体全体を、骨ごと前（＋）へ mm。"head": -6 を足すと、
                                                                                    頭の骨に付く所は高さによらず全部その量だけ動く（顔の形を保つ。表が顔の高さで変わるときは必ず書く）
  {"arms": {"lift": 25, "wide": 8, "y": [4.5, 10], "z": [110, 122]}}                肩先から腕を、骨ごと上・外・後ろ（back）へ mm。首の側は y（cm）でなめらかに 0 へ、わきの下は z で 0 へ
  {"section": {"bones": ["LowerLeg"], "sided": true, "z": [...], "front": [...], "back": [...], "out": [...], "in": [...]}}
                                                                                    断面を前・後ろ・外・内へ mm 広げる（負で縮める）。bones は骨の名前の先頭。sided は左右の脚のように片側ずつの断面。
                                                                                    "front_at"・"back_at" [cm] なら、断面の前・後ろの端をその位置へ合わせる（contour の表の値をそのまま書ける。表の外では3cmで元へ戻る）
                                                                                    胴は "out_at" で、中心から脇までの幅を cm で決められる（わきから腰への細り方を、設定画のとおりにする）
  {"armpit": {"wall": [-0.5, 4.5], "drop": [1, 3]}}                                  わきの下の胴の壁が、腕の骨に引かれないように重みを直す。肩の関節から外へ wall cm の間で、腕の重みを 0 から元まで戻す。
                                                                                    関節より drop cm 下から効く。腕を下ろすとわきがくびれ、その下がふくらんで見えるときに使う。section・limb より先に書く。
                                                                                    腕を下げたときの補正（Pose.arm_down）は元の重み用なので消す（"keep_down": 0.5 で半分残す）
  {"limb": {"bone": "UpperArm", "t": [0, 0.2, 0.5], "up": [3.2, 3.2, 3.0], "down": [...], "front": [...], "back": [...]}}
                                                                                    腕の太さを、骨の軸からの距離 cm で決める（T字の姿勢で上・下・前・後ろ）。t は骨の根元 0〜先 1。根元より内は 25% でなめらかに元の形へ
  {"bust": {"at": [6.3, 115.6], "front": 13.9, "up": 8, "down": 5.5, "in": 6.2, "side": 6}}
                                                                                    胸を、なめらかな山として作り直す（左右とも）。at は山の中心 [左右 cm, 高さ cm]、front はいちばん前の位置 cm、up・down・in・side は中心から裾まで cm。
                                                                                    下は急に、上はゆるく裾へつながる。先に section の front_at で、真横の設定画の前の輪郭（contour の表）に合わせておく。refine の後に書く
  {"bust": {"ball": {"at": [6.8, 114.4], "x": 6.5, "front": 8, "up": 6.8, "down": 6.1, "in": 12, "out": 5.6, "blend": {"up": 3.5, "out": 3, "down": 1.2, "in": 0.4}},
            "ribs": {"z": [97, 104, 112, 118], "x": [10.6, 11.4, 11.5, 11]}, "rings": true}}
                                                                                    胸を、壁に付いた丸みとして作る（こちらを使う）。下と外側の境目まで回り込む。書き方と値の決め方は halo/body/dome.py。上の書き方は、ゆるい山でよいとき
  {"profile": {"on": "back", "z": [114, 122], "y": [0, 6, 12], "to": [[0, 0, -32], [0, 3, -14]]}}      体の後ろ（front で前）の面を、断面の表へ合わせる。to は高さごとに、まん中の線からの出っ張り mm（後ろが正）。T字の設定画の法線から起こして使う。
                                                                                    "at": true なら、to は体の芯（x=0）からの位置 mm。胸の上の斜面のように、まん中の線ごと決めたいとき。"fine": true は谷間のような狭い形（幅1〜2cm）を1.5mm刻みで合わせる。
  {"gather": {"z": [115, 123], "y": 4, "to": 0.4}}                                    まん中へ縦の列を寄せる（形はそのまま）。谷間のように狭い所で急に曲がる面を作る前に書く
  {"fold": {"to": 122.5}}                                                           腕を下ろしたときの、わきの折れ目の高さ cm。折れ目より上で開いている腕と胴のすき間を、腕の内側を胴へ寄せて閉じる。
                                                                                    腕を下ろしたときだけ効く補正（Pose.arm_down）なので、T字・腕上げの形は変わらない。最後に書く
  {"pull": {"at": [-2.5, 13.2, 124], "by": [0, 0, -2], "r": [6, 3.5, 3.5]}}      T字の体の1点（前・外・上 cm）のまわりを、なめらかに by cm 動かす（左右とも）。腕の付け根の下を広げる、など。up（0〜1）は、腕を上げた時に、動かした分をどれだけ戻すか
  {"fold": {"to": 122, "gap": 6}}      gap は後ろのわきのすき間を何 mm まで寄せて細くするか。front [重ねる mm, 寄せる上限 mm] は前のわきで、腕の内側を胸へ寄せる量（既定 [11, 25]）。trim は、腕の芯から前へ何 cm より出た肉を引っ込めるか。lat は、背中の外側を腕へ向けて何 mm 張り出させるか（後ろのわきの折れ目が外へ寄る）。soften の flat: true は、広い出っ張り・くぼみを平らにして、まわりの面へつなぐ（無しは形を保ってしわだけを取る）。mend は [何 mm より細かい段・凸凹を自分で探してならすか, まわり何 mm までならすか, くり返す回数]（[0.25, 7, 5] など。わきのまわりだけ。折れ目の奥は残す）。calm は、腕を下ろして皮膚が寄った胸元・肩の前後の筋を何回ならすか。rear は、そのならしを後ろだけ何 cm 下まで掛けるか（後ろのわきの線が短くなる）。side は "back"・"front"：2つ目の fold に書くと、そちら側だけを差し替える（前と後ろで線の高さを変える）。soften は [{"at": [[前, 外, 上], …], "r": mm, "smooth": 回}]：T字の体の上の点（cm）を指して、腕を下ろした時にそのまわりに出るくぼみ・しわだけをならす
  {"relief": {"sheet": "body8", "view": 4, "cam": [0, 0.84, 1.86], "box": [-11, 11, 115, 129]}}      設定画の法線の絵から起伏を直接起こす（halo/body/emboss.py）。strokes の後、fold の前に書く
  {"shade": {"sheet": "body8", "view": 0, "cam": [0, 0.837, 1.864], "box": [-7, 7, 117, 125], "color": ["#ff8000"]}}      設定画の肌に塗られた柔らかい影の色を、体の肌の画像へ写す（halo/body/tone.py）。形を決め終わった後に書く
  {"even": {"keys": ["hip", "knee"], "smooth": 12}}                                   曲げたときの補正の動く量をならす（粗い網目の角が、曲げたとき細かいでこぼこに見えるとき）。refine の後に書く
  {"blend": {"z": [73, 82]}}                                                        高さの帯（腕を除く）を、上下の面へなめらかにつながる面に張り直す。骨盤とももの付け根のような、部位の境のくびれ・棚を消す。refine の後に書く
  {"poses": {"from": "lida"}}                                                       曲げたときの補正を、同じ体の素体から受け取る。頭を替えた素体（曲げの補正を持たない）を使うときに、いちばん最初に書く
  {"seat": {}}                                                                              お尻の丸みと、ももとの境の線（付け根の線）を作る（halo/body/seat.py）。blend で帯をならした後に書く。場所は骨から決まる。
      変えるとき："full" 頂点を足す mm、"part" 左右の丸みを分ける深さ mm、"center" 頂点の横の位置 cm、"rise" 頂点から上へ丸みが消えるまで cm、"dip" 線の深さ mm、"side" 腰の横のくぼみ mm、
      "ham" 線の下のもも裏のふくらみ mm、"width" 線の幅 cm、"arc" 線の外側の上がり cm、"end": [7.5, 12.5] 線が消え始める・消える横の位置 cm、"peak"・"fold" 高さ cm。出す量は、体の線が見える絵で決める（python -m halo bodyline）。"wave" 最後に磨いて消す凹凸の長さ mm（標準 55）。
  {"polish": {"z": [70, 98], "wave": 40}}                                                    面を磨く：wave mm より短い凹凸だけを消し、大きな丸みは変えない（halo/body/polish.py）。ぼこぼこが残ったか見るのは halo/zebra.py の縞の図。
      脚を上げると線は消えるので、最後に {"raised": {"pose": "hip", ...}} も書く
  {"raised": {"at": [[3.5, 10.5, 124.5], [-2.5, 13.3, 121.8], [-7.5, 11.5, 125]], "r": 55}}      腕を上げたときのわき。前のわき → 底 → 後ろのわきの点（T字の体の [前後, 左右, 高さ] cm）を結んだ線のまわり r mm を、腕を上げた姿勢でなめらかな面に張り直す。"pose": "fwd" なら、腕を前へ出した姿勢で解く。最後（fold の後）に書く
  {"figure": {"head": 1.05, "shoulder": -10, "neck": {"wide": 0.90, "drop": 10}, "arm": {...}, "leg": {...}}}
                                                                                    体つきの比率（頭の大きさ・肩幅・首・腕と脚の太さ）。人物を全部組んだ最後に、服・髪・飾り・骨ごとまとめて当てる。値の決め方は halo/body/figure.py と `python -m halo figure <作品>`
  {"feet": {"in": 5}}                                                               足先を、足首を中心に内へ向ける 度（負で外へ）。骨も回る
      rings true を足すと、胸を囲む輪を、ふくらみの縁に合わせて丸く並べ直す（面の流れ 2 の素体だけ。形は変わらない）。{"rim": 1.0 縁の大きさ, "round": 0.5 円へ寄せる割合, "mid": 1.0 胸の中央の線から空ける幅 cm, "tail": 0.55 上の外側を腕の付け根へ伸ばす割合, "around": 120, "near": 14 まわりをならす回数と広さ cm} で調整。split より前に書く
  {"split": {"not": ["Head", "Hand"]}}                                            四角の面を、四角のまま4つに割って細かくする。輪と列の流れがそのまま残るので、体はこちらを使う。z [[下, 上], …] cm の帯だけにもできる（境は三角で受ける）。
                                                                                  relax（回）で、割ったあとの面をならす。素体は、面の流れ 2（body.json の "flow": 2）で作った物が向く
  {"poses": {"solve": true}}                                                      曲げたときの補正（肩・ひじ・ひざ・股・手首・指）を、ここまでに直した体の形で解き直す（約5秒）。体型を大きく変えたら必要。split より前に1回だけ書く。素体は body.json の寸法で作った物に限る
  {"slide": {"z": [108, 133], "y": [6.5, 18], "x": [-5, 30], "times": 80, "sharp": 45}}                                       面の形を変えずに、点を面に沿って滑らせて四角の大きさをそろえる。胸を盛った後など、一部の面だけが引き伸ばされた所に使う（z を省くと胴と脚の全体）。
  {"refine": {"edge": 12, "not": ["Head", "Hand"]}}                               辺が edge mm より長い面を割って細かくする。元の点の番号は変えず、丸みは面の向きから補う。四角が三角に割れて流れが崩れるので、形を付ける所には使わず、`gather` で列を寄せる。
                                                                                    "z": [[40, 50]] で、その高さの帯だけを割る。"relax": 6 で、粗い網目の角をならす（縮まないように戻しながら。頭・手・足先と、開いた縁は動かさない）
  {"strokes": [{"name": "肩甲骨の内側", "on": "back", "path": [[4, 123], [4, 118], [6, 115]], "r": 12, "mm": -3}]}
                                                                                    線に沿って盛る（＋）・削る（−）mm。refine の後に書く。path は [左右 cm, 高さ cm]（on は front・back から見た面。"top" なら上から見て [左右 cm, 前後 cm]）か、[前後, 左右, 高さ] cm。
                                                                                    r は線からの幅 mm。左右とも同じに当たる（"mirror": false で片側だけ）。"ends": 0 で端まで同じ強さ。
                                                                                    "mm" の代わりに "to": [前後 cm, …]（path と同じ数。on が top なら高さ cm。"from": 139 で、その高さから下を見て当てる＝頭に当てない）なら、線の上の面をその位置へ合わせる。
                                                                                    "step": 6 を付けると、線を境にした段になる（6mm の幅で上がり、線の外側だけが mm 高く、r で元へ）。
                                                                                    "smooth": 30 なら、盛らずに線のまわりのでこぼこだけをならす（回数）。"fair": true を足すと、線のまわり r mm を、まわりの面へなめらかにつながる面で張り直してからならす。
                                                                                    path には骨の目印の名前も書ける："肩甲骨の下の角"、ずらすなら ["肩甲骨の下の角", 左右 cm, 上 cm]（一覧は halo/body/anatomy.py）
z は床からの高さ cm（靴のかかとで足先を下げる前）。表の間はなめらかにつなぎ、端の外は端の値。
表情と姿勢の補正も同じ変形で付いて行く。どこを何 mm 直すかは `python -m halo contour` のずれで決め、必ず図で見る。"""
import json
from pathlib import Path
import numpy as np
KEYS = {"navel": {"at", "size", "depth", "lean"}, "polish": {"z", "wave", "keep", "feather", "pose", "on"}, "seat": {"part", "center", "rise", "peak", "fold", "full", "dip", "ham", "arc", "width", "end", "side", "wave"}, "poses": {"from", "solve"}, "figure": {"head", "shoulder", "round", "neck", "arm", "leg", "tone"}, "hand": {"sheet", "length", "thumb", "flesh", "roots", "blush", "nails", "palm"}, "split": {"not", "z", "times", "relax"}, "slide": {"z", "y", "x", "sharp", "times"}, "gather": {"z", "y", "to", "feather", "on", "calm"}, "blend": {"z", "smooth"}, "even": {"keys", "smooth"}, "profile": {"on", "z", "y", "to", "limit", "feather", "at", "fine"}, "pull": {"at", "by", "r", "up"}, "posture": {"z", "x", "head"}, "arms": {"lift", "wide", "back", "y", "z"}, "section": {"bones", "sided", "z", "front", "back", "out", "in", "front_at", "back_at", "out_at"}, "armpit": {"wall", "drop", "keep_down", "smooth"}, "limb": {"bone", "t", "up", "down", "front", "back", "round"}, "bust": {"ball", "ribs", "rings", "at", "front", "up", "down", "in", "side", "full", "wide"}, "fold": {"to", "gap", "front", "trim", "lat", "calm", "rear", "soften", "side", "mend"}, "relief": {"sheet", "view", "cam", "box", "shift", "feather", "max", "gain", "sym", "blur", "bones", "mirror", "detail", "times", "color", "boost"}, "shade": {"sheet", "view", "cam", "box", "shift", "sym", "color", "base", "gain", "dark", "line", "blur", "feather"}, "raised": {"at", "r", "smooth", "arms", "pose"}, "feet": {"in"}, "refine": {"edge", "not", "times", "relax", "z"}, "strokes": None}
STROKE = {"name", "on", "path", "r", "mm", "to", "smooth", "step", "from", "mirror", "ends", "fair"}


def table(z, v):
    from scipy.interpolate import PchipInterpolator
    z = np.asarray(z, float) / 100; f = PchipInterpolator(z, np.asarray(v, float) / 1000); return lambda x: f(np.clip(x, z[0], z[-1]))


def ramp(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def validate(L):
    if not isinstance(L, list): raise ValueError("form.json: 手順の配列が必要です")
    for i, q in enumerate(L):
        if not isinstance(q, dict) or len(q) != 1 or next(iter(q)) not in KEYS: raise ValueError(f"form[{i}]: {'・'.join(KEYS)} のどれか1つを書いてください")
        k, v = next(iter(q.items()))
        if k == "strokes":
            for j, x in enumerate(v):
                if set(x) - STROKE or not {"path", "r"} <= set(x) or ("mm" in x) + ("to" in x) + ("smooth" in x) != 1 or "to" in x and (x.get("on") not in ("front", "back", "top") or len(x["to"]) != len(x["path"])) or any(not isinstance(a, str) and len(a) != (3 if isinstance(a[0], str) or "on" not in x else 2) for a in x["path"]): raise ValueError(f"form[{i}].strokes[{j}] {x.get('name', '')}: path・r と、mm・to・smooth のどれか1つが必要で、使えるのは {'、'.join(sorted(STROKE))}（on があれば path は [左右, 高さ]、無ければ [前後, 左右, 高さ]）")
            continue
        bad = set(v) - KEYS[k]
        if bad: raise ValueError(f"form[{i}].{k}: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'、'.join(sorted(KEYS[k]))}）")
        if k == "hand" and "nails" in v:
            from . import nail
            nail.validate(v["nails"])
        if k == "figure":
            from . import figure
            figure.validate(v)
        if k in ("posture", "section"):
            z = v.get("z", [])
            if len(z) < 2 or any(b <= a for a, b in zip(z, z[1:])): raise ValueError(f"form[{i}].{k}.z: 低い順に2つ以上の高さ cm が必要です")
            for n in ("x", "front", "back", "out", "in", "front_at", "back_at", "out_at"):
                if n in v and len(v[n]) != len(z): raise ValueError(f"form[{i}].{k}.{n}: z と同じ {len(z)} 個の値が必要です")
    return L


def _face(b, head):
    """顔の面とみなす割合 0〜1（あごの線＝耳の下からあご先 より上で、頭の骨に半分以上付く点）。あご先は首の骨の重みが1割ほど混ざるので、そのまま使うと、
    体を曲げたときに口の下からあご先だけが顔から外れて動く（リダで1.3mm。下唇の下の面が波打ち、真横で口の横に明るい欠けが出た）"""
    L = b.landmarks
    if any(np.shape(L.get(k)) != (3,) for k in ("eye", "chin", "head_center")): return np.zeros(len(head))
    V = b.face.V; e, c, o = (np.asarray(L[k], float) for k in ("eye", "chin", "head_center")); u = e[2] - c[2]; line = np.interp(V[:, 0], [o[0] + .25 * u, c[0]], [e[2] - .5 * u, c[2] - .12 * u])
    return ramp(V[:, 2] - line, -.10 * u, .10 * u) * ramp(head, .5, .7) * ramp(V[:, 0], o[0] - .1 * u, o[0] + .3 * u)


def _all(b, fn):
    """点・骨・目印を同じ変形で動かす。fn(点, 頭の骨に付く割合 0〜1) → 新しい点。顔の形を保ちたい変形は、割合 1 の所を一様に動かす"""
    from scipy.spatial import cKDTree
    B = b.rig.b; own = {n for n in B if n == "Head"}
    while more := {n for n, x in B.items() if x.get("parent") in own} - own: own |= more
    w = lambda p: np.clip(sum((x for n, x in p.W.items() if n in own), np.zeros(len(p.V))), 0, 1); W0, tree = w(b.face), cKDTree(b.face.V); W0 = W0 + (1 - W0) * _face(b, W0); of = w
    w = lambda p: W0 if p is b.face and len(W0) == len(p.V) else of(p)
    marks = {n: (np.asarray(x, float), W0[tree.query(np.asarray(x, float)[None])[1]]) for n, x in b.landmarks.items() if np.shape(x) == (3,)}; b.warp(lambda P, part, rest: fn(P, w(part)))
    for n, x in B.items():
        h = float(n in own); g = 1. if h or any(c in own and B[c].get("parent") == n for c in B) else 0.
        for e, k in (("head", h), ("tail", g)): x[e] = fn(np.asarray(x[e], float)[None], np.array([k]))[0].tolist()
    b.rig.refresh(); b.landmarks.update({n: fn(x[None], h)[0] for n, (x, h) in marks.items()})


def section(b, q):
    f = b.face; T = {k: table(q["z"], q[k]) for k in ("front", "back", "out", "in") if k in q}; At = {k: table(q["z"], np.asarray(q[k + "_at"], float) * 10) for k in ("front", "back", "out") if k + "_at" in q}; lo, hi = q["z"][0] / 100, q["z"][-1] / 100; own = lambda p, s: np.clip(sum((w for n, w in p.W.items() if n.startswith(tuple(q["bones"])) and (not s or n.endswith(s))), np.zeros(len(p.V))), 0, 1)
    J = {}; E = _edges(f.T, len(f.V)); E = E[np.abs(f.V[E[:, 0], 2] - f.V[E[:, 1], 2]) > .008]
    for s, sg in ((".L", 1), (".R", -1)) if q.get("sided") else (("", 0),):
        w = own(f, s); e = E[(w[E] > .5).all(1)]; P = np.concatenate([f.V[w > .5]] + [f.V[e[:, 0]] * (1 - t) + f.V[e[:, 1]] * t for t in (.17, .33, .5, .67, .83)])      # 粗い網目の傾いた輪でも、同じ高さの前と後ろを両方測れるように、辺の途中も数える
        if "out" in At and not sg and "UpperArm.L" in b.rig.i: P = P[(np.abs(P[:, 1]) < abs(b.rig.H[b.rig.i["UpperArm.L"]][1]) + .004) | (P[:, 2] < b.rig.H[b.rig.i["UpperArm.L"]][2] - .10)]      # 肩から先の腕を、胴の幅に数えない
        Z = np.arange(P[:, 2].min(), P[:, 2].max() + .01, .01); R = []
        for z in Z: p = P[np.abs(P[:, 2] - z) < .012]; R.append([*p.min(0)[:2], *p.max(0)[:2]] if len(p) > 5 else [np.nan] * 4)
        R = np.array(R); ok = np.isfinite(R[:, 0]); R = np.stack([np.interp(Z, Z[ok], R[ok, k]) for k in range(4)], 1); K = np.exp(-(np.arange(-3, 4) / 1.5) ** 2 / 2); K /= K.sum(); R = np.stack([np.convolve(np.pad(R[:, k], 3, "edge"), K, "valid") for k in range(4)], 1); J[s] = (sg, Z, R)
    def fn(P, part, rest):
        P = P.copy()
        for s, (sg, Z, R) in J.items():
            w = own(part, s)
            if not w.any(): continue
            z = rest[:, 2]; e = [np.interp(z, Z, R[:, k]) for k in range(4)]; u = np.clip((rest[:, 0] - (e[0] + e[2]) / 2) / np.maximum((e[2] - e[0]) / 2, .01), -1.1, 1.1); c = (e[1] + e[3]) / 2 if sg else 0.; v = np.clip((rest[:, 1] - c) / np.maximum((e[3] - e[1]) / 2, .01), -1.1, 1.1) * (sg or 1); fade = ramp(z, lo - .03, lo) * (1 - ramp(z, hi, hi + .03)); g = lambda k: (T[k](z) if k in T else 0.) + (((At[k](z) - e[2]) if k == "front" else (e[0] - At[k](z))) * fade if k in At and k != "out" else 0.)
            P[:, 0] += w * (g("front") * np.maximum(u, 0) - g("back") * np.maximum(-u, 0)); out_ = (At["out"](z) - (e[3] - e[1]) / 2) * fade if "out" in At and not sg else 0.; d = (g("out") + out_) * np.maximum(v, 0) - (g("in" if sg else "out") + out_) * np.maximum(-v, 0); P[:, 1] += w * d * (sg or 1)
        return P
    for p in b.parts.values(): p.V = fn(p.V, p, p.V)      # 動く量は休止の点だけで決まる＝表情の差は変わらないので、キーごとに計算し直さない


def armpit(b, wall=(-.5, 4.5), drop=(1, 3), keep_down=0., smooth=6):
    p, r = b.face, b.rig
    for sd, sg in (("L", 1), ("R", -1)):
        g = np.asarray(r.H[r.i[f"UpperArm.{sd}"]], float); V = p.V; names = [n for n in p.W if n.startswith(("UpperArm", "Forearm")) and n.endswith("." + sd)]; a = sum((p.W[n] for n in names), np.zeros(len(V))); lim = ramp(V[:, 1] * sg - g[1] * sg, wall[0] / 100, wall[1] / 100); lim = lim + (1 - lim) * (1 - ramp(g[2] - V[:, 2], drop[0] / 100, drop[1] / 100)); new = np.minimum(a, lim); q = a > new + 1e-6
        if not q.any(): continue
        body = [n for n in ("Spine", "Chest", "UpperChest") if n in p.W]; have = sum((p.W[n] for n in body), np.zeros(len(V))); give = (a - new)[q]; k = (new / np.maximum(a, 1e-9))[q]
        for n in names: p.W[n] = p.W[n].copy(); p.W[n][q] *= k
        for k_ in (f"Pose.arm_down40.{sd}", f"Pose.arm_down78.{sd}"):      # 元の重みに合わせて解かれた補正なので、重みを変えた所には掛けない
            if k_ in p.keys: p.keys[k_] = p.keys[k_] * keep_down
        for n in body: p.W[n] = p.W[n].copy(); p.W[n][q] += give * np.where(have[q] > .02, p.W[n][q] / np.maximum(have[q], 1e-9), float(n == "Chest"))
        w = p.weld if p.weld is not None else np.arange(len(V)); m = w.max() + 1; T = w[p.T]; E = _edges(T, m); c = np.bincount(w, minlength=m); deg = np.maximum(np.bincount(E.ravel(), minlength=m), 1); U = np.zeros((m, 3)); np.add.at(U, w, V); U /= c[:, None]; near = np.clip(1.6 - np.linalg.norm(U - (g + [0, 0, -.02]), axis=1) / .065, 0, 1) * ramp(g[2] + .02 - U[:, 2], 0, .02)
        for n in list(p.W):      # わきのまわりだけ、重みを網目に沿ってならす（下ろしたときの小さな折れを消す）
            x = np.bincount(w, p.W[n], m) / c
            if not (near * (x > 0)).any(): continue
            for _ in range(smooth): x = x + near * .5 * ((np.bincount(E[:, 0], x[E[:, 1]], m) + np.bincount(E[:, 1], x[E[:, 0]], m)) / deg - x)
            p.W[n] = x[w]
        total = sum(p.W.values()); p.W = {n: v / np.maximum(total, 1e-9) for n, v in p.W.items()}      # ならした後も、合計を 1 にそろえる


def limb(b, q):
    from scipy.interpolate import PchipInterpolator
    f, r = b.face, b.rig; bone = q["bone"]; nxt = {"UpperArm": "Forearm", "Forearm": "Hand"}[bone]; t = np.asarray(q["t"], float); done = {}; line = lambda v: (lambda f_: lambda x: f_(np.clip(x, t[0], t[-1])))(PchipInterpolator(t, np.asarray(v, float) / 100))      # 直線でつなぐと、表の点ごとに輪のような折れが出る
    for sd in ("L", "R"):
        o, e = (np.asarray(r.H[r.i[f"{n}.{sd}"]], float) for n in (bone, nxt)); L = np.linalg.norm(e - o); ax = (e - o) / L; up = np.array([0, 0, 1.]) - ax * ax[2]; up /= np.linalg.norm(up); fw = np.array([1., 0, 0]) - ax * ax[0]; fw -= up * (fw @ up); fw /= np.linalg.norm(fw)
        local = lambda P, o=o, ax=ax, up=up, fw=fw, L=L: ((P - o) @ ax / L, (P - o) @ up, (P - o) @ fw); s, u, w = local(f.V); arm = sum((x for n, x in f.W.items() if n.endswith("." + sd) and n.startswith(("UpperArm", "Forearm", "Shoulder"))), np.zeros(len(f.V))); near = (np.abs(u) < .12) & (np.abs(w) < .12) & (s > -.3) & (s < 1.2); X = np.arange(-.3, 1.2, .03); R = []
        for x in X:
            i = near & (np.abs(s - x) < .03); m = i & (arm > .35) if x > .12 else i; R.append([u[m].max(), -u[m].min(), w[m].max(), -w[m].min()] if m.sum() > 6 else [np.nan] * 4)
        R = np.array(R); R = np.stack([np.interp(X, X[np.isfinite(R[:, k])], R[np.isfinite(R[:, k]), k]) for k in range(4)], 1); done[sd] = (local, up, fw, X, R, float(o[1]))
    def fn(P, part, rest):
        P = P.copy(); head = np.clip(sum((x for n, x in part.W.items() if n in ("Head", "Neck", "Jaw") or n.startswith("Eye")), np.zeros(len(P))) if part.W else np.zeros(len(P)), 0, 1)
        for sd, (local, up, fw, X, R, y0) in done.items():
            s, u, w = local(rest); on = ramp(s, -.25, .02) * (1 - ramp(s, t[-1], t[-1] + .2)) * (rest[:, 1] * y0 > 0) * (1 - ramp(np.abs(u), .08, .115)) * (1 - ramp(np.abs(w), .1, .14)) * (1 - head)      # 急に打ち切ると、ほおに横の筋が出る。頭は動かさない
            for k, (n, d, vec) in enumerate((("up", u, up), ("down", -u, -up), ("front", w, fw), ("back", -w, -fw))):
                if n in q: now = np.maximum(np.interp(s, X, R[:, k]), .008); P += (np.maximum(d, 0) * (line(q[n])(s) / now - 1) * on)[:, None] * vec
        return P
    for p in b.parts.values(): p.V = fn(p.V, p, p.V)
    if not q.get("round"): return
    # 断面を、指定した4方向の太さを通る楕円へ丸める（角の線を消す）
    for sd, (local, up, fw, X, R, y0) in done.items():
        s, u, w = local(f.V); arm = np.clip(sum((x for n, x in f.W.items() if n.endswith("." + sd) and n.startswith(("UpperArm", "Forearm", "Shoulder"))), np.zeros(len(f.V))), 0, 1); on = q["round"] * ramp(s, -.08, .16) * (1 - ramp(s, t[-1], t[-1] + .2)) * ramp(arm, .3, .8) * (np.abs(u) < .1) * (np.abs(w) < .1); U, D_, F, B = (line(q[n])(s) for n in ("up", "down", "front", "back")); cu, cw = (U - D_) / 2, (F - B) / 2; ro = np.maximum(np.hypot((u - cu) / ((U + D_) / 2), (w - cw) / ((F + B) / 2)), .3); f.V = f.V + (on * np.clip(1 / ro - 1, -.35, .35))[:, None] * ((u - cu)[:, None] * up + (w - cw)[:, None] * fw)


def bust(b, q, folder=None):
    if "ball" in q:
        from . import dome
        return dome.make(b, q)
    from ..core.geom import Tree
    p = b.face; tree = Tree(p.V, p.T); V = p.V; cy, cz = np.asarray(q["at"], float) / 100; up, dn, inn, sd = (q[k] / 100 for k in ("up", "down", "in", "side")); ray = lambda y, z: (lambda t: np.where(t < 1.2, .6 - t, np.nan))(tree.ray(np.stack([np.full(len(y), .6), y, z], 1), np.tile([-1., 0., 0.], (len(y), 1)) + 0., 1.2)[0]); D = np.full(len(V), -np.inf); Y = np.zeros(len(V))
    for sg in (1, -1):
        rad = lambda a: 1 / np.sqrt((np.cos(a) / np.where(np.cos(a) >= 0, sd, inn)) ** 2 + (np.sin(a) / np.where(np.sin(a) >= 0, up, dn)) ** 2)      # 中心から裾まで
        A = np.linspace(-np.pi, np.pi, 97)[:-1]; e = ray((cy + np.cos(A) * rad(A) * 1.06) * sg, cz + np.sin(A) * rad(A) * 1.06); ok = np.isfinite(e); e = np.interp(A, np.r_[A[ok] - 2 * np.pi, A[ok], A[ok] + 2 * np.pi], np.tile(e[ok], 3)); K = np.exp(-(np.arange(-8, 9) / 3.5) ** 2 / 2); e = np.convolve(np.r_[e[-8:], e, e[:8]], K / K.sum(), "valid")
        y, z = V[:, 1] * sg - cy, V[:, 2] - cz; a = np.arctan2(z, y); ro = np.hypot(y, z) / rad(a); i = np.flatnonzero((ro < 1.) & (V[:, 0] > 0)); i = i[np.abs(ray(V[i, 1], V[i, 2]) - V[i, 0]) < .004]; ro, a = ro[i], a[i]; edge = np.interp(a, np.r_[A - 2 * np.pi, A, A + 2 * np.pi], np.tile(e, 3)); mid = e.mean(); k = ro * ro * (2 - ro); wall = edge * k + mid * (1 - k); u = (np.sin(a) + 1) / 2; lo_, hi_ = q.get("full", [.62, 1.4]); pw = lo_ + (hi_ - lo_) * u * u * (3 - 2 * u)
        D[i] = np.maximum(D[i], wall + (q["front"] / 100 - mid) * (1 - ro ** 2) ** pw - V[i, 0])      # 中央で左右が重なる所は、前にある方。壁の高さ k は中心で傾き 0（直線でつなぐと、頂点が円すいのようにとがる）
        y, z = V[:, 1] * sg - cy, V[:, 2] - cz; a = np.arctan2(z, y); ro = np.hypot(y, z) / rad(a); Y += np.where((V[:, 1] * sg > 0) & (V[:, 0] > -.03), sg * q.get("wide", 0) / 100 * np.clip(1 - ro ** 2, 0, 1) * np.clip(np.cos(a), 0, 1) * ramp(V[:, 0], -.03, .03), 0)      # 横へのふくらみ
    D = np.where(np.isfinite(D), D, 0.)
    p.V = V + np.stack([D, Y, 0 * D], 1)
    if q.get("rings"):      # 縁：ふくらみが始まる所（中心から裾までの割合 1）
        from . import rings
        o = q["rings"] if isinstance(q["rings"], dict) else {}
        def inside(P): y, z = P[:, 1] - cy, P[:, 2] - cz; a = np.arctan2(z, y); return np.hypot(y, z) / rad(a) / o.get("rim", 1.)
        tree = Tree(p.V, p.T); return rings.rounds(b, inside, [float(ray(np.array([cy]), np.array([cz]))[0]), cy, cz], round_=o.get("round", .5), around=o.get("around", 120), near=o.get("near", 14.), mid=o.get("mid", 1.), tail=o.get("tail", .55))


def pull(b, q):
    """T字の体の1点（at）のまわりを、r cm の広さでなめらかに by だけ動かす（左右とも）。わきの底を下げる、など"""
    p = b.face; a, d, w = (np.asarray(q[k], float) / 100 for k in ("at", "by", "r")); V = p.V.copy(); hand = sum((x for n, x in p.W.items() if n.startswith(("Hand", "Forearm", "Head", "Jaw"))), np.zeros(len(V)))
    for sd, sg in (("L", 1.), ("R", -1.)):
        x = (np.exp(-(((p.V - a * [1, sg, 1]) / w) ** 2).sum(1)) * (1 - np.clip(hand, 0, 1)))[:, None] * d * [1, sg, 1]; V += x
        for k in ("45", "100") if q.get("up") else (): n = f"Pose.arm_up{k}.{sd}"; p.keys[n] = p.keys.get(n, 0) - x * q["up"]
    p.V = V


def _edges(T, size):
    """両端を小さい順にした辺。整数1列で重複を除き、始点、終点の順を保つ。"""
    a = np.asarray(T, np.int64)
    b = a[:, [1, 2, 0]]
    keys = np.unique(np.minimum(a, b) * size + np.maximum(a, b))
    return np.column_stack(divmod(keys, size))


def _band(V, T, lo, hi):
    """光線が通る高さと重なる三角形。境界をまたぐ面も残す。"""
    z = V[:, 2]
    below, above = z < lo - 1e-7, z > hi + 1e-7
    a, b, c = T.T
    return ~(below[a] & below[b] & below[c] | above[a] & above[b] & above[c])


def _gather(cols, F, m):
    """面の値 F (面,3) を、頂点の列 cols の順に点へ足し込む。np.add.at を列ごとに呼ぶのと、足す順番も結果も同じ"""
    at = np.concatenate(cols)
    return np.stack([np.bincount(at, np.tile(F[:, k], len(cols)), m) for k in range(3)], 1)


def _net(E, size):
    """辺 E の隣の平均を作る行列（CSR、列は頂点順）と、点ごとの辺の数。同じ E で ease を何度も呼ぶときに1度だけ作って渡す"""
    from scipy.sparse import coo_matrix
    u, v = E.T; i, j = np.r_[u, v], np.r_[v, u]; deg = np.bincount(i, minlength=size)
    return coo_matrix((1. / deg[i], (i, j)), (size, size)).tocsr(), deg


def ease(Z, w, n, E, a, b, net=None):
    """点 Z を、隣の平均へ n 回寄せる（奇数回目は a、偶数回目は b の強さ。b が負なら縮みを戻す）。w は点ごとの効き。効く点だけを計算する。net は _net(E, len(Z))（省略できる。結果は同じ）"""
    from scipy.sparse import coo_matrix, csr_matrix
    w = np.asarray(w, float).ravel(); act = np.flatnonzero(np.abs(w) > 1e-7)
    if not len(act) or not n: return Z.copy()
    if net is None:
        at = np.full(len(Z), -1); at[act] = np.arange(len(act))
        u, v = E.T
        left, right = at[u] >= 0, at[v] >= 0
        i, j = at[np.r_[u[left], v[right]]], np.r_[v[left], u[right]]
        deg = np.bincount(i, minlength=len(act))
        # CSR の列を元の頂点順で確定してから、繰り返し動かす点を配列の先頭へ集める。
        M = coo_matrix((np.ones(len(i)) / deg[i], (i, j)), (len(act), len(Z))).tocsr()
    else: M, deg = net[0][act], net[1][act]      # 行を抜くだけなので、列の順（足す順番）は上と同じ
    ring = np.zeros(len(Z), bool); ring[M.indices] = True; ring[act] = False; fixed = np.flatnonzero(ring)
    at = np.empty(len(Z), M.indices.dtype); at[act] = np.arange(len(act)); at[fixed] = len(act) + np.arange(len(fixed))
    X = Z[np.r_[act, fixed]]
    M = csr_matrix((M.data, at[M.indices], M.indptr), shape=(len(act), len(X)))
    moving = X[:len(act)]
    scale = w[act, None] * (deg > 0)[:, None]
    step = (scale * a, scale * b)
    for t in range(n):
        move = M @ X; move -= moving; move *= step[t % 2]; moving += move
    out = Z.copy(); out[act] = moving; return out


def fair(Z, inside, E, times=3):
    """inside の点を、まわりの面に傾きまでそろえてつながる、いちばんなめらかな面へ張り直す（2重のラプラシアンが 0）。重みは辺の長さで決まるので、1回目は一様にし、解いた形の長さで取り直す（元の急なへこみの長さに引っぱられない）"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    i, j = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]; hot = np.zeros(len(Z), bool); hot[inside] = True; ring = hot.copy()
    for _ in range(3): ring[i[ring[j]]] = True
    use = np.flatnonzero(ring); at = np.full(len(Z), -1); at[use] = np.arange(len(use)); k = ring[i] & ring[j]; a, b = at[i[k]], at[j[k]]; f, c = np.flatnonzero(hot[use]), np.flatnonzero(~hot[use]); X = Z[use].copy()
    for t in range(times):
        w = 1 / np.maximum(np.linalg.norm(X[a] - X[b], axis=1), 1e-3) if t else np.ones(len(a)); A = coo_matrix((w, (a, b)), (len(use),) * 2).tocsr(); L = diags(np.ones(len(use))) - diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A; B = (L.T @ L).tocsr()
        lu = splu(B[f][:, f].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); rhs = -(B[f][:, c] @ X[c]); X[f] = np.stack([lu.solve(rhs[:, q]) for q in range(3)], 1)
    out = Z.copy(); out[use[f]] = X[f]; return out


def _grid(z, y, to, fine):
    """断面の表 → 細かい升目の高さ・横の位置（cm）と、そこでの出っ張り（mm）"""
    from scipy.ndimage import gaussian_filter
    z, y, to = np.asarray(z, float), np.asarray(y, float), np.asarray(to, float); o = np.argsort(z); z, to = z[o], to[o]
    g = .15 if fine else .5; zs, ys = np.arange(z[0], z[-1] + .01, g), np.arange(0, y[-1] + .01, g); G = np.stack([np.interp(zs, z, [np.interp(v, y, row) for row in to]) for v in ys], 1)
    if fine:      # 点と点を直線で結ぶと、つなぎ目が縦横の線に見える。まん中で左右がつながる、なめらかな面にする
        from scipy.interpolate import PchipInterpolator as Pchip
        ym, tm = (np.r_[-y[:0:-1], y], np.c_[to[:, :0:-1], to]) if y[0] < 1e-9 else (y, to); G = Pchip(z, Pchip(ym, tm, axis=1)(ys), axis=0)(zs); G = np.concatenate([G[:, 8:0:-1], G], 1); G = gaussian_filter(G, (2.5, 1.2), mode="nearest")[:, 8:]
    return g, zs, ys, G


def missed(b, v, cloth=()):
    """`"at": true` の表で決めた形が、最後まで残っているか → (いちばん外れた所のずれ mm, その場所 m)。後ろの手順の「ならす」筆が、前に作った谷や丸みを消すことがある。cloth（部品の名前）が前にある所は数えない（服の下の肌は、突き抜けないように引っ込めてある）"""
    from ..core.geom import Tree
    f = b.face; sg = -1. if v.get("on", "back") == "back" else 1.; g, zs, ys, G = _grid(v["z"], v["y"], v["to"], bool(v.get("fine"))); t = Tree(np.asarray(f.V, float), f.T); C = [b.parts[n] for n in cloth]; cover = Tree(np.concatenate([p.V for p in C]).astype(float), np.concatenate([p.T + n for p, n in zip(C, np.cumsum([0] + [len(p.V) for p in C]))])) if C else None; best = 0., np.zeros(3); in_y = ys <= ys[-1] - 2
    for m in (1., -1.):
        P = np.stack([np.full(G.size, sg * .5), np.tile(ys, len(zs)) * m / 100, np.repeat(zs, len(ys)) / 100], 1); h, tri = t.ray(P, np.tile([-sg, 0., 0.], (G.size, 1)) + 0., .75); h = h.reshape(G.shape); on = np.isfinite(h) & (h < .7) & in_y; tilt = np.abs(t.normal(np.maximum(tri, 0))[:, 0]).reshape(G.shape)      # 斜めの面では、前後のずれが実際より大きく出る。面に垂直な距離にする
        if cover is not None: on &= ~(cover.ray(P, np.tile([-sg, 0., 0.], (G.size, 1)) + 0., .75)[0].reshape(G.shape) < h + .001)
        d = np.where(on, np.abs((.5 - h) * 1000 - G) * tilt, 0); k = int(d.argmax())
        if d.ravel()[k] > best[0]: best = float(d.ravel()[k]), P[k] - [sg * h.ravel()[k], 0, 0]
    return best


def profile(b, z, y, to, on="back", limit=(-8, 22), feather=3., times=4, mid=(.0, .06), at=False, fine=False, near=None):
    """体の後ろ（前）の面を、高さごとの断面の表へ合わせる。to[高さ][外への位置] は、まん中の線からの出っ張り mm（後ろへ・前へが正）。表は設定画の法線から起こせる。
    奥行き mid[0]〜mid[1] m（体の芯から後ろへ）で 0→全量にするので、脇腹や腕の下の面も一緒に付いて動き、境に角が立たない"""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from ..core.geom import Tree
    f = b.face; sg = -1. if on == "back" else 1.; g, zs, ys, G = _grid(z, y, to, fine)
    for _ in range(times):
        V = f.V; t = Tree(V, f.T); D = []
        for m in (1., -1.):
            P = np.stack([np.full(G.size, sg * .5), np.tile(ys, len(zs)) * m / 100, np.repeat(zs, len(ys)) / 100], 1); h = t.ray(P, np.tile([-sg, 0., 0.], (G.size, 1)) + 0., .75)[0].reshape(G.shape); now = (.5 - h) * 1000; ok = np.isfinite(now) & (h < .7); now = now if at else now - now[:, :1]; d = np.where(ok, G - now, np.nan)
            for a in d:      # 体の縁より外は、縁の値を延ばす
                k = np.flatnonzero(np.isfinite(a)); a[:] = np.interp(np.arange(len(a)), k, a[k]) if len(k) else 0
            D.append(gaussian_filter(np.clip(d, *limit), (2., 1.) if fine else (2., 1.5), mode="nearest"))
        a = np.abs(V[:, 1]) * 100; h = V[:, 2] * 100; uv = [np.clip((h - zs[0]) / g, 0, len(zs) - 1), np.clip(a / g, 0, len(ys) - 1)]; q = np.where(V[:, 1] > 0, map_coordinates(D[0], uv, order=1), map_coordinates(D[1], uv, order=1))
        w = ramp(V[:, 0] * sg, mid[0], mid[1]) * ramp(h, zs[0] - feather, zs[0]) * (1 - ramp(h, zs[-1], zs[-1] + feather)) * (1 - ramp(a, ys[-1] - 1, ys[-1] + feather)) * (1 if near is None else near(a, h)); f.V = V + np.stack([sg * q * w / 1000, 0 * w, 0 * w], 1)


def rough(P, n, j, r=.012):
    """点 j のまわり r の面（なだらかな曲面）から、面がどれだけ細かく飛び出し・へこんでいるか（mm）。n は点の向き（0 の点は数えない）"""
    from scipy.spatial import cKDTree
    use = np.flatnonzero(np.abs(n).sum(1) > 0); Q, M = P[use], n[use]; t = cKDTree(Q); out = np.zeros(len(j))
    for a in range(0, len(j), 1000):
        b = j[a:a + 1000]; far, q = t.query(P[b], k=min(160, len(Q)), distance_upper_bound=r); on = np.isfinite(far); m = min(int(on.sum(1).max()), q.shape[1]); q, on = np.where(on, q, 0)[:, :m], on[:, :m]; N = n[b]; on &= (M[q] * N[:, None]).sum(-1) > .5
        d = (Q[q] - P[b][:, None]) / r; z = (d * N[:, None]).sum(-1); x = np.cross(N, [.3, .5, .8]); x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12); y = np.cross(N, x); u, w = (d * x[:, None]).sum(-1), (d * y[:, None]).sum(-1)
        X = np.stack([np.ones_like(u), u, w, u * u, u * w, w * w], -1) * on[..., None]; z = z * on; c = np.linalg.solve(np.einsum("nki,nkj->nij", X, X) + 1e-9 * np.eye(6), np.einsum("nki,nk->ni", X, z)[..., None]); cnt = on.sum(1)
        out[a:a + 1000] = np.where(cnt >= 9, np.sqrt((((X @ c)[..., 0] - z) ** 2).sum(1) / np.maximum(cnt, 1)) * r * 1000, 0)
    return out


def mend(Z, T, E, near, limit, rounds=5, spread=.007, net=None):
    """near の中で、limit mm より細かく荒れた所を自分で見つけて、そこだけならす。面どうしが向かい合う折れ目の奥は残す"""
    from ..core.geom import Tree
    from scipy.spatial import cKDTree
    last = None      # 2回目からは、前に荒れていた所のまわりだけを測り直す
    for _ in range(rounds):
        F = np.cross(Z[T[:, 1]] - Z[T[:, 0]], Z[T[:, 2]] - Z[T[:, 0]]); n = np.zeros_like(Z)
        if Z.dtype == float: n = _gather(T.T, F, len(Z))
        else: [np.add.at(n, T[:, k], F) for k in range(3)]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
        j = np.flatnonzero(near & (True if last is None else np.isfinite(last)))
        if len(j) < 4: break
        z = Z[j, 2]
        local = T[_band(Z, T, z.min() - .0615, z.max() + .0615)]
        j = j[~(Tree(Z, local).ray(Z[j] + n[j] * .0015, n[j] + 0., .06)[0] < .06)]
        h = rough(Z, n, j); bad = j[h > limit]
        if len(bad) < 4: break
        C, far = Z[bad], max(.02, 2.5 * spread); k = np.flatnonzero(((Z > C.min(0) - far - 1e-6) & (Z < C.max(0) + far + 1e-6)).all(1)); last = np.full(len(Z), np.inf); last[k] = cKDTree(C).query(Z[k], distance_upper_bound=far)[0]; w = np.exp(-(last / spread) ** 2); Z = ease(Z, w, 90, E, .55, -.556, net)
    return Z


def _mesh(b):
    """crease が使う物のうち、腕の角度によらない物（同じ場所の点をまとめた面・辺・重み）。fold の中で1度だけ作り、2つの角度で使い回す（fold を抜けたら捨てる）"""
    from types import SimpleNamespace
    from scipy.sparse import coo_matrix, diags
    p = b.face; n = len(p.V); g = p.weld if p.weld is not None else np.arange(n); T = p.T; m = g.max() + 1; cnt = np.bincount(g, minlength=m); G = g[T]
    R0 = np.stack([np.bincount(g, p.V[:, k], m) for k in range(3)], 1) / cnt[:, None]
    F = np.cross(p.V[T[:, 1]] - p.V[T[:, 0]], p.V[T[:, 2]] - p.V[T[:, 0]]); N = _gather(G.T, F, m); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)      # 休止の面の向き（前か後ろかを見分ける）
    E = _edges(G, m); deg = np.maximum(np.bincount(E.ravel(), minlength=m), 1); wt = 1 / np.maximum(np.linalg.norm(R0[E[:, 0]] - R0[E[:, 1]], axis=1), 1e-4); Lp = coo_matrix((np.r_[wt, wt], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); Lp = diags(np.asarray(Lp.sum(1)).ravel()) - Lp
    aw = {sd: np.bincount(g, np.clip(sum((w for k, w in p.W.items() if k.startswith(("UpperArm", "Forearm")) and k.endswith("." + sd)), np.zeros(n)), 0, 1), m) / cnt for sd in "LR"}
    # shut で使う、胴の面・腕の点・腕の中の辺（腕の点だけの通し番号）。
    sides = {}
    for sd in "LR":
        arm = aw[sd]; free = np.flatnonzero(arm >= .12); at = np.full(m, -1); at[free] = np.arange(len(free)); e = at[E]
        sides[sd] = arm[G].mean(1) < .3, arm > .3, free, at, e[(e >= 0).all(1)].T, deg[free]
    thick = sides["L"][1] | sides["R"][1]
    return SimpleNamespace(g=g, m=m, cnt=cnt, G=G, N=N, E=E, net=_net(E, m), wm=wt.mean(), Lp=Lp, aw=aw, sides=sides, arm_face=thick[G].any(1), pin=None)


def crease(b, to, arms=70., gap=0., front=(11., 25.), trim=0., lat=0., calm=0, rear=0., soften=(), only=None, mended=(), mesh=None, posed=None):
    """腕を arms 度まで下ろした姿勢で、わきを解く → 休止の体への差 (点,3)。腕を下ろすと、関節より下の肩の前後の面が折りたたまれて、わきの上に溝ができる。その折れた面を広げ直して、腕から胴へ一続きの面にする（腕を下ろしたときだけ効く補正）。mesh は _mesh(b)、posed は stand(b.rig, arms)（fold が使い回すために渡す。省略できる）"""
    from ..core.geom import Tree
    from ..see import stand
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.spatial import cKDTree
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu
    p, r = b.face, b.rig; D, P, _ = stand(r, arms) if posed is None else posed; n = len(p.V); V = np.zeros((n, 3)); T = p.T
    M_ = _mesh(b) if mesh is None else mesh; g, m, cnt, G, N, E, net, Lp, aw = M_.g, M_.m, M_.cnt, M_.G, M_.N, M_.E, M_.net, M_.Lp, M_.aw
    for k, w in p.W.items(): i = r.i[k]; q = np.flatnonzero(w > 0); V[q] += w[q, None] * ((p.V[q] - r.H[i]) @ D[i, 0].T + P[i, 0])
    Q0 = np.stack([np.bincount(g, V[:, k], m) for k in range(3)], 1) / cnt[:, None]; first = Q0.copy()
    axis = {}      # 上腕の骨の向き
    for sd in "LR": i = r.i[f"UpperArm.{sd}"]; e = D[i, 0] @ (r.H[r.i[f"Forearm.{sd}"]] - r.H[i]); axis[sd] = e / np.linalg.norm(e)
    if trim: root = {sd: ramp(aw[sd], .12, .45) for sd in "LR"}; soft_ = {sd: ramp(aw[sd], .1, .4) for sd in "LR"}
    def slim(Q):
        """腕の付け根の肉が、腕の円柱より前へはみ出した分を引っ込める"""
        if not trim: return Q
        Q = Q.copy()
        for sd in "LR":
            i = r.i[f"UpperArm.{sd}"]; e = axis[sd]; fw = np.array([1., 0, 0]); fw = fw - e * e[0]; fw /= np.linalg.norm(fw); X = Q - P[i, 0]; w = X @ fw; over = np.maximum(w - trim, 0); Q -= (over * .92 * root[sd] * ramp(X @ e, -.03, .03))[:, None] * fw
        return Q

    def spread(Q):
        """腕を下ろすと、背中の外側（広背筋）が腕に押されて外へ張り出す"""
        if not lat: return Q
        Q = Q.copy()
        for sd, sg in (("L", 1.), ("R", -1.)): y, z, x0 = Q[:, 1] * sg, Q[:, 2], P[r.i[f"UpperArm.{sd}"], 0, 0]; Q[:, 1] += sg * lat * (1 - ramp(aw[sd], .1, .5)) * ramp(y, .055, .1) * ramp(z, to - .044, to - .004) * (1 - ramp(z, to + .005, to + .05)) * ramp(x0 - Q[:, 0], -.03, .02)
        return Q

    def melt(Q, n=30):
        """引っ込めた肉の角を、縮ませずにならす"""
        if not trim: return Q
        for sd in "LR":
            X = Q - P[r.i[f"UpperArm.{sd}"], 0]; t = X @ axis[sd]
            Q = ease(Q, soft_[sd] * ramp(t, -.04, .0) * (1 - ramp(t, .10, .16)) * ramp(X[:, 0], -.01, .02), n, E, .5, -.51, net)
        return Q

    def shut(Q, *steps):
        """わきの下で腕と胴の間を閉じる。steps は (z0, z1, back) を順に。横向きの光線は同じ高さの面にしか当たらない。
        横方向しか動かさないので、高さで選ぶ物（面の帯・候補の点）は、steps と左右を通して1度だけ選ぶ。法線は左右の処理を始める前にそろえる。"""
        Q = Q.copy(); band = _band(Q, G, to - .09, to + .03); high = (Q[:, 2] > to - .09) & (Q[:, 2] < to + .03)
        cols = G[band & M_.arm_face].T; a, b, c = cols      # 法線を使うのは腕の点だけ。その点に付く面は全部入る
        side = {}
        for sd in "LR": near = M_.sides[sd][0] & band; side[sd] = np.flatnonzero(M_.sides[sd][1] & high), G[near]
        for z0, z1, back in steps:
            Np = _gather(cols, np.cross(Q[b] - Q[a], Q[c] - Q[a]), m)
            for sd, sg in (("L", 1.), ("R", -1.)):
                i, wall = side[sd]
                if not len(i) or not len(wall): continue
                face = Np[i]; face = (face / np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-15))[:, 1]
                k = face * sg < 0; i, face = i[k], face[k]
                if not len(i): continue
                t = Tree(Q, wall).ray(Q[i] + [0, sg * .001, 0], [0., -sg, 0.], .05)[0]
                near = np.isfinite(t) & (t < .05); i, t, face = i[near], t[near], face[near]
                x0 = P[r.i[f"UpperArm.{sd}"], 0, 0]; fr = ramp(Q[i, 0], x0 - .005, x0 + .02)
                _, _, free, at, (u, v), deg = M_.sides[sd]; f = len(free); d = np.zeros(f)
                d[at[i]] = np.clip(t - .001 + front[0] / 1000 * fr, 0, back + front[1] / 1000 * fr) * (1 if back else fr) * ramp(Q[i, 2], z0, z1) * np.clip(-face * sg * 1.5, 0, 1)
                # 腕の外の点は動かず、寄与は常に0。平均の分母には、そこへの辺も含める。
                if d.any():
                    for _ in range(6): d += .5 * ((np.bincount(u, d[v], f) + np.bincount(v, d[u], f)) / deg - d)
                move = np.zeros(m); move[free] = d; Q[:, 1] -= sg * move
        return Q
    Q0 = shut(melt(slim(spread(Q0))), (to - .06, to - .012, .012))
    V = V + (Q0 - first)[g]
    top = max(P[r.i[f"UpperArm.{sd}"], 0, 2] for sd in "LR") + .05
    full = Tree(V, T[_band(V, T, to - .06, top)])
    Z = Q0.copy()
    for sd, sg in (("L", 1.), ("R", -1.)):
        j = P[r.i[f"UpperArm.{sd}"], 0]; jy = abs(j[1]); y, z = Q0[:, 1] * sg, Q0[:, 2]
        core = ramp(z, to - .05, to + .012) * (1 - ramp(z, j[2] - .012, j[2] + .03)) * ramp(y, .062, .086) * (1 - ramp(y, jy + .004, jy + .042)); i = np.flatnonzero(core > 1e-3)
        if not len(i): continue
        c = 40 * M_.wm * (1 - core[i]) ** 3 / np.maximum(core[i], .02) + 1e-3 * M_.wm; row = Lp[i]; lu = splu((row[:, i] + diags(c)).tocsc()); rest_ = np.ones(m, bool); rest_[i] = False; rest_ = np.flatnonzero(rest_); rhs = c[:, None] * Q0[i] - row[:, rest_] @ Q0[rest_]; H = np.stack([lu.solve(rhs[:, k]) for k in range(3)], 1)
        ys, zs = np.arange(.045, jy + .08, .003), np.arange(to - .06, j[2] + .05, .003); Yg, Zg = np.meshgrid(ys, zs); far = (ys[:, None] - ys[None]) ** 2; ball = [far / (2 * (.012 + .14 * k)) for k in ramp(zs, to - .035, to + .03)]      # 玉の形（高さごと。前後で同じ）
        for side in (1., -1.):      # 外から見える面の奥行きを、玉を転がした形で折れ目だけ埋めて、広げ直した点を載せる
            h = full.ray(np.stack([np.full(Yg.size, side * .5), Yg.ravel() * sg, Zg.ravel()], 1), np.tile([-side, 0., 0.], (Yg.size, 1)) + 0., 1.)[0].reshape(Yg.shape); hit = h < 1.; X = np.where(hit, .5 - h, 0.); S_ = X.copy()
            for a in range(len(zs)):
                go = np.flatnonzero(hit[a])
                if len(go) < 3: continue
                e = ball[a]; S_[a, go] = ((X[a, go][None] - e[:, go]).max(1)[None] + e[go]).min(1)
            k_ = gaussian_filter(hit.astype(float), 2.); S_ = gaussian_filter(np.where(hit, S_, 0.), 2.) / np.maximum(k_, 1e-3); at = [(H[:, 2] - zs[0]) / .003, (H[:, 1] * sg - ys[0]) / .003]; x = map_coordinates(S_, at, order=1, mode="nearest") * side; a = np.clip(N[i, 0] * side * 2.2 - .25, 0, 1) * core[i] * (map_coordinates(k_, at, order=1, mode="nearest") > .9); H[:, 0] += a * (x - H[:, 0])
        Z[i] = H; soft = np.zeros(m); soft[i] = core[i]; soft = soft[:, None]
        Z = ease(Z, soft, 16, E, .5, -.52, net)
    Z = shut(Z, *[(to - .03, to - .015, 0.)] * 2, *([(to - .04, to - .01, gap)] if gap else []))
    # 前と後ろのわきに残る、つまんだようなしわをならす（面を一続きに伸ばすだけのならし）
    x0 = P[r.i["UpperArm.L"], 0, 0]; jy = abs(P[r.i["UpperArm.L"], 0, 1]); w_ = (ramp(Z[:, 2], to - .028, to - .008) * (1 - ramp(Z[:, 2], to + .012, to + .04)) * np.maximum(ramp(Z[:, 0], x0 + .015, x0 + .04), .6 * ramp(-Z[:, 0], -x0 + .02, -x0 + .045)) * ramp(np.abs(Z[:, 1]), jy - .045, jy - .02) * (1 - ramp(np.abs(Z[:, 1]), jy + .005, jy + .03)))[:, None]
    Z = ease(Z, w_, 24, E, .5, .5, net)
    Z = melt(slim(Z), 16)
    if calm:      # わきの折れ目のすぐそばは残し、その上の広い面だけをならす
        low = Z[:, 2] + rear * ramp(P[r.i["UpperArm.L"], 0, 0] - Z[:, 0], .0, .025); w_ = (ramp(low, to + .012, to + .035) * (1 - ramp(Z[:, 2], to + .125, to + .155)) * (1 - ramp(np.abs(Z[:, 1]), jy - .015, jy + .075)))[:, None]
        Z = ease(Z, w_, 2 * int(calm), E, .55, -.556, net)
    if soften:      # 指した所のまわりだけ
        rest_ = np.zeros((m, 3)); rest_[g] = V * [1, 0, 1] + np.abs(V) * [0, 1, 0]
        if M_.pin is None: M_.pin = cKDTree(p.V)
        pin = M_.pin; back_ = V * [1, 0, 1] + np.abs(V) * [0, 1, 0]      # at は T字の体の点。その点が腕を下ろした後に行く所を中心にする
        for q in [dict(q, at=back_[pin.query(np.reshape(q["at"], (-1, 3)) / 100.)[1]] * 100) for q in soften]:
            w_ = np.exp(-np.minimum([np.linalg.norm(rest_ - np.asarray(c, float) / 100, axis=1) for c in np.reshape(q["at"], (-1, 3))], 9.).min(0) ** 2 / (q["r"] / 1000) ** 2)[:, None]
            if q.get("fair"):      # at を線でつなぎ、そこから r mm 以内を、この姿勢でまわりの面へなめらかにつながる面へ張り直す
                c = np.reshape(q["at"], (-1, 3)) / 100; c = np.concatenate([np.linspace(u, v, 12) for u, v in zip(c[:-1], c[1:])]) if len(c) > 1 else c; e = cKDTree(c).query(rest_)[0] / (q["r"] / 1000); Z = fair(Z, np.flatnonzero(e < 1), E); w_ = np.clip((1.25 - e) * 4, 0, 1)[:, None]
            Z = ease(Z, w_, 2 * int(q.get("smooth", 60)), E, .5, .5, net) if q.get("flat") else ease(Z, w_, 2 * int(q.get("smooth", 60)), E, .55, -.556, net)      # flat：広い出っ張り・くぼみを、まわりの面へ平らにつなぐ
    if mended: Z = mend(Z, G, E, (np.abs(np.abs(Z[:, 1]) - jy) < .075) & (np.abs(Z[:, 2] - to) < .07) & (Z[:, 0] < P[r.i["UpperArm.L"], 0, 0] + .03 if only == "back" else Z[:, 0] > P[r.i["UpperArm.L"], 0, 0] - .03 if only == "front" else True), mended[0], int(mended[2]), mended[1] / 1000, net)
    off = (Z - first)[g]; q = np.flatnonzero(np.abs(off).max(1) > 1e-5); rest = np.zeros((n, 3)); A = np.zeros((len(q), 3, 3))
    for k, w in p.W.items(): w = w[q]; i = np.flatnonzero(w > 0); A[i] += w[i, None, None] * D[r.i[k], 0]      # 休止へ戻す行列は、動いた点の分だけ作る
    rest[q] = np.linalg.solve(A, off[q][..., None])[..., 0]
    return rest, (V[:, 1:2] > 0)


def fold(b, to, only=None, **k):
    """わきの補正を、立ち姿（70度）と少し開いた腕（50度）の2つで解いて、どちらの姿勢でもちょうど効くように、40度と78度の補正へ分ける"""
    from . import drive
    from ..see import stand
    p, r = b.face, b.rig; at = (70., 50.); mesh = _mesh(b); posed = [stand(r, a) for a in at]; R = [crease(b, to, a, only=only, mesh=mesh, posed=x, **k) for a, x in zip(at, posed)]
    M = np.array([[float(np.ravel(w.get(f"Pose.arm_down{d}.L", 0.))[0]) for d in (78, 40)] for w in (drive(r, x[0]) for x in posed)]); C = np.linalg.inv(M)
    h = ramp(r.H[r.i["UpperArm.L"]][0] - p.V[:, 0], -.018, .018)[:, None]; half = None if only is None else h if only == "back" else 1 - h      # 前か後ろだけ（境は肩の関節の真下＝腕と胴に隠れる所）：もう一方は、前に掛けた fold のまま残す
    for sd in "LR":
        x = [q * (left if sd == "L" else ~left) for q, left in R]
        for d, c in zip((78, 40), C): n = f"Pose.arm_down{d}.{sd}"; new = c[0] * x[0] + c[1] * x[1]; p.keys[n] = new if half is None else p.keys[n] * (1 - half) + new * half


def even(b, names, smooth=12):
    """名前が names のどれかで始まる曲げの補正の、動く量をならす。粗い網目で作った補正を細かくした網目へ引き継ぐと、曲げたとき元の網目の角が細かいでこぼこに見える"""
    p = b.face; g = p.weld if p.weld is not None else np.arange(len(p.V)); m = g.max() + 1; cnt = np.maximum(np.bincount(g, minlength=m), 1)[:, None]; T = g[p.T]; E = _edges(T, m); L = [k for k in p.keys if k.startswith(tuple("Pose." + n for n in names))]
    if not L: raise ValueError(f"even: {'・'.join(names)} で始まる曲げの補正がありません")
    net = _net(E, m)
    for k in L:
        x = p.keys[k]; d = np.stack([np.bincount(g, x[:, c], m) for c in range(3)], 1) / cnt; hot = np.abs(d).max(1) > 1e-7; hot[E[hot[E].any(1)].ravel()] = True; p.keys[k] = ease(d, hot.astype(float), 2 * int(smooth), E, .5, -.51, net)[g]


def blend(b, z, smooth=30):
    """高さ z[0]〜z[1] cm の帯（腕と手を除く）を、上下の面へなめらかにつながる面に張り直す。骨盤とももの付け根のように、別々に太さを決めた2つの部位の間に残る、くびれ・棚を消す"""
    p = b.face; lo, hi = z[0] / 100, z[1] / 100; g = p.weld if p.weld is not None else np.arange(len(p.V)); m = g.max() + 1; cnt = np.bincount(g, minlength=m)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(X.shape[1])], 1) / cnt; T = g[p.T]; E = _edges(T, m)
    Q = mean(p.V); arm = mean(np.clip(sum((w for k, w in p.W.items() if k.startswith(("UpperArm", "Forearm", "Hand"))), np.zeros(len(p.V))), 0, 1)[:, None])[:, 0] > .02; hot = np.flatnonzero((Q[:, 2] > lo) & (Q[:, 2] < hi) & ~arm); w = ramp(Q[:, 2], lo - .015, lo + .01) * (1 - ramp(Q[:, 2], hi - .01, hi + .015)) * ~arm
    p.V = p.V + (ease(fair(Q, hot, E), w, 2 * int(smooth), E, .55, -.556) - Q)[g]


def poses(b, src):
    """曲げたときの補正（ひじ・ひざ・股・手首・指など）を、同じ体の素体 src から受け取る。頭だけを替えた素体は、この補正を持たないことがある。同じ位置の点へそのまま写し、首のように形の変わった所は近くの点から混ぜ、頭へ向けて 0 にする。すでにある補正は変えない"""
    from ..core.base import Base
    from scipy.spatial import cKDTree
    p, q = b.face, Base(src).face; d, i = cKDTree(q.V).query(p.V); hit = d < 1e-4; body = p.V[:, 2] < b.rig.H[b.rig.i["UpperArm.L"]][2] - .05
    if hit[body].mean() < .98: raise ValueError(f"poses: 素体 {src} と体の形が違います（同じ位置の点が {hit[body].mean():.0%}）")
    dn, j = cKDTree(q.V).query(p.V, 6); w = 1 / (dn + 1e-3) ** 2; w[hit] = 0; w[hit, 0] = 1; w /= w.sum(1, keepdims=True); w *= (1 - ramp(d, .008, .024))[:, None]      # 形の変わった所（首）は近くの点を混ぜ、離れた頭へ向けて 0 へ
    for n, k in q.keys.items():
        if n.startswith("Pose.") and n not in p.keys:
            m = np.abs(k).max(1) > 1e-9; c = np.flatnonzero(m[j].any(1)); x = np.zeros_like(p.V); x[c] = np.einsum("nk,nkd->nd", w[c], k[j[c]]); p.keys[n] = x


def solve_poses(b, folder):
    """曲げの補正を、今の体の形・骨・重みで解き直す。作品の body.json の寸法で元の素体を組み、同じ場所の点を対応させて、今の形へ置き換えてから解く"""
    from scipy.spatial import cKDTree
    from ..core.base import Base
    from . import fix, shape
    from .rig import bones, weights, BodyRig
    f = Path(folder) / "body.json"
    if not f.is_file(): raise ValueError(f"poses.solve: {f} がありません（素体を作った寸法が必要です）")
    q = {k: v for k, v in json.loads(f.read_text("utf8")).items() if k != "name"}; q["flow"] = q.get("flow", 1); sh = shape.build(shape.dims("standard", **q)); p, old = b.face, Base(b.info["name"]).face
    if len(old.V) != len(p.V): raise ValueError("poses.solve: 面を割る（split・refine）前に書いてください")
    V0, V = old.V.astype(float), p.V.astype(float); d, i = cKDTree(V0).query(sh.V); hit = d < 1e-4; body = sh.V[:, 2] < b.rig.H[b.rig.i["UpperArm.L"]][2] - .05
    if hit[body].mean() < .98: raise ValueError(f"poses.solve: 素体と body.json の寸法が合いません（同じ位置の点が {hit[body].mean():.0%}）")
    dn, j = cKDTree(V0).query(sh.V, 6); w = 1 / (dn + 1e-3) ** 2; w[hit] = 0; w[hit, 0] = 1; w /= w.sum(1, keepdims=True); mix = lambda X: np.einsum("nk,nk...->n...", w, X[j]); W0 = weights(sh, BodyRig(bones(sh))); names = b.rig.names; own = BodyRig(bones(sh)).names; W = np.stack([mix(p.W[n]) if n in p.W else np.zeros(len(sh.V)) for n in names], 1); lost = W.sum(1) < .5; W[lost] = 0
    for k, n in enumerate(own):
        if n in names: W[lost, names.index(n)] = W0[lost, k]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9); sh.V = sh.V + mix(V - V0); m = sh.N.mirror; sh.V = (sh.V + sh.V[m] * [1, -1, 1]) / 2; K = fix.build(sh, b.rig, W); back, at = cKDTree(np.asarray(sh.V)).query(V); near = back < 2e-3; n0 = 0
    for n, x in K.items(): y = np.zeros_like(V); y[near] = x[at[near]]; p.keys[fix.PREFIX + n] = y; n0 += 1
    return n0


LIFT = {"up": ("UpperArm", (1., 0, 0), ("arm_up45", "arm_up100"), (50., 90.)), "fwd": ("UpperArm", (0, 0, -1.), ("arm_fwd45", "arm_fwd95"), (50., 90.)), "hip": ("UpperLeg", (0, -1., 0), ("hip_fwd45", "hip_fwd90", "hip_fwd130"), (45., 90., 130.))}      # 姿勢: (動かす骨, 軸（左）, 足し込む補正, 解く角度)


def lifted(b, at, r=55, smooth=40, arms=None, pose="up"):
    """腕を上げた（pose "fwd" なら前へ出した）姿勢で、わきの前・下・後ろを一続きの面に張り直す → Pose.arm_up45・100（arm_fwd45・95）に足す。その向きへ動かしたときだけ効く補正。
    pose "hip" は脚を前へ上げた姿勢 → Pose.hip_fwd45・90・130。お尻の付け根の線は、脚を上げると伸びて消える。その縁が残るときに、付け根の線に沿って書く。
    at は T字の体の点 [前後, 左右, 高さ] cm を、前のわき → 底 → 後ろのわきの順に。その線から r mm 以内を、まわりの面へなめらかにつながる面にする"""
    from . import drive
    from .rig import rot
    from scipy.spatial import cKDTree
    if pose not in LIFT: raise ValueError("raised.pose は up（腕を上）・fwd（腕を前）・hip（脚を前へ上げる）のどれかです")
    bone, ax, names, degs = LIFT[pose]; ax = np.array(ax, float); names = tuple("Pose." + n for n in names); arms = tuple(arms or degs)
    if len(arms) != len(names): raise ValueError(f"raised.arms は {len(names)} つの角度が必要です")
    p, rg = b.face, b.rig; g = p.weld if p.weld is not None else np.arange(len(p.V)); m = g.max() + 1; T = g[p.T]; E = _edges(T, m); net = _net(E, m); cnt = np.bincount(g, minlength=m)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(3)], 1) / cnt
    A = np.asarray(at, float) / 100; C = np.concatenate([np.linspace(u, v, 12) for u, v in zip(A[:-1], A[1:])]); R0 = mean(p.V); n = len(p.V); out, wt = {}, []
    for a, sd in [(a, sd) for a in arms for sd in ("LR" if bone == "UpperLeg" else ("B",))]:      # 腕は左右いっしょに、脚は片方ずつ（両脚を上げたときの当たりは別の補正が受ける）
        e = np.min([cKDTree(C * [1, k, 1]).query(R0)[0] for k in ((1, -1) if sd == "B" else (1,) if sd == "L" else (-1,))], 0) / (r / 1000); D, P = rg.fk({f"{bone}.{q}": rot(ax * ([1, 1, 1] if q == "L" else [-1, 1, -1]), a)[None] for q in ("LR" if sd == "B" else sd)}, np.zeros((1, 3))); w = {k: float(np.ravel(v)[0]) for k, v in drive(rg, D).items()}; V0 = p.V + sum((p.keys[k] * v for k, v in w.items() if k in p.keys), np.zeros_like(p.V)); M = np.zeros((n, 3, 3)); V = np.zeros((n, 3))
        for k, x in p.W.items(): i = rg.i[k]; q = np.flatnonzero(x > 0); M[q] += x[q, None, None] * D[i, 0]; V[q] += x[q, None] * ((V0[q] - rg.H[i]) @ D[i, 0].T + P[i, 0])
        Q = mean(V); Z = ease(fair(Q, np.flatnonzero(e < 1), E), np.clip((1.3 - e) * 3, 0, 1), 2 * int(smooth), E, .55, -.556, net); off = (Z - Q)[g]; q = np.flatnonzero(np.abs(off).max(1) > 1e-6); x = np.zeros((n, 3)); x[q] = np.linalg.solve(M[q], off[q][..., None])[..., 0]; out.setdefault(sd, []).append(x)
        if sd != "R": wt.append([w.get(f"{d}.L", 0.) for d in names])
    K = np.linalg.inv(np.array(wt)); left = p.V[:, 1:2] > 0
    for sd in "LR":
        for j, d in enumerate(names): k = f"{d}.{sd}"; x = sum(K[j][i] * q for i, q in enumerate(out["B" if "B" in out else sd])); p.keys[k] = p.keys.get(k, 0) + (x * (left if sd == "L" else ~left) if "B" in out else x)


def feet(b, deg):
    B = b.rig.b; a = np.radians(deg); T = {}
    for sd, sg in (("L", 1), ("R", -1)): T[sd] = np.asarray(B[f"Foot.{sd}"]["head"], float), np.array([[np.cos(a), sg * np.sin(a), 0], [-sg * np.sin(a), np.cos(a), 0], [0, 0, 1]])
    def fn(P, part, rest):
        P = P.copy()
        for sd, (o, R) in T.items():
            w = np.clip(sum((x for n, x in part.W.items() if n in (f"Foot.{sd}", f"Toes.{sd}")), np.zeros(len(P))), 0, 1)[:, None]
            if w.any(): P += w * ((P - o) @ R.T + o - P)
        return P
    b.warp(fn)
    for sd, (o, R) in T.items():
        for n, e in ((f"Foot.{sd}", "tail"), (f"Toes.{sd}", "head"), (f"Toes.{sd}", "tail")): B[n][e] = (R @ (np.asarray(B[n][e], float) - o) + o).tolist()
    b.rig.refresh()


def relax(p, times):
    if not times: return
    g = p.weld if p.weld is not None else np.arange(len(p.V)); n = g.max() + 1; T = g[p.T]; E, c = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True); u = np.ones(n); hold = sum((x for k, x in p.W.items() if k.startswith(("Head", "Hand", "Foot", "Toes", "Jaw", "Eye"))), np.zeros(len(p.V))); np.minimum.at(u, g, np.clip(1 - 2.5 * hold, 0, 1)); u[E[c == 1].ravel()] = 0; Q = np.zeros((n, 3)); np.add.at(Q, g, p.V); Q /= np.bincount(g)[:, None]; Z = Q.copy(); L = 1 / np.maximum(np.linalg.norm(Q[E[:, 0]] - Q[E[:, 1]], axis=1), 1e-5); m = np.bincount(E.ravel(), np.repeat(L, 2), n)[:, None]
    for i in range(2 * times): A = np.zeros((n, 3)); np.add.at(A, E[:, 0], Z[E[:, 1]] * L[:, None]); np.add.at(A, E[:, 1], Z[E[:, 0]] * L[:, None]); Z += u[:, None] * (.5 if i % 2 == 0 else -.51) * (A / np.maximum(m, 1e-9) - Z)
    p.V = p.V + (Z - Q)[g]


def strokes(b, L):
    from ..core.geom import Tree
    from scipy.spatial import cKDTree
    p = b.face; g = p.weld if p.weld is not None else np.arange(len(p.V)); hand = np.clip(sum((x for n, x in p.W.items() if n.startswith("Hand")), np.zeros(len(p.V))), 0, 1)
    from .anatomy import place
    L = [dict(q, path=place(b, q["path"], q.get("on"))) for q in L]      # 骨の名前 → 位置（筆を当てる前の体で決める）
    faces = g[p.T]; Eg = net = None      # 面のつながりは筆の間で変わらないので、ならす筆の辺は最初の1度だけ作る
    for q in L:
        V, T = p.V, p.T; F = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = _gather(faces.T, F, g.max() + 1)[g]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15); A = np.asarray(q["path"], float) / 100; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))] if len(A) > 1 else np.zeros(1); m = max(1, int(t[-1] / .003)); u = np.linspace(0, t[-1], m + 1) if len(A) > 1 else t; C = np.stack([np.interp(u, t, A[:, k]) for k in range(A.shape[1])], 1) if len(A) > 1 else A; K = np.exp(-(np.arange(-6, 7) / 3.) ** 2 / 2)
        if len(C) > 13: C = np.stack([np.convolve(np.pad(C[:, k], 6, "edge"), K / K.sum(), "valid") for k in range(C.shape[1])], 1)      # 折れ線の角を丸める
        if q.get("on") == "top": h0 = q.get("from", 240) / 100; o = np.c_[C[:, 1], C[:, 0], np.full(len(C), h0)]; d = Tree(V, T).ray(o, np.tile([0., 0., -1.], (len(C), 1)) + 0., h0)[0]; ok = np.isfinite(d) & (d < h0); C = np.c_[o[:, :2], h0 - d][ok]; u = u[ok]; gap = np.interp(u, t, np.asarray(q["to"], float) / 100) - C[:, 2] if "to" in q else None
        elif "on" in q:
            sg = 1. if q["on"] == "front" else -1.; o = np.c_[np.full(len(C), sg * .6), C]; d = Tree(V, T).ray(o, np.tile([-sg, 0., 0.], (len(C), 1)) + 0., 1.2)[0]; ok = np.isfinite(d) & (d < 1.2); C = np.c_[sg * (.6 - d), C][ok]; u = u[ok]; gap = (np.interp(u, t, np.asarray(q["to"], float) / 100) - C[:, 0]) * sg if "to" in q else None
        if not len(C): raise ValueError(f"strokes {q.get('name', '')}: 線の下に体がありません")
        # 端は傾き 0 で消す（急に立ち上がると、幅の広い筆の端に横一線の折れが出る）
        force = np.ones(len(C)) if q.get("ends", 1) == 0 or len(C) < 3 else ramp(np.minimum(u - u[0], u[-1] - u), 0., max(.36 * (u[-1] - u[0]), 1e-6)); D = np.zeros(len(V))
        for side in ((1, -1) if q.get("mirror", True) and np.abs(C[:, 1]).max() > .002 else (1,)):
            S_ = C * [1, side, 1]; tree = cKDTree(S_); e, j = tree.query(V); f = N[cKDTree(V).query(S_)[1]]; amt = None if "to" not in q else np.where(V[:, 1] * side >= 0, gap[j], 0) if len(np.unique(np.sign(C[:, 1]))) == 1 else gap[j]; w = np.clip(1 - (e / (q["r"] / 1000 * 1.7)) ** 2, 0, 1) ** 2 * (1 if amt is not None and q["on"] == "top" else np.clip((N * f[j]).sum(1) * 1.6 - .1, 0, 1)) * (.15 + .85 * force[j] if len(C) > 2 else 1); 
            if "step" in q:      # 段：線の外側（path の向きに見て左の側。下へ引いた線なら体の外側）を、線の所でいちばん高く、離れるほど元へ
                S2 = S_ * [1, side, 1]; ta = np.gradient(S2[:, 1:], axis=0); ta /= np.maximum(np.linalg.norm(ta, axis=1, keepdims=True), 1e-9); pe = np.stack([-ta[:, 1], ta[:, 0]], 1); sd = ((V * [1, side, 1] - S2[j])[:, 1:] * pe[j]).sum(1); w = ramp(sd, -q["step"] / 2000, q["step"] / 2000) * np.clip(1 - (np.maximum(e, 0) / (q["r"] / 1000)) ** 2, 0, 1) ** 1.5 * np.clip((N * f[j]).sum(1) * 1.6 - .1, 0, 1) * force[j]
            D = np.where(w > D, w, D) if amt is None else np.where(np.abs(w * amt) > np.abs(D), w * amt, D)
        if "smooth" in q:      # 盛らずに、線のまわりのでこぼこだけをならす
            m_ = g.max() + 1
            if Eg is None: Eg = _edges(faces, m_); net = _net(Eg, m_)
            ct = np.bincount(g, minlength=m_)[:, None]; G = lambda X: np.stack([np.bincount(g, X[:, k], m_) for k in range(X.shape[1])], 1) / ct; Q = G(V); Z = Q.copy(); w_ = np.clip(G(np.sqrt(np.abs(D))[:, None]) * 1.6, 0, 1)
            if q.get("fair"):      # 面の向きによらず、線から r mm 以内を全部張り直す
                e = np.min([cKDTree(C * [1, k, 1]).query(Q)[0] for k in ((1, -1) if q.get("mirror", True) else (1,))], 0) / (q["r"] / 1000); Z = fair(Z, np.flatnonzero(e < 1), Eg); w_ = np.clip((1.25 - e) * 4, 0, 1)[:, None]
            if q["smooth"]: Z = ease(Z, w_, 2 * int(q["smooth"]), Eg, .5, -.51, net)
            p.V = V + (Z - Q)[g]; continue
        n = N.copy(); near = np.flatnonzero(D != 0); e, j = cKDTree(V[near]).query(V[near], min(12, len(near))); k = N[near][j].mean(1); n[near] = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-9); X = n * (D * (1 - hand) * q["mm"] / 1000)[:, None] if "mm" in q else np.stack([0 * D, 0 * D, D] if q["on"] == "top" else [D * (1 if q["on"] == "front" else -1), 0 * D, 0 * D], 1); Z = np.zeros((g.max() + 1, 3)); np.add.at(Z, g, X); p.V = V + (Z / np.bincount(g)[:, None])[g]


def split(p, skip=("Head", "Hand"), bands=None):
    """部品 p の四角の面を、四角のまま4つに割る。重み・表情・色・UV は両端（面の中央は4隅）の平均。戻り値は割った面の数"""
    from ..modeling import pair_triangles, split_quads
    if p.quads is None or np.shape(p.quads)[-1] != 4: f, _ = pair_triangles(p.T, p.mat)
    else: f = np.asarray(p.quads, np.int64)
    w = sum((x for k, x in p.W.items() if k.startswith(tuple(skip))), np.zeros(len(p.V))); q = f[:, 3] >= 0; on = q & (w[f].max(1) < .5); z = p.V[f, 2].mean(1) * 100
    if bands is not None: on &= np.any([(z > a) & (z < c) for a, c in bands], 0)
    r = split_quads(p.V, f, on, p.weld)
    if r is None: return 0
    at = np.r_[0, np.cumsum(np.where(q, 2, 1))[:-1]]; mix = lambda x: None if x is None else r.blend @ np.asarray(x, float); N = mix(p.N)
    for k in ("uv", "col", "ink", "ridge", "Nk", "wind", "solid_xyz"): setattr(p, k, mix(getattr(p, k)))
    p.N = None if N is None else N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); p.mat = np.asarray(p.mat)[at][r.source]; p.W = {k: mix(x) for k, x in p.W.items()}; p.keys = {k: mix(x) for k, x in p.keys.items()}; p.V, p.T, p.quads, p.weld = r.vertices, r.triangles, r.faces, r.weld
    if hasattr(p, "faces"): p.faces = p.quads
    return int(on.sum())


def _spine(Q, mid, e):
    """まん中の列の点を、中央の線（まん中どうしを結ぶ辺）の上へ戻す関数。いちばん近い面へ戻すと、谷では左右どちらかの壁へ寄ってしまう"""
    s = e[mid[e].all(1) & (e[:, 0] < e[:, 1])]; A = Q[s[:, 0]] * [1, 0, 1]; D = Q[s[:, 1]] * [1, 0, 1] - A; L = np.maximum((D * D).sum(1), 1e-18)
    def on(P):
        if not len(s) or not len(P): return P
        u = np.clip(((P[:, None] - A) * D).sum(-1) / L, 0, 1); X = A + u[..., None] * D; k = ((X - P[:, None]) ** 2).sum(-1).argmin(1); return X[np.arange(len(P)), k]
    return on


def _bend(Q, T, reach=.012):
    """点ごとに、まわり reach m の面の向きが、その点の向きからいちばん離れる角度（度）。細かいがたつきでなく、折れ目・縁を拾う"""
    from scipy.spatial import cKDTree
    n = np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]]); N = np.zeros_like(Q); [np.add.at(N, T[:, k], n) for k in range(3)]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15); d, k = cKDTree(Q).query(Q, min(40, len(Q)), distance_upper_bound=reach); on = np.isfinite(d); c = np.where(on, (N[np.where(on, k, 0)] * N[:, None]).sum(-1), 1.); return np.degrees(np.arccos(np.clip(np.sort(c, 1)[:, :3].mean(1), -1, 1)))


def slide(b, z=None, times=30, hold=("Head", "Neck", "Hand", "Foot", "Toes", "Jaw", "Eye"), put=None, near=7., y=None, x=None, sharp=None):
    """y [内, 外]・x [後ろ, 前] cm で、横の位置と前後の範囲を限れる（左右とも）。sharp 度より強く折れた所（わきの折れ目など）は留める。書かないと、折れ目の点まで滑って形が痩せる。put (点の番号, 行き先) を書くと、その点を行き先へ置いて留め、まわり near cm だけをならす。四角が裏返った所は、留めた点も一緒にほどく。今の面の上で、点を隣の点の中ほどへ寄せていく。形はそのまま、四角の大きさがそろう。重みと補正の差は、移った先の面の値にする"""
    from ..core.geom import Tree
    from scipy.sparse import coo_matrix
    p = b.face; g = p.weld if p.weld is not None else np.arange(len(p.V)); m = g.max() + 1; first = np.unique(g, return_index=True)[1]; Q0 = p.V[first].astype(float); T = g[p.T]; tree = Tree(Q0, T); f = p.quads if p.quads is not None and np.shape(p.quads)[-1] == 4 else np.c_[p.T, np.full(len(p.T), -1)]; n = np.where(f[:, 3] >= 0, 4, 3)
    e = np.concatenate([np.stack([f[:, k], np.where(k + 1 < n, f[:, (k + 1) % 4], f[:, 0])], 1)[k < n] for k in range(4)]); e = np.unique(np.sort(g[e], 1), axis=0); e = np.r_[e, e[:, ::-1]]; A = coo_matrix((np.ones(len(e)), e.T), (m, m)).tocsr(); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    w = np.ones(m) if z is None else ramp(Q0[:, 2], z[0] / 100 - .02, z[0] / 100 + .01) * (1 - ramp(Q0[:, 2], z[1] / 100 - .01, z[1] / 100 + .02)); w *= np.clip(1 - 2.5 * sum((x for k, x in p.W.items() if k.startswith(tuple(hold))), np.zeros(len(p.V)))[first], 0, 1); c, k = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True); w[c[k == 1].ravel()] = 0
    if y is not None: a = np.abs(Q0[:, 1]) * 100; w *= ramp(a, y[0] - 1, y[0] + 1) * (1 - ramp(a, y[1] - 1, y[1] + 1))
    if x is not None: a = Q0[:, 0] * 100; w *= ramp(a, x[0] - 1.5, x[0] + 1.5) * (1 - ramp(a, x[1] - 1, x[1] + 1))
    if sharp is not None: w *= 1 - ramp(_bend(Q0, T), sharp * .7, sharp)
    mid = np.abs(Q0[:, 1]) < 1e-5; P = Q0.copy(); fixed = np.zeros(0, int); spine = _spine(Q0, mid, e)
    def back(q, k):      # 今の面の上へ戻す。まん中の列は、中央の線の上だけを動く
        q = tree.near(q)[0]; m_ = mid[k]; q[m_] = spine(q[m_] * [1, 0, 1]); return q
    if put is not None:
        from scipy.spatial import cKDTree
        fixed, to = np.asarray(put[0], int), np.asarray(put[1], float); to[mid[fixed], 1] = 0; P[fixed] = to; w *= np.clip(1.4 * (1 - cKDTree(np.concatenate([to, Q0[fixed]])).query(Q0)[0] * 100 / near), 0, 1) * np.clip((Q0[:, 0] - to[:, 0].min() + .045) / .03, 0, 1); w[fixed] = 0      # 輪より後ろ（わきの折れ目・背中）へは広げない
    on = np.flatnonzero(w > .01); M = A[on]
    for _ in range(times): q = P[on] + (.6 * w[on])[:, None] * ((M @ P) / deg[on, None] - P[on]); q[mid[on], 1] = 0; P[on] = back(q, on)
    if not times: return
    if len(fixed):
        on = np.union1d(on, fixed); from ..modeling.subdivide import pair_triangles
        F = g[pair_triangles(p.T)[0]]; F = F[pair_triangles(p.T)[0][:, 3] >= 0]; F = F[np.isin(F, fixed).any(1) | np.isin(F, on).all(1)]
        for _ in range(8):
            x = np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 1]]); bad = (x * tree.normal(tree.near(P[F].mean(1))[1])).sum(1) <= 1e-9
            if not bad.any(): break
            q = np.unique(P[F[bad]].reshape(-1, 3).round(5), axis=0); q = np.concatenate([q, q * [1, -1, 1]]); r = on[cKDTree(q).query(P[on])[0] < .02]; M = A[r]
            for _ in range(30): x = P[r] + .6 * ((M @ P) / deg[r, None] - P[r]); x[mid[r], 1] = 0; P[r] = back(x, r)
        P[on] = back(P[on], on)
    tri = tree.near(P[on])[1]
    _settle(b, first, g, Q0, P, on, T[tri])


def gather(b, z, y=4., to=.45, feather=2.5, on="front", calm=0):
    """体の前（後ろ）のまん中へ、縦の列を寄せる。谷間・背すじのように、狭い所で急に曲がる面を作る前に使う。
    形・面のつながりは変えず、点を今の面の上で横へ滑らせる。まん中の間隔が to 倍になり、横 y cm で元に戻る。z は効く高さ cm。重みと補正の差は、移った先の面の値にする。
    to を [[高さ, 倍率], …] と書くと、高さごとに変えられる。下で寄せて上で開くと、縦の列が谷の壁に沿って扇状に開き、陰影が縦の帯にならない。
    calm は、寄せる前に点の間隔をならす回数。細くつぶれた面があると、寄せたときに折れて、線の色の点に見える"""
    from ..core.geom import Tree
    L_ = np.atleast_2d(np.asarray(to, float)); L_ = np.array([[0., float(to)]]) if L_.size == 1 else L_[L_[:, 0].argsort()]
    if not ((0 < L_[:, 1]) & (L_[:, 1] <= 1)).all() or y <= 0: raise ValueError("gather: to は 0 より大きく 1 以下（高さごとなら [[高さ, 倍率], …]）、y は正の数")
    if calm: _calm(b, z, y, feather, on, calm)
    p = b.face; g = p.weld if p.weld is not None else np.arange(len(p.V)); first = np.unique(g, return_index=True)[1]; Q = p.V[first].astype(float); T = g[p.T]; tree = Tree(Q, T); sg = 1. if on == "front" else -1.; h = Q[:, 2] * 100; a = np.abs(Q[:, 1]) * 100
    arm = sum((x for k, x in p.W.items() if k.startswith(("UpperArm", "Forearm", "Hand"))), np.zeros(len(p.V)))[first]; w = ramp(h, z[0] - feather, z[0]) * (1 - ramp(h, z[1], z[1] + feather)) * (a < y) * (Q[:, 0] * sg > .01) * (arm < .2); k = np.flatnonzero((w > 1e-3) & (a > 1e-3)); u = a[k] / y; to = np.interp(h[k], *L_.T); new = a[k] * (1 + (to + (1 - to) * u * u * (3 - 2 * u) - 1) * w[k]) / 100 * np.sign(Q[k, 1])
    d, tri = tree.ray(np.stack([np.full(len(k), sg * .6), new, Q[k, 2]], 1), np.tile([-sg, 1e-9, 1e-9], (len(k), 1)), 1.); ok = (tri >= 0) & (np.abs(sg * .6 - sg * d - Q[k, 0]) < .05); k, d, new, tri = k[ok], d[ok], new[ok], tri[ok]; P = Q.copy(); P[k] = np.stack([sg * .6 - sg * d, new, Q[k, 2]], 1); _settle(b, first, g, Q, P, k, T[tri])


def _calm(b, z, y, feather, on, times):
    """正面（背面）から見た点の間隔をならす。形は変えない。まん中の列は横へ動かさない"""
    from ..core.geom import Tree
    from scipy.sparse import coo_matrix
    p = b.face; g = p.weld if p.weld is not None else np.arange(len(p.V)); first = np.unique(g, return_index=True)[1]; Q = p.V[first].astype(float); T = g[p.T]; tree = Tree(Q, T); sg = 1. if on == "front" else -1.; h = Q[:, 2] * 100; a = np.abs(Q[:, 1]) * 100; n = len(Q)
    arm = sum((x for k, x in p.W.items() if k.startswith(("UpperArm", "Forearm", "Hand"))), np.zeros(len(p.V)))[first]; w = ramp(h, z[0] - feather, z[0]) * (1 - ramp(h, z[1], z[1] + feather)) * (1 - ramp(a, y, y + 1.5)) * (Q[:, 0] * sg > .01) * (arm < .2); k = np.flatnonzero(w > 1e-3)
    f = p.quads if p.quads is not None and np.shape(p.quads)[-1] == 4 else np.c_[p.T, np.full(len(p.T), -1)]; m = np.where(f[:, 3] >= 0, 4, 3); e = np.concatenate([np.stack([f[:, i], np.where(i + 1 < m, f[:, (i + 1) % 4], f[:, 0])], 1)[i < m] for i in range(4)]); e = np.unique(np.sort(g[e], 1), axis=0); e = np.r_[e, e[:, ::-1]]; A = coo_matrix((np.ones(len(e)), e.T), (n, n)).tocsr(); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1); M = A[k]; X = Q[:, 1:].copy(); mid = a[k] < 1e-3
    for _ in range(times): q = X[k] + (.6 * w[k])[:, None] * ((M @ X) / deg[k, None] - X[k]); q[mid, 0] = 0; X[k] = q
    d, tri = tree.ray(np.c_[np.full(len(k), sg * .6), X[k] + [1e-7, 0]], np.tile([-sg, 1e-9, 1e-9], (len(k), 1)), 1.); ok = (tri >= 0) & (np.abs(sg * .6 - sg * d - Q[k, 0]) < .05); k, d, tri = k[ok], d[ok], tri[ok]; P = Q.copy(); P[k] = np.c_[sg * .6 - sg * d, X[k]]; _settle(b, first, g, Q, P, k, T[tri])


def _settle(b, first, g, Q, P, on, t):
    """点 on を今の面の上の P へ移す。重みと補正の差は、移った先の三角 t の中の割合で読み直す"""
    p = b.face; A, B, C = Q[t[:, 0]], Q[t[:, 1]], Q[t[:, 2]]; n = np.cross(B - A, C - A); d = np.maximum((n * n).sum(1), 1e-20); u = (np.cross(B - P[on], C - P[on]) * n).sum(1) / d; v = (np.cross(C - P[on], A - P[on]) * n).sum(1) / d; W = np.clip(np.stack([u, v, 1 - u - v], 1), 0, 1); W /= W.sum(1, keepdims=True); src = first[t]
    def carry(x): y = np.asarray(x, float)[first]; r = y.copy(); r[on] = np.einsum("nk,nk...->n...", W, np.asarray(x, float)[src]); return np.asarray(x, float) + (r - y)[g]
    p.W = {k: np.maximum(carry(x), 0) for k, x in p.W.items()}; p.keys = {k: carry(x) if k.startswith("Pose.") else x for k, x in p.keys.items()}; p.V = p.V + (P - Q)[g]


def refine(p, edge=12., skip=("Head", "Hand"), times=3, bands=None):
    """部品 p の長い辺を割る（点と三角を後ろへ足す）。新しい点は両端の面の向きから丸みを補い、重み・表情・色・UV は両端の平均"""
    from ..modeling import split_edges
    from ..core.coords import mm_to_m
    bounds = None if bands is None else np.asarray(bands, float) / 100
    for _ in range(times):
        w = sum((x for k, x in p.W.items() if k.startswith(tuple(skip))), np.zeros(len(p.V)))
        split = split_edges(p.V, p.T, p.mat, p.quads, mm_to_m(edge), weld=p.weld,
                            protected=w >= .3, bands=bounds)
        if split is None:
            break
        attrs = {k: split.interpolate(getattr(p, k))
                 for k in ("uv", "col", "ink", "ridge", "Nk", "N", "wind", "solid_xyz")}
        if attrs["N"] is not None:
            norm = attrs["N"]
            norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-9)
        weights = {k: split.interpolate(x) for k, x in p.W.items()}
        keys = {k: split.interpolate(x) for k, x in p.keys.items()}
        if p.weld is not None:
            pairs = np.sort(p.weld[split.parents], axis=1)
            ids = np.unique(pairs, axis=0, return_inverse=True)[1].ravel()
            p.weld = np.r_[p.weld, p.weld.max() + 1 + ids]
        p.V, p.T, p.mat = split.vertices, split.triangles, p.mat[split.source]
        p.W, p.keys, p.quads = weights, keys, split.polygons
        if hasattr(p, "faces"):
            p.faces = p.quads
        for k, value in attrs.items():
            setattr(p, k, value)


def normalize_weights(p):
    """制作側は同位置の微差と合計だけをそろえ、骨を選別しない。"""
    if not p.W: return
    names = list(p.W); w = np.maximum(np.stack([p.W[k] for k in names], 1), 0.)
    g = p.weld if p.weld is not None else np.arange(len(w)); first = np.zeros(g.max() + 1, int); first[g[::-1]] = np.arange(len(g))[::-1]; near = np.abs(w - w[first[g]]).max(1) < .05; w = np.where(near[:, None], w[first[g]], w)      # 同じ場所の点は同じ重みに
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9); p.W = {k: w[:, i] for i, k in enumerate(names)}


def apply(b, L, folder=None):
    """人物 b（Base）へ form.json の手順を当てる（点・骨・目印を直接書き換える）。begin → step を1つずつ → end に分けて呼んでも同じ（halo/person.py が、途中の結果を残すのに使う）"""
    keep = begin(b, L)
    for q in L: step(b, q, folder, keep)
    end(b, L, keep)


def begin(b, L):
    """手順を検査して準備する → 向きの直しの基準（step と end に渡す）"""
    from ..core.geom import weld
    validate(L)
    if any("refine" in q for q in L):
        from ..carry import restore_polygons
        restore_polygons(b)
    return {n: (p.V.copy(), p.weld if p.weld is not None else weld(p.V, 1e-6)) for n, p in b.parts.items()}


def turned(b, keep, n, p):
    """形が変わった分だけ、持っている面の向きも回す。体の肌（頭より下）は、今の形の向きをそのまま使う"""
    from ..core.geom import follow_normals, normals, unit
    if p.N is None or n not in keep or np.abs(p.V - keep[n][0]).max() <= 1e-7: return
    now = normals(p.V, p.T, keep[n][1]); p.N = follow_normals(unit(p.N), normals(keep[n][0], p.T, keep[n][1]), now)
    if p is b.face: h = np.clip(sum((w for k, w in p.W.items() if k.startswith("Head")), np.zeros(len(p.V))) * 2, 0, 1); P_ = p.V; low = b.landmarks["chin"][2] - .004 - .035 * np.clip((P_[:, 0] + .03) / .03, 0, 1) + .05 * np.clip((.02 - P_[:, 0]) / .06, 0, 1); h = (h * ramp(P_[:, 2] - low, 0., .014))[:, None]; p.N = unit(now * (1 - h) + p.N * h)      # うなじは頭の骨に付いているが、体の肌として扱う（あごの線 low より下）


def step(b, q, folder, keep):
    """手順を1つ当てる"""
    from ..core.geom import weld
    k, v = next(iter(q.items()))
    if k == "posture": t = table(v["z"], v["x"]); _all(b, lambda P, h: P + np.stack([t(P[:, 2]) * (1 - h) + v["head"] / 1000 * h if "head" in v else t(P[:, 2]), 0 * h, 0 * h], 1))
    elif k == "arms":
        y, z = np.asarray(v.get("y", (4.5, 10))) / 100, np.asarray(v.get("z", (110, 122))) / 100
        def fn(P, h): g = ramp(np.abs(P[:, 1]), *y) * ramp(P[:, 2], *z) * (1 - h); return P + np.stack([-g * v.get("back", 0) / 1000, np.sign(P[:, 1]) * g * v.get("wide", 0) / 1000, g * v.get("lift", 0) / 1000], 1)
        _all(b, fn)
    elif k == "feet": feet(b, v.get("in", 0))
    elif k == "armpit": armpit(b, v.get("wall", (-.5, 4.5)), v.get("drop", (1, 3)), v.get("keep_down", 0.), v.get("smooth", 6))
    elif k == "limb": limb(b, v)
    elif k == "bust": bust(b, v, folder)
    elif k == "pull": pull(b, v)
    elif k == "gather": gather(b, **v)
    elif k == "seat":
        from . import seat
        seat.make(b, v)
    elif k == "polish":
        from . import polish
        polish.validate(v); polish.make(b, v)
    elif k == "navel":      # 点が増えるので、向きの直しの基準を取り直す
        from . import navel
        navel.validate(v); f = b.face; turned(b, keep, f.name, f); f = navel.apply(b, v); keep[f.name] = (f.V.copy(), f.weld if f.weld is not None else weld(f.V, 1e-6))
    elif k == "profile": profile(b, v["z"], v["y"], v["to"], v.get("on", "back"), v.get("limit", (-8, 22)), v.get("feather", 3.), at=bool(v.get("at")), fine=bool(v.get("fine")))
    elif k == "fold": fold(b, v["to"] / 100, gap=v.get("gap", 0) / 1000, front=v.get("front", (11, 25)), trim=v.get("trim", 0) / 100, lat=v.get("lat", 0) / 1000, calm=v.get("calm", 0), rear=v.get("rear", 0) / 100, soften=v.get("soften", ()), only=v.get("side"), mended=v.get("mend", ()))
    elif k == "poses": solve_poses(b, folder) if v.get("solve") else poses(b, v["from"])
    elif k == "even": even(b, v["keys"], v.get("smooth", 12))
    elif k == "blend": blend(b, v["z"], v.get("smooth", 30))
    elif k == "raised": lifted(b, v["at"], v.get("r", 55), v.get("smooth", 40), v.get("arms"), v.get("pose", "up"))
    elif k == "relief":
        from . import emboss
        emboss.apply(b, v, folder)
    elif k == "shade":
        from . import tone
        f = b.face; turned(b, keep, f.name, f); tone.apply(b, v, folder); keep[f.name] = (f.V.copy(), f.weld if f.weld is not None else weld(f.V, 1e-6))
    elif k == "slide": slide(b, v.get("z"), v.get("times", 30), y=v.get("y"), x=v.get("x"), sharp=v.get("sharp"))
    elif k == "split":
        f = b.face; turned(b, keep, f.name, f)
        for _ in range(v.get("times", 1)): split(f, v.get("not", ("Head", "Hand")), v.get("z"))
        g = f.weld if f.weld is not None else weld(f.V, 1e-6); keep[f.name] = (f.V.copy(), g); relax(f, v.get("relax", 0)); turned(b, keep, f.name, f); keep[f.name] = (f.V.copy(), g)
    elif k == "refine":
        f = b.face; turned(b, keep, f.name, f); refine(f, v.get("edge", 12.), v.get("not", ("Head", "Hand")), v.get("times", 3), v.get("z")); g = f.weld if f.weld is not None else weld(f.V, 1e-6); keep[f.name] = (f.V.copy(), g); relax(f, v.get("relax", 0)); turned(b, keep, f.name, f); keep[f.name] = (f.V.copy(), g)
    elif k == "hand":
        from . import hand_form
        f = b.face; ref = hand_form.apply(b, v, folder); turned(b, keep, f.name, f)
        if ref and v.get("palm", 1.): hand_form.palm(b, v, folder)
        keep[f.name] = (f.V.copy(), f.weld if f.weld is not None else weld(f.V, 1e-6)); hand_form.blush(b, v)
        if v.get("nails", bool(ref)):      # 指先の面を割るので、向きの直しの基準を取り直す
            from . import nail
            turned(b, keep, f.name, f); o = nail.apply(b, v.get("nails", True), ref); keep[f.name] = (f.V.copy(), f.weld if f.weld is not None else weld(f.V, 1e-6)); keep[o.name] = (o.V.copy(), weld(o.V, 1e-6))
    elif k == "strokes": strokes(b, v)
    elif k == "figure": b.figure = v      # 服・髪・飾りが付いた最後に当てる（halo/body/figure.py。Stage が呼ぶ）
    else: section(b, v)


def end(b, L, keep):
    """最後の手順の後の仕上げ（重み・向き）"""
    if any(next(iter(q)) in ("refine", "split", "slide", "armpit") for q in L): normalize_weights(b.face)
    for n, p in b.parts.items(): turned(b, keep, n, p)
    if any(k.startswith("Pose.") for k in b.face.keys):
        from . import turn
        turn.set(b)


def load(b, folder):
    f = Path(folder) / "form.json"
    if f.exists(): apply(b, json.loads(f.read_text("utf8")), folder)
