# Copyright (c) 2026 Lida
"""1つずつの直し。どれも設計値（doc）を書き換えるだけで、形は build が作り直す。

trace   設定画をなぞって房を作る・作り直す
        {"op":"trace","id":"前髪 左外","view":["pair16",0],"L":[[横,縦],…],"R":[…],"zone":"A","order":1}        L・R は房の左右の縁（根元→毛先、コマの割合 0〜1）
        "side":{"view":["pair16",2],"L":[…],"R":[…]} を足すと、奥行きもその絵から決める（高さをそろえて組にする）。無ければ、髪のかさの表面に置く
move    中心線の点を動かす {"op":"move","id":…,"point":4,"by":[前,左,上] mm}。by の代わりに "view" と "to":[横,縦] で、絵の上の場所へ。reach は及ぶ点の数（1.2）。面は "line" も書く
width   {"op":"width","id":…,"scale":1.1} ／ "point":3 でその点のまわりだけ ／ "mm":[…]
set     {"op":"set","id":…,"order":2,"thick":9,"twist":20,"section":"round","sink":.2,"level":"mid","split":.6,…}。種類ごとの項目は data.py
child   親に沿う束を足す {"op":"child","parent":…,"id":…,"u":[.1,.3],"t":[.2,1],"move":[[0,0,0],[0,-6,8]],"scale":1}
split   1本を縦に n 本へ割る {"op":"split","id":…,"n":2,"gap":.5}（gap は毛先の開き 0〜1）
drape   面の下地を作る {"op":"drape","id":"覆い","zone":"C1","az":[-104,104],"n":9,"end":[[0,-72],[95,-10]],"lift":8}
        az は真後ろを 0 とした向きの範囲（度、＋は本人の左。1周すれば輪に閉じる）、end は下端の高さ mm（数1つか、[向き, 高さ] の並び。頭の中心が 0）。start は上端の仰角（88。end と同じく [向き, 値] の並びでもよい）。向きは左右同じに扱う（both を false にすると分ける）。
        sheet を書くと、絵の外形から読んだ髪のかさに沿う（lift は頭の面から最低でも空ける mm）。頭より下は、sheet（髪のかさを読むシート）の外形か、頭の幅から flare（1 m あたりの広がり mm）で垂らす。inset でかさより内へ mm。hug を true にすると下端まで頭に沿う（下端が -100 mm より上なら自動）
fall    長く垂れる後ろ髪を、高さごとの断面から作る {"op":"fall","id":"後ろ髪","n":15,"z":[-55,-200,…],"half":[…],"back":[…],"front":[…]}
        値は全部 mm、頭の中心が 0。half は左右の半幅、back は真後ろの前後位置、front は両端（いちばん前）の前後位置。round（1 で楕円、大きいほど背中が平ら。1.25）
belt    編み込みの通り道を作る {"op":"belt","id":"編み込み","az":[118,-4],"z":[[0,-20],[1,-75]],"width":31,"turns":3.3,"mirror":true}。z は進み 0〜1 ごとの高さ mm。sheet を書くと、髪のかさの上に載せる（lift で前後を足す）
paint   毛の線・濃淡・つやの描き方を変える {"op":"paint","value":{"lines":1.2}}（項目は paint.py）
comb    房に、長さの違う細い毛先を n 本足す {"op":"comb","id":"横髪","n":4,"open":.35,"size":.3,"start":[.3,.6],"seed":1}。open は先の開き（房の幅の倍率）、size は1本の幅の割合、start は始まる所。もう一度掛けると作り直す
inner   顔の側の縁を、高さごとの幅へ合わせる {"op":"inner","ids":["横髪"],"edge":[[30,null],[-63,74],[-120,69],[-200,null]]}（項目は around.py）
edges   束の左右の縁を高さごとに書いて、付け根を残したまま引き直す {"op":"edges","id":"横髪 頬","rows":[[-35,[104,76],[97,90]],…]}（around.py）
view    斜めから見たときだけ、束の先を手前の頬の側へ回す {"op":"view","groups":[{"of":["前髪 中"],"top":10,"low":-45,"turn":{"45":[6,2],"60":[8,2]}}]}（around.py）
sway    揺れの骨を付ける束の組を書き替える {"op":"sway","groups":[…]}。項目は sway.py、確かめ方は moves.py（halo hair <作品> --sway）
girth   何本もの束を、まとめて細くする・広げる {"op":"girth","ids":["後ろ髪","編み込み"],"half":[[110,77],[-57,110],[-300,133]]}。half は [高さ mm, 外側の半幅 mm]、代わりに scale で倍率（項目は girth.py）
dome    真横から見た頭の丸みを、書いた線に合わせる {"op":"dome","side":[[110,98],[70,120],[0,132],[-50,126],[-90,107],[-125,50]]}。[前後 mm, 高さ mm]、頭の中心が 0（項目は girth.py）
core    芯の線1本で、束のまとまりを曲げる {"op":"core","ids":["後ろ束"],"by":[[0.6,[0,0,0]],[1,[15,-40,0]]]}。by は芯の位置 0〜1 ごとの [前, 左, 上] mm
        ids だけなら、今の芯を測って返す。to（新しい線）・scale（寄せる）・twist（ひねり）・length も書ける（core.py）
thin    網目の段を、要る所だけ残す {"op":"thin","value":0.15}。省いても形が動かないと認める mm（0 で全部の段。thin.py）
volume  髪全体のかさを変える {"op":"volume","value":.7}。頭の骨格から浮いている分の倍率（1 が元のまま）
bake    設定画の髪の色を、位置の合った束へ写す {"op":"bake"}（bake.py）
layer   面や房の上に、幅の違う束（panel）を重ねる {"op":"layer","on":"覆い","id":"頭頂","u":[[.02,.10],[.09,.13],…],"t":[0,1],"lift":3}
        u は束ごとの横の範囲（面の流れに沿う。輪に閉じた面は 1 を超えてもよい）。t は数の組1つか、束ごとの並び。lift は面からの浮き mm（数1つか束ごと）。ほかの項目（cuts・ribs・relief・order・thick…）は全部の束に同じ値。束ごとに変えるときは "each":[{…},…]
pull    組んだ形の点を直接つかんで動かす {"op":"pull","id":"前髪 中央","at":[.9,.5],"by":[0,3,-4],"r":[.2,.4]}。at は [根元0〜毛先1, 横0〜1]、by は [前, 左, 上] mm、r は及ぶ幅
        絵の上で動かすときは {"op":"pull","view":["hair16",0],"from":[横,縦],"to":[横,縦],"r":[.2,.4]}。from に見えている束をつかむ（id を書けばその束だけ）。{"op":"pull","id":…,"clear":true} で直接編集を消す
rim     生え際の毛を、肌に沿わせて並べる {"op":"rim","id":"もみあげ","path":[[[104,-2],[108,-40],[106,-72]],…],"width":[[9,8,5],…],"lift":1.5}
        path は束ごとの通り道（根元→毛先）で、[向き, 高さ mm] の並び。向きは真後ろを 0 とした度（＋は本人の左）、高さは頭の中心が 0。耳を除いた頭と首の面から lift mm 浮かせて置く。ほかの項目は panel と同じ
shell   高さごとの輪切りで書いた面に、束を並べる（頬から耳の前へ回り込む横髪など、1枚の板では合わない所に）
        {"op":"shell","id":"横髪","cut":[[100,[22,64],[42,59],[58,50],[67,40]],…],"each":[{"name":"外","rows":[[100,.3,.7],[-150,.35,.72],[-280,[112,80],[116,72]]],"lift":1},…]}
        cut は [高さ, [前後, 左右], …] を上から下へ。輪切りの点の並びが s の 0→1。each は束ごとで、rows は [高さ, s0, s1]。面を離れる先は [高さ, [前後, 左右], [前後, 左右]] で書く。丸まり（arc）は輪切りの丸みから決まる
        base に {"start":80,"in":.1,"end":-250,"shade":.4,"thick":3} を書くと、すき間から向こうが見えないよう、下に1枚敷く。ほかの項目は panel と同じ
sweep   頭の丸みに沿って流れる広い束を並べる {"op":"sweep","id":"冠の後ろ","via":[[[179,50],[128,36],[101,7]],…],"width":[30,34,16],"lift":[4,9,9],"each":[{"lift":11},…]}
        via は束ごとに 始まり・まん中・終わりの [向き, 仰角]。分け目から後ろへとかした髪のように、つむじから放射しない流れに使う。width・lift は根元から先への mm（each で束ごとに変えられる）
gather  束の根元を、頭の上の1点（分け目の頂点）へ集める {"op":"gather","ids":["前髪","横髪 中"],"to":[180,53],"from":70,"width":6,"lift":8}
        ids は名前の頭。from は高さ mm で、そこより上を切り、頭の丸みに沿って to（[向き, 仰角]）までつなぎ直す。前髪や横髪の付け根が、切り口や段で終わらないようにする。
        width・lift は頂点での幅と、頭の面からの浮き mm。bow（.5）はつなぎ目から上向きにふくらむ割合（大きいほど、頂点からいったん横へ出て弧を描く）、fan（1）は幅の広がり方（1 より小さいと早く広がる）。{"each":{"横髪 中":{"to":[180,55]}}} で束ごとに変えられる
arrange  髪型の名前だけで、今の髪を結ぶ・丸める・下ろす {"op":"arrange","style":"お団子"}（ポニーテール・ツインテール・低い結び・お団子・下ろす。結ぶ束・根元の線・揺れは自動。書き方は arrange.py の先頭）
strands・tie・untie  結ぶ作り方。下ろした髪を通しの束で作り、同じ束のまま結ぶ・ほどく（書き方は strands.py の先頭）
cover・gathered・tail・hang・bun・drill  根元から毛先まで1本で通った束で、頭を覆う・集めて結ぶ・垂らす・三つ編み・団子・縦ロール（書き方は cover.py の先頭）
way     髪の方式を替える {"op":"way","to":"VHBM"}（結べる髪にする）・{"op":"way","to":"固定"}（今の形で固める）。どちらも見た目は変わらない。2つの方式のメリット・デメリットは ways.py、halo hair --ways
style   髪型の見本から作る {"op":"style","name":"ショートボブ","length":"肩","color":"#8a5a44"}。"way":"固定" か "VHBM" で方式を選べる。今の束を全部置き替える（一覧は styles.py、halo hair --styles）
free    子の束を、親から離して独立した房にする
smooth  線をならす {"op":"smooth","id":…,"amount":.5}
remove  消す（子の束も一緒に）      add  設計値をそのまま足す {"op":"add","lock":{…}}"""
import copy
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from .data import NUM, LISTS, kind, puff, unpuff, without

OPS = ("trace", "move", "width", "set", "child", "split", "free", "smooth", "remove", "add", "drape", "belt", "fall", "paint", "comb", "bake", "volume", "girth", "dome", "core", "thin", "layer", "pull", "rim", "shell", "sweep", "gather", "strands", "tie", "untie", "rest", "cut", "arrange", "way", "sway", "inner", "edges", "view", "fit", "cap", "cover", "gathered", "tail", "hang", "bun", "drill", "style")


def find(doc, id):
    for q in doc["locks"]:
        if q["id"] == id: return q
    raise ValueError(f"束「{id}」がありません（{'、'.join(q['id'] for q in doc['locks'])}）")


def even(P, n):
    from scipy.interpolate import PchipInterpolator
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return PchipInterpolator(d / d[-1], P)(np.linspace(0, 1, n))


def _line(v, w):
    try: P = np.asarray(v, float); assert P.ndim == 2 and P.shape[1] == 2 and len(P) >= 2 and (P > -.2).all() and (P < 1.2).all()
    except Exception: raise ValueError(f"{w} は、コマの割合 [横, 縦]（0〜1）を2点以上並べてください") from None
    return P


def trace(doc, q, art, head, n=7):
    """縁の線 → 中心線と幅。縦が下がり続けなくてもよい"""
    if not q.get("id"): raise ValueError("trace には id（束の名前）が要ります")
    sh, i = q["view"]
    if sh not in art.marks: raise ValueError(f"シート {sh} の目印が hair_marks.json にありません（{'、'.join(art.marks) or 'まだ無い'}）")
    m = 40; E = [art.plane(sh, i, even(_line(q[k], k), m)) for k in ("L", "R")]; c = art.cams(sh)[i]
    stats = None
    multi = "views" in q or "at" in q or (q.get("side") and (np.diff((E[0][:,1]+E[1][:,1])/2)>1e-4).any())
    if multi:
        from .multiview import solve
        extra = q.get("views",[])
        if not isinstance(extra,list) or n<3 or n>128:
            raise ValueError("views は追加視点の配列、points は3〜128です")
        X,stats = solve(art,[q]+([q["side"]] if q.get("side") else [])+extra,m,q.get("limit_mm",12.))
    elif q.get("side"):
        sd = q["side"]; js, j = sd["view"]; d = art.cams(js)[j]; a = c["r"] @ d["r"]
        if abs(a) > .75: raise ValueError("side には、view と 45度以上違う向きのコマを使ってください")
        z = (E[0][:, 1] + E[1][:, 1]) / 2

        S = []
        for k in ("L", "R"): F = art.plane(js, j, even(_line(sd[k], "side." + k), m)); y = F[:, 1]; y = (y - y[0]) / (y[-1] - y[0]) * (z[-1] - z[0]) + z[0]; S.append(np.interp(-z, -y, F[:, 0]))      # 絵どうしの高さの違いは、両端をそろえて合わせる
        M = np.linalg.inv(np.stack([c["r"][:2], d["r"][:2]])); near = c["n"] @ d["r"] > 0      # 横の絵で手前に来る縁を、中心に近い縁へ
        f, b = (S[1], S[0]) if near else (S[0], S[1]); inner = 0 if abs(E[0][:, 0].mean()) < abs(E[1][:, 0].mean()) else 1; pair = [None, None]; pair[inner], pair[1 - inner] = f, b; X = [np.c_[(M @ np.stack([E[k][:, 0], pair[k]])).T, z] for k in (0, 1)]
    else: X = [art.deepen(sh, i, e, head) for e in E]
    mid = (X[0] + X[1]) / 2; w = np.linalg.norm(X[1] - X[0], axis=1)
    from scipy.ndimage import gaussian_filter1d
    if not multi and not q.get("side"): nn = c["n"]; g = gaussian_filter1d(mid @ nn, 3., mode="nearest"); th = q.get("thick", 10); mid = mid + nn * (g - mid @ nn - (float(np.max(th)) / 2 + 1.6 * np.clip(q.get("order", 0), 0, 3)) / 1000)[:, None]      # 線は髪の外の面。厚みの半分と、重なりで浮く分（順3まで。4から上は、ほかの房の上に乗る）だけ、中心を中へ
    if multi or q.get("side"):      # 横の絵と組のときも、線は髪の外の面。厚みの半分と重なりの分だけ、面の裏へ引く
        from .build import outward as out_
        t_ = np.gradient(mid, axis=0); e_ = X[1] - X[0]; e_ = np.stack([gaussian_filter1d(e_[:, a], 3., mode="nearest") for a in range(3)], 1); n_ = np.cross(t_, e_); n_ /= np.linalg.norm(n_, axis=1, keepdims=True) + 1e-12; n_ *= np.sign((n_ * out_(mid, head.C)).sum(1, keepdims=True) + 1e-9); mid = mid - n_ * (float(np.max(q.get("thick", 10))) / 2 + 1.6 * np.clip(q.get("order", 0), 0, 3)) / 1000
        if q.get("section") == "hug": from .data import SECTIONS; mid = mid + n_ * gaussian_filter1d(SECTIONS["hug"][1] * (w / 2) ** 2 / (2 * np.maximum(np.linalg.norm(mid - head.C, axis=1), .03)), 3., mode="nearest")[:, None]      # 両端が線の上に来るように、まん中を外へふくらませる
    dd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; k = np.linspace(0, dd[-1], n); P = np.stack([np.interp(k, dd, mid[:, a]) for a in range(3)], 1); new = dict(points=((P - head.C) * 1000).round(2).tolist(), width=(np.interp(k, dd, w) * 1000).round(2).tolist())
    from .build import outward
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); U = outward(P, head.C); U -= (U * T).sum(1, keepdims=True) * T; U /= np.linalg.norm(U, axis=1, keepdims=True); S = np.cross(U, T); e = np.stack([np.interp(k, dd, gaussian_filter1d(X[1][:, a] - X[0][:, a], 2., mode="nearest")) for a in range(3)], 1); a = np.arctan2((e * np.cross(T, S)).sum(1), (e * S).sum(1)); a = np.where(np.abs(a) > np.pi / 2, a - np.sign(a) * np.pi, a); a[-1] = a[-2]; new["twist"] = np.degrees(np.clip(a, -1.2, 1.2)).round(1).tolist()      # 縁から縁への向きを、断面の横にする
    old = next((l for l in doc["locks"] if l["id"] == q["id"]), None); keep = {a: q[a] for a in ("kind", "zone", "level", "order", "mirror", "thick", "twist", "section", "seam", "shade", "root", "on", "under", "sink", "groove", "crease", "note", "relief", "bulge", "tuck", "taper", "fork", "lead", "round", "cuts", "ribs", "tips", "drift", "arc", "over") if a in q}; lost = set(q) - set(keep) - {"op", "id", "view", "L", "R", "side", "points", "views", "limit_mm", "at"}
    if lost: raise ValueError(f"trace に使えない項目があります：{'、'.join(sorted(lost))}")
    new["from"] = {a: q[a] for a in ("view", "L", "R", "side", "views", "at", "limit_mm") if a in q}
    if stats: new["from"]["reprojection"] = stats
    if old is not None:
        if kind(old) not in ("lock", "panel"): raise ValueError(f"束「{q['id']}」は房ではないので、なぞり直せません")
        for a in ("thick", "twist"):
            if isinstance(old.get(a), list) and a not in keep: old[a] = float(np.mean(old[a]))
        old.update(new, **keep); return
    doc["locks"].append({"id": q["id"], "kind": "lock", **keep, **new})


def _table(v, x, w):
    v = np.asarray(v, float)
    if v.ndim == 0: return np.full(np.shape(x), float(v))
    if v.ndim != 2 or v.shape[1] != 2 or (np.diff(v[:, 0]) <= 0).any(): raise ValueError(f"{w} は数1つか、[場所, 値] を小さい順に並べてください")
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(v[:, 0], v[:, 1])(np.clip(x, v[0, 0], v[-1, 0])) if len(v) > 1 else np.full(np.shape(x), v[0, 1])


def _outline(art, sheet, a, z, inset):
    """髪のかさの、真後ろから a（ラジアン）の向き・高さ z の点 (n,2)。写っている高さより下は、最後の広がりを弱めながら延ばす"""
    b = art.bulk(sheet); Z = b["z"]; i, j = 12, 30; f = lambda n: np.interp(np.maximum(z, Z[i]), Z, b[n]) + (b[n][i] - b[n][j]) / (Z[j] - Z[i]) * .17 * (1 - np.exp(-np.maximum(Z[i] - z, 0) / .17)); x0 = -.012 + (art.lm["head_center"][0] + .0285); k, h = f("back"), f("half"); return np.stack([x0 + (k - x0 + inset) * np.cos(a), (h - inset) * np.sin(a)], 1)


def drape(doc, q, art, head):
    n = int(q.get("n", 7)); full = abs(q["az"][1] - q["az"][0]) > 359; az = np.radians(np.linspace(*q["az"], n + full))[:n]; end = _table(q["end"], np.degrees(np.abs(az)) if q.get("both", True) else np.degrees(az), "end") / 1000; lift = float(q.get("lift", 8)) / 1000; inset = float(q.get("inset", 0)) / 1000; flare = float(q.get("flare", 120)) / 1000; lines = []; deg = np.degrees(np.abs(az)) if q.get("both", True) else np.degrees(az); el = np.radians(_table(q.get("start", 88), deg, "start"))
    dome = art.dome(q["sheet"], head) if q.get("sheet") else None
    for a, ze, el0 in zip(az, end, el):
        d0 = np.array([-np.cos(a), np.sin(a), 0]); E = np.linspace(el0, np.radians(-60), 160); D = np.cos(E)[:, None] * d0 + np.sin(E)[:, None] * [0, 0, 1.]; r = head.radius(D); ok = r > .05; r = r + lift if not dome else np.maximum(dome(D) - inset, r + lift); P = D * r[:, None]; w = np.hypot(P[:, 0], P[:, 1]); hug = q.get("hug", ze > -.1); k = int(np.flatnonzero(ok)[-1]) if hug else int(np.argmax(np.where(ok, w, 0))); down = P[: k + 1]      # hug：下端まで頭に沿う。そうでなければ、いちばん張り出した所から垂らす
        zs = down[-1, 2]; Zl = np.arange(zs - .012, ze - .001, -.012); s = zs - Zl
        if len(Zl): r0 = w[k] + flare * s; Q = np.c_[d0[0] * r0, d0[1] * r0, Zl]
        if len(Zl) and q.get("sheet"): O = _outline(art, q["sheet"], np.full(len(Zl), a), Zl + head.C[2], inset) - head.C[:2]; g = np.clip(s / .05, 0, 1)[:, None]; Q[:, :2] = Q[:, :2] * (1 - g) + O * g
        P = np.r_[down, Q] if len(Zl) else down; P = P[P[:, 2] >= ze - 1e-4] if (P[:, 2] >= ze - 1e-4).sum() > 3 else P[:4]; m = int(q.get("points", 8)); dd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g = np.linspace(0, dd[-1], m); lines.append(np.stack([np.interp(g, dd, P[:, c]) for c in range(3)], 1))
    _put(doc, dict(id=q["id"], kind="sheet", lines=(np.array(lines) * 1000).round(2).tolist(), **({"closed": True} if full else {}), **{a: q[a] for a in ("zone", "level", "order", "mirror", "thick", "seam", "shade", "split", "ease", "tips", "groove", "bulge", "note") if a in q}))


def fall(doc, q):
    z = np.asarray(q["z"], float); T = {k: np.asarray(q[k], float) for k in ("half", "back", "front")}
    if z.ndim != 1 or len(z) < 3 or (np.diff(z) >= 0).any() or any(v.shape != z.shape for v in T.values()): raise ValueError("fall の z は上から下へ3つ以上、half・back・front は z と同じ数にしてください")
    from scipy.interpolate import PchipInterpolator
    n, m = int(q.get("n", 15)), int(q.get("points", 10)); Z = np.linspace(z[0], z[-1], m); h, b, f = (PchipInterpolator(-z, T[k])(-Z) for k in ("half", "back", "front")); e = 1 / float(q.get("round", 1.25)); a = np.radians(np.linspace(-90, 90, n)); c, s = np.cos(a), np.sin(a); L = [np.c_[f + (b - f) * max(ci, 0) ** e, h * np.sign(si) * abs(si) ** e, Z] for ci, si in zip(c, s)]
    _put(doc, dict(id=q["id"], kind="sheet", lines=np.round(L, 2).tolist(), **{a: q[a] for a in ("zone", "level", "order", "mirror", "thick", "seam", "shade", "split", "ease", "tips", "groove", "bulge", "note") if a in q}))


def belt(doc, q, art, head):
    g = np.linspace(0, 1, 11); a = np.radians(np.interp(g, [0, 1], q["az"])); z = _table(q["z"], g, "z") / 1000; P = []; lift = np.full(len(g), float(q.get("lift", 0))) if np.ndim(q.get("lift", 0)) == 0 else _table(q["lift"], g, "lift")
    for x, h in zip(a, z):      # その向き・その高さで、頭の面のすぐ外
        r = .1
        for _ in range(12): v = np.array([-np.cos(x) * r, np.sin(x) * r, h]); l = np.linalg.norm(v); R = float(head.radius(v[None] / l)[0]); r = np.sqrt(max(R * R - h * h, .02 ** 2)) if R > .05 else r
        if q.get("sheet"):
            for _ in range(12): v = np.array([-np.cos(x) * r, np.sin(x) * r, h]); r = np.sqrt(max(float(art.dome(q["sheet"], head)(v[None] / np.linalg.norm(v))[0]) ** 2 - h * h, .02 ** 2))
        r += lift[len(P)] / 1000; P.append([-np.cos(x) * r, np.sin(x) * r, h])
    _put(doc, dict(id=q["id"], kind="braid", points=(np.array(P) * 1000).round(2).tolist(), **{k: q[k] for k in ("zone", "level", "order", "mirror", "width", "turns", "weave", "relief", "taper", "note") if k in q}))


def _put(doc, new):
    i = next((i for i, l in enumerate(doc["locks"]) if l["id"] == new["id"]), None)
    if i is None: doc["locks"].append(new)
    else: doc["locks"][i] = new


def _swap(doc, old, new):
    """old(束) が真の束を外し、同じ場所へ new を入れる（重なりの順 over は、書いた順に頼るため）"""
    L = doc["locks"]; i = next((i for i, l in enumerate(L) if old(l)), None); rest = [l for l in L if not old(l)]; i = len(rest) if i is None else i; doc["locks"] = rest[:i] + new + rest[i:]


def _spread(n, j, reach): return np.exp(-((np.arange(n) - j) / max(reach, .05)) ** 2)


def move(doc, q, art, hair):
    l = find(doc, q["id"]); k = kind(l); reach = float(q.get("reach", 1.2))
    if k == "child": P = np.asarray(l.get("move") or np.zeros((3, 3)), float).reshape(-1, 3)
    elif k == "sheet":
        if "line" not in q: raise ValueError("面を動かすときは line（何本目の線か、0 から）も書いてください")
        P = np.asarray(l["lines"][q["line"]], float)
    elif k == "leaf": P = np.asarray(l["lines"], float); P = P[q["line"]] if "line" in q else P.mean(0)      # line を省くと、幅ごと動かす
    else: P = np.asarray(l["points"], float)
    j = int(q["point"])
    if not -len(P) <= j < len(P): raise ValueError(f"point は 0〜{len(P) - 1} です")
    j %= len(P)
    if "to" in q:
        if k == "child": raise ValueError("子の束は by で動かしてください（親からの差 mm）")
        sh, i = q["view"]; c = art.cams(sh)[i]; a, b = art.plane(sh, i, q["to"]); X = P[j] / 1000 + hair.C; by = (c["r"] * (a - X @ c["r"]) + c["u"] * (b - X @ c["u"])) * 1000
    else: by = np.asarray(q["by"], float)
    if by.shape != (3,) or not np.isfinite(by).all(): raise ValueError("by は [前, 本人の左, 上] の mm です")
    if k == "leaf": n = len(l["lines"]); g = np.clip(1 - np.abs(np.arange(n) - q["line"] % n) / max(n / 2, 1), 0, 1) if "line" in q else np.ones(n); l["lines"] = (np.asarray(l["lines"], float) + g[:, None, None] * _spread(len(P), j, reach * len(P) / 9)[None, :, None] * by).round(2).tolist(); return by.round(1).tolist()
    P = (P + _spread(len(P), j, reach)[:, None] * by).round(2).tolist()
    if k == "child": l["move"] = P
    elif k == "sheet": l["lines"][q["line"]] = P
    else: l["points"] = P
    return by.round(1).tolist()


def width(doc, q):
    l = find(doc, q["id"])
    if kind(l) == "braid": l["width"] = q.get("mm", l["width"] * q.get("scale", 1)); return
    if kind(l) == "child": l["scale"] = l.get("scale", 1) * q["scale"]; return
    if kind(l) == "leaf":
        L = np.asarray(l["lines"], float); c = L.mean(0); n = L.shape[1]; w = np.maximum(np.linalg.norm(np.diff(L, axis=0), axis=2).sum(0), .1); f = np.broadcast_to(np.asarray(q["mm"], float), n) / w if "mm" in q else 1 + (float(q["scale"]) - 1) * (_spread(n, int(q["point"]) % n, float(q.get("reach", 1.2)) * n / 9) if "point" in q else np.ones(n)); l["lines"] = (c + (L - c) * f[None, :, None]).round(2).tolist(); return
    if kind(l) not in ("lock", "panel"): raise ValueError("面の幅は、線を動かして変えてください")
    n = len(l["points"]); w = np.broadcast_to(np.asarray(l["width"], float), n).copy()
    if "mm" in q: w = np.broadcast_to(np.asarray(q["mm"], float), n).copy()
    else: g = _spread(n, int(q["point"]) % n, float(q.get("reach", 1.2))) if "point" in q else np.ones(n); w = w * (1 + (float(q["scale"]) - 1) * g)
    l["width"] = w.round(2).tolist()


def _as_lock(hair, id, u=(0., 1.), t=(0., 1.), n=7):
    """束の面の一部を、独立した房の点と幅に"""
    p = hair.at[id]; a = np.linspace(*t, n); (L, _), (R, _) = p.strip(a, np.full(n, float(u[0]))), p.strip(a, np.full(n, float(u[1]))); return (L + R) / 2, np.linalg.norm(R - L, axis=1), L, R


def layer(doc, q, hair):
    l = find(doc, q["on"]); p = hair.at[l["id"]]; U = q["u"]; n = int(q.get("points", 9)); each = q.get("each") or [{}] * len(U)
    if p.strip is None: raise ValueError(f"「{l['id']}」の上には重ねられません（面か房を選んでください）")
    if len(each) != len(U): raise ValueError(f"each は u と同じ {len(U)} 個にしてください")
    per = lambda v, k, d: v[k] if np.ndim(v) == d + 1 else v; name = q["id"]; keep = {a: v for a, v in q.items() if a not in ("op", "on", "id", "u", "t", "lift", "each", "points", "over")}
    mine = lambda x: kind(x) == "panel" and x["id"].rsplit(" ", 1)[0] == name and x["id"].rsplit(" ", 1)[-1].isdigit(); at_ = next((i for i, x in enumerate(doc["locks"]) if mine(x)), None); doc["locks"][:] = [x for x in doc["locks"] if not mine(x)]; out = []
    for k, (a, b) in enumerate(U):
        t0, t1 = per(q.get("t", [0, 1]), k, 1); g = np.linspace(t0, t1, 41); f = lambda u: p.strip(g, np.full(41, u % 1. if p.closed else np.clip(u, 0, 1))); (A, _), (B, _), (M, O) = f(a), f(b), f((a + b) / 2)
        w = np.linalg.norm(B - A, axis=1); sag = ((M - (A + B) / 2) * O).sum(1); P = M + O * (per(q.get("lift", 2), k, 0) / 1000); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; h = np.linspace(0, s[-1], n); P = np.stack([np.interp(h, s, P[:, c]) for c in range(3)], 1); e = np.stack([np.interp(h, s, (B - A)[:, c]) for c in range(3)], 1); w = np.interp(h, s, w); sag = np.interp(h, s, sag)
        from .build import outward
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); V = outward(P, hair.C); V -= (V * T).sum(1, keepdims=True) * T; V /= np.linalg.norm(V, axis=1, keepdims=True); S = np.cross(V, T); e = e * np.sign((e * S).sum() + 1e-12); tw = np.degrees(np.arctan2((e * V).sum(1), (e * S).sum(1))); tw = np.where(np.linalg.norm(e, axis=1) > .004, np.clip(tw, -70, 70), 0)      # 束の横が、面の上の左右の端を向くように
        at = unpuff((P - hair.C) * 1000, doc, hair.head); shrink = np.asarray(puff(dict(volume=doc.get("volume", 1.), locks=[dict(points=at, width=[1.] * n)]), hair.head)["locks"][0]["width"]); new = dict(id=f"{name} {k + 1}", kind="panel", points=at.round(2).tolist(), width=np.maximum(w * 1000 / shrink, .6).round(2).tolist(), twist=tw.round(1).tolist(), arc=(sag * 1000).round(2).tolist(), **{"zone": l.get("zone", "A"), "mirror": l.get("mirror", False), **copy.deepcopy(keep), **copy.deepcopy(each[k])}); doc["locks"].append(new); out.append(new["id"])
    if at_ is not None: new_ = [x for x in doc["locks"] if mine(x)]; rest = [x for x in doc["locks"] if not mine(x)]; doc["locks"][:] = rest[:at_] + new_ + rest[at_:]
    return out


def pull(doc, q, art, hair):
    """組んだ形の点を、絵の上か mm で直接動かす"""
    if q.get("clear"): n = len(find(doc, q["id"]).pop("edit", [])); return dict(消した編集=n)
    r = [float(v) for v in q.get("r", [.12, .3])]; piece = q.get("piece")
    if "view" in q:
        from ..core.geom import Tree
        sh, i = q["view"]; c = art.cams(sh)[i]; a, b = art.plane(sh, i, q["from"]); L = [p for p in hair.pieces if "id" not in q or p.of == q["id"]]; O = c["r"] * a + c["u"] * b; O = O + c["n"] * (2. - O @ c["n"]); o = np.cumsum([0] + [len(p.T) for p in L]); k = np.cumsum([0] + [len(p.V) for p in L]); V = np.concatenate([p.V for p in L]); T = np.concatenate([p.T + j for p, j in zip(L, k)]); d, f = Tree(V, T).ray(O[None], -c["n"][None], 4.)
        if f[0] < 0: raise ValueError("from の場所に、つかめる束がありません")
        j = int(np.searchsorted(o, f[0], "right") - 1); p = L[j]; X = O - c["n"] * d[0]; v = p.T[f[0] - o[j]]; W = np.linalg.norm(p.V[v] - X, axis=1); W = 1 / np.maximum(W, 1e-6); W /= W.sum(); at = [float(W @ p.t[v]), float(W @ p.u[v])]; a2, b2 = art.plane(sh, i, q["to"]); by = (c["r"] * (a2 - a) + c["u"] * (b2 - b)) * 1000; l = find(doc, p.of)
        if p.id.endswith(" 鏡"): by = by * [1, -1, 1]
        if p.kind == "braid": piece = int(p.id.removesuffix(" 鏡").rsplit("/", 1)[1])
    else: l = find(doc, q["id"]); at = [float(v) for v in q["at"]]; by = np.asarray(q["by"], float)
    e = dict(at=np.round(at, 3).tolist(), by=np.round(by, 2).tolist(), r=r, **({} if piece is None else {"piece": int(piece)})); l.setdefault("edit", []).append(e); return dict(束=l["id"], 編集=e)


def split(doc, q, hair):
    l = find(doc, q["id"]); n = int(q.get("n", 2)); gap = float(q.get("gap", .5))
    if kind(l) != "lock": raise ValueError("割れるのは房（lock）だけです")
    if not 2 <= n <= 8: raise ValueError("n は 2〜8 です")
    if any(x.get("parent") == l["id"] for x in doc["locks"]): raise ValueError(f"「{l['id']}」には子の束があります。先に free か remove をしてください")
    i = doc["locks"].index(l); out = []; g = np.linspace(0, 1, 7); w0 = _as_lock(hair, l["id"])[1].max()
    for j in range(n):
        c, w, L, R = _as_lock(hair, l["id"], (j / n, (j + 1) / n)); side = (R[2] - L[2]) / max(np.linalg.norm(R[2] - L[2]), 1e-9); k = ((j + .5) / n - .5); s = np.clip((g - .45) / .55, 0, 1) ** 1.5; c = c + side * (k * w0 * gap * s)[:, None]; w = np.maximum(w, w[2] * np.sqrt(np.clip(1 - g ** 3, 0, 1)) * (.55 + .45 * (1 - gap))); w[-1] = min(w[-1], .0006); end = 1 - .10 * (j % 2) * gap; d = np.linspace(0, end, 7); c = np.stack([np.interp(d, g, c[:, a]) for a in range(3)], 1); w = np.interp(g, g, w)
        m = {a: copy.deepcopy(v) for a, v in l.items() if a not in ("points", "width", "id", "from", "twist")}; m.update(id=f"{l['id']} {j + 1}", points=unpuff((c - hair.C) * 1000, doc, hair.head).round(2).tolist(), width=(w * 1000).round(2).tolist(), level="mid" if l.get("level", "large") == "large" else l["level"], order=l.get("order", 0) + (j % 2)); isinstance(m.get("thick"), list) and m.update(thick=float(np.mean(m["thick"]))); out.append(m)
    doc["locks"][i:i + 1] = out; return [m["id"] for m in out]


def comb(doc, q, hair):
    """束の上に、長さの違う細い毛先を n 本足す。親の流れに沿って始まり、先だけが左右へ少し開く"""
    l = find(doc, q["id"]); n = int(q.get("n", 3)); open_, size = float(q.get("open", .35)), float(q.get("size", .3)); a0, a1 = q.get("start", [.3, .6])
    if kind(l) != "lock": raise ValueError("comb は房（lock）に使います")
    if not 1 <= n <= 12: raise ValueError("n は 1〜12 です")
    if not (0 <= a0 <= a1 < .9 and 0 < size <= 1 and 0 <= open_ <= 2): raise ValueError("start は [0〜0.9, 0〜0.9]、size は 0〜1、open は 0〜2 です")
    name = f"{l['id']} 毛先"; doc["locks"][:] = [x for x in doc["locks"] if not (x.get("parent") == l["id"] and x["id"].startswith(name))]; p = hair.at[l["id"]]; rng = np.random.default_rng([int(q.get("seed", 1)), n]); i = next(j for j, x in enumerate(doc["locks"]) if x["id"] == l["id"]) + 1; out = []
    while i < len(doc["locks"]) and doc["locks"][i].get("parent"): i += 1
    w = 2000 * float(np.interp(.7, np.linspace(0, 1, len(p.half)), p.half)); order = rng.permutation(n)
    for k in range(n):
        c = np.clip((k + .5) / n + rng.uniform(-.25, .25) / n, .16, .84); h = np.clip( size * rng.uniform(.7, 1.2) / 2, .04, .5); u = [round(float(max(c - h, .05)), 3), round(float(min(c + h, .95)), 3)]; e = float(1 - .16 * abs(2 * c - 1) * rng.uniform(.4, 1.3) - .05 * rng.random()); s = p.S[-4] * (2 * c - 1) * open_ * w * rng.uniform(.6, 1.2)
        doc["locks"].insert(i, dict(id=f"{name}{k + 1}", parent=l["id"], u=u, t=[round(float(rng.uniform(a0, a1)), 3), round(min(e, 1.), 3)], move=[[0., 0., 0.], np.round(.03 * s, 2).tolist(), np.round(s, 2).tolist()], order=1 + int(order[k]) % 3, level="small", seam=.62, scale=1., thick=3.6)); i += 1; out.append(f"{name}{k + 1}")
    return out


def free(doc, q, hair):
    l = find(doc, q["id"])
    if kind(l) != "child": raise ValueError(f"「{l['id']}」は子の束ではありません")
    r = hair._child(next(x for x in hair.doc["locks"] if x["id"] == l["id"])); [l.pop(a, None) for a in ("parent", "u", "t", "move", "scale")]; l.update(kind="lock", points=np.round(r["points"], 2).tolist(), width=np.round(r["width"], 2).tolist())


def smooth(doc, q):
    l = find(doc, q["id"]); a = float(q.get("amount", .5)); f = lambda P: (lambda P: np.r_[P[:1], P[1:-1] * (1 - a) + (P[:-2] + P[2:]) / 2 * a, P[-1:]].round(2).tolist())(np.asarray(P, float))
    if kind(l) in ("sheet", "leaf"): l["lines"] = [f(x) for x in l["lines"]]
    elif kind(l) == "child": raise ValueError("子の束は、親をならしてください")
    else: l["points"] = f(l["points"]); isinstance(l.get("width"), list) and l.update(width=f(np.asarray(l["width"])[:, None])and [round(float(v[0]), 2) for v in f(np.asarray(l["width"], float)[:, None])])


def ribbon(a, b, m, C):
    """帯の両端 a・b と、まん中の面の点 m（行,3。頭の中心からの mm）→ 束の points・width・twist・arc"""
    from .build import outward
    u = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); e = b - a; t = u(np.gradient(m, axis=0)); U = outward(m / 1000 + C, C); U = u(U - (U * t).sum(1, keepdims=True) * t); S = np.cross(U, t)
    w = np.degrees(np.arctan2((e * U).sum(1), (e * S).sum(1))); w = np.where(np.abs(w) > 90, w - 180 * np.sign(w), w); w = np.degrees(np.unwrap(np.radians(w * 2))) / 2; n = np.cross(t, u(e)); n = u(n * np.sign((n * U).sum(1, keepdims=True) + 1e-9)); arc = ((m - (a + b) / 2) * n).sum(1)
    return dict(points=m.round(2).tolist(), width=np.maximum(np.linalg.norm(e, axis=1), .4).round(2).tolist(), twist=w.round(1).tolist(), arc=np.clip(arc, -40, 40).round(2).tolist())


class Shell:
    """高さごとの輪切り [[z, [前後, 左右], …], …]（mm、頭の中心から。点の数は全部同じ）を、なめらかにつないだ面。s は輪切りに沿う 0〜1"""
    def __init__(s, cut):
        n = {len(r) for r in cut}
        if len(cut) < 3 or len(n) != 1 or min(n) < 4: raise ValueError("shell の cut は、[高さ, [前後, 左右], …] を3段以上、点は3つ以上で全部の段を同じ数にしてください")
        cut = sorted(cut, key=lambda r: -r[0]); z = np.array([-r[0] for r in cut], float); P = np.array([r[1:] for r in cut], float); s.z = z; s.f = PchipInterpolator(z, P, axis=0, extrapolate=True); d = np.linalg.norm(np.diff(P, axis=1), axis=2).mean(0); s.k = np.r_[0, np.cumsum(d)] / d.sum()

    def at(s, z, t):
        z, t = np.asarray(z, float), np.asarray(t, float); K = s.f(-z); o = np.empty((len(z), 3)); o[:, 2] = z
        for i, (q, v) in enumerate(zip(K, t)): o[i, :2] = CubicSpline(s.k, q, axis=0)(v)
        return o


def shell(doc, q, C):
    """輪切りで書いた面の上へ、束を並べる → 束の名前。each の1つ：rows [[z, s0, s1] か [z, [前後, 左右], [前後, 左右]], …]（後ろは、面を離れて自由に置く所）、lift 面から外へ mm。同じ id で掛け直すと入れ替わる"""
    f = Shell(q["cut"]); name = q["id"]; each = q.get("each") or []; keep = {a: v for a, v in q.items() if a not in ("op", "id", "cut", "each", "base")}; new = []
    if not each: raise ValueError("shell には each（束ごとの rows）が要ります")
    for k, e in enumerate(each):
        R = sorted(e["rows"], key=lambda r: -r[0]); z = np.array([r[0] for r in R], float); on = np.array([np.ndim(r[1]) == 0 for r in R]); n = max(16, len(R)); u = np.linspace(0, 1, n)
        if len(R) < 3 or on.sum() < 2 or (np.diff(on.astype(int)) > 0).any(): raise ValueError(f"shell「{name}」の {k + 1} 本目の rows は、面の上の [高さ, s0, s1] を2つ以上書いてから、面を離れる所を続けてください（合わせて3つ以上）")
        k_ = int(on.sum()); zz = np.linspace(z[0], z[k_ - 1], max(k_, 2 + int(abs(z[0] - z[k_ - 1]) / 8))); s_ = [PchipInterpolator(-z[:k_], [r[j] for r in R[:k_]])(-zz) if k_ > 2 else np.interp(-zz, -z[:k_], [r[j] for r in R[:k_]]) for j in (1, 2)]      # 書いた高さの間でも、面から離れないように細かく取る
        R = [[float(v), float(p), float(q_)] for v, p, q_ in zip(zz, *s_)] + R[k_:]; z = np.array([r[0] for r in R], float); on = np.arange(len(R)) < len(zz)
        a = np.zeros((len(R), 3)); b = a.copy(); m = a.copy(); s0, s1 = (np.array([r[j] if o else np.nan for r, o in zip(R, on)], float) for j in (1, 2)); a[on], b[on], m[on] = f.at(z[on], s0[on]), f.at(z[on], s1[on]), f.at(z[on], (s0[on] + s1[on]) / 2)
        for i in np.flatnonzero(~on): a[i], b[i] = [*R[i][1], z[i]], [*R[i][2], z[i]]; m[i] = (a[i] + b[i]) / 2
        d = m - (a + b) / 2; last = np.flatnonzero(on)[-1]
        for i in np.flatnonzero(~on): m[i] += d[last] * max(0., 1 - (i - last) / max(1, len(R) - 1 - last))      # 面を離れてから先は、丸まりをだんだん無くす
        g = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(m, axis=0), axis=1), .1))]; g = g / g[-1]; h = lambda X: PchipInterpolator(g, X, axis=0)(u); a, b, m = h(a), h(b), h(m)
        if (a[-1] == b[-1]).all(): b[-1] = b[-1] + [.2, 0, 0]
        t = np.cross(b - a, np.gradient(m, axis=0)); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); t *= np.sign((t[:, :2] * m[:, :2]).sum(1, keepdims=True) + 1e-9); L = float(e.get("lift", 0)) * t; r = ribbon(a + L, b + L, m + L, C)
        new.append({**dict(id=f"{name} {e.get('name', k + 1)}", kind="panel"), **r, **copy.deepcopy(keep), **{a_: copy.deepcopy(v) for a_, v in e.items() if a_ not in ("rows", "lift", "name")}})
    if q.get("base"):      # 束のすき間から向こうが見えないように、下に1枚敷く
        o = q["base"]; z = np.linspace(o.get("start", -f.z[0]), o.get("end", -f.z[-1]), 14); S = np.linspace(*o.get("s", [.04, .96]), 7); X = np.stack([f.at(z, np.full(14, v)) for v in S]); c = X.mean(0, keepdims=True); new.insert(0, {**dict(id=name + " 地", kind="sheet", lines=(X + (c - X) * o.get("in", .10)).round(2).tolist(), width=None), **{a: v for a, v in keep.items() if a in ("zone", "mirror")}, **{a: v for a, v in o.items() if a not in ("start", "end", "s", "in")}}); new[0].pop("width")
    _swap(doc, lambda l: l["id"].startswith(name + " "), new)
    return [n["id"] for n in new]


def on_skin(head, az, z):
    """頭と首の肌（耳を除く）の上の点 → (頭の中心からの点 m, 面があったか)。az は真後ろが 0 の度（＋は本人の左）、z は高さ mm"""
    a, z = np.radians(np.asarray(az, float)), np.asarray(z, float) / 1000; d = np.stack([-np.cos(a), np.sin(a)], 1); A = np.stack([np.c_[d * v, z] for v in np.linspace(.17, .015, 311)])      # その高さで、外側から内へ寄せて最初に面に当たる所
    l = np.linalg.norm(A, axis=2); R = head.radius((A / l[..., None]).reshape(-1, 3)).reshape(l.shape); hit = (R > .05) & (l <= R); return A[hit.argmax(0), np.arange(len(a))], hit.any(0)


def sweep(doc, q, head):
    """頭の丸みに沿って、始まりから終わりへなめらかに流れる広い束 → 束の名前。同じ id で掛け直すと、前の束と入れ替わる"""
    via, name = q.get("via"), q["id"]; keep = {a: v for a, v in q.items() if a not in ("op", "id", "via", "width", "lift", "each", "step")}; each = q.get("each") or [{}] * len(via or []); unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    if not via or any(len(p) != 3 or any(len(x) != 2 for x in p) for p in via): raise ValueError("sweep の via は、束ごとに [[向き, 仰角], …] を3点（始まり・まん中・終わり）並べてください")
    if len(each) != len(via): raise ValueError(f"sweep の each は、via と同じ数（{len(via)}）にしてください")
    out = []; new = []; t = np.linspace(0, 1, 161)[:, None]; to = lambda v: np.interp(g / g[-1], np.linspace(0, 1, len(np.atleast_1d(v))), np.atleast_1d(np.asarray(v, float)))
    for k, p in enumerate(via):
        e = dict(q, **each[k]); a, h = np.radians(np.asarray(p, float)).T; D = np.stack([-np.cos(a) * np.cos(h), np.sin(a) * np.cos(h), np.sin(h)], 1); D = unit((1 - t) ** 2 * D[0] + 2 * t * (1 - t) * (2 * D[1] - (D[0] + D[2]) / 2) + t * t * D[2]); X = D * head.radius(D)[:, None]
        if (head.radius(D) < .05).any(): raise ValueError(f"sweep「{name}」の {k + 1} 本目に、頭の面が無い所があります（仰角を見直してください）")
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; g = np.linspace(0, s[-1], max(7, int(round(s[-1] * 1000 / float(q.get("step", 11)))) + 1)); D = unit(np.stack([np.interp(g, s, D[:, c]) for c in range(3)], 1)); L = to(e.get("lift", 6)); on = lambda d: unit(d) * (head.radius(unit(d)) + L / 1000)[:, None] * 1000; M = on(D); S = unit(np.cross(D, np.gradient(M, axis=0))); w = to(e.get("width", 20))[:, None] / 2
        new.append(dict(id=f"{name} {k + 1}", kind="panel", **ribbon(on(M - S * w), on(M + S * w), M, head.C), **{**copy.deepcopy(keep), **{x: v for x, v in copy.deepcopy(each[k]).items() if x not in ("width", "lift")}})); out.append(new[-1]["id"])
    _swap(doc, lambda l: l["id"].startswith(name + " ") and l["id"][len(name) + 1:].isdigit(), new)
    return out


def rim(doc, q, head):
    """生え際の毛：頭と首の面（耳を除く）に沿う細い束 → 束の名前。同じ id で掛け直すと、前の束と入れ替わる"""
    path = q.get("path"); name = q["id"]; keep = {a: v for a, v in q.items() if a not in ("op", "id", "path", "width", "lift", "each")}; each = q.get("each") or [{}] * len(path or [])
    if not path or any(len(p) < 2 or any(len(x) != 2 for x in p) for p in path): raise ValueError("rim の path は、束ごとに [[向き, 高さ mm], …] を2点以上並べてください")
    W = q.get("width", 8); W = W if isinstance(W, (list, tuple)) else [W] * len(path); lift = float(q.get("lift", 1.5)) / 1000
    if len(W) != len(path) or len(each) != len(path): raise ValueError(f"rim の width・each は、path と同じ数（{len(path)}）にしてください")
    out = []; new = []
    for k, (p, w) in enumerate(zip(path, W)):
        p = np.asarray(p, float); g = np.linspace(0, 1, max(7, len(p))); u = np.linspace(0, 1, len(p)); f = lambda v: PchipInterpolator(u, v)(g) if len(u) > 2 else np.interp(g, u, v); P, hit = on_skin(head, f(p[:, 0]), f(p[:, 1])); l = np.linalg.norm(P, axis=1)
        if not hit.all(): raise ValueError(f"rim「{name}」の {k + 1} 本目に、頭の面が無い所があります（高さを見直してください）")
        P = P + P / l[:, None] * lift; new.append(dict(id=f"{name} {k + 1}", kind="panel", points=(P * 1000).round(2).tolist(), width=np.interp(g, np.linspace(0, 1, len(np.atleast_1d(w))), np.atleast_1d(np.asarray(w, float))).round(2).tolist(), **{**copy.deepcopy(keep), **copy.deepcopy(each[k])})); out.append(new[-1]["id"])
    _swap(doc, lambda l: l["id"].startswith(name + " ") and l["id"][len(name) + 1:].isdigit(), new)
    return out


def edges(q, C):
    """束の設計値 → 両端 a・b と、まん中の面の点 m（行,3 mm。ribbon の逆）"""
    from .build import outward
    u = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); m = np.asarray(q["points"], float); n = len(m); w = np.broadcast_to(np.asarray(q["width"], float), n); h = np.radians(np.broadcast_to(np.asarray(q.get("twist") or 0., float), n)); t = u(np.gradient(m, axis=0)); U = outward(m / 1000 + C, C); U = u(U - (U * t).sum(1, keepdims=True) * t); S = np.cross(U, t); e = S * np.cos(h)[:, None] + U * np.sin(h)[:, None]
    arc = .8 * w ** 2 / 8 / np.maximum(np.linalg.norm(m, axis=1), 30) if q.get("arc") is None else np.broadcast_to(np.asarray(q["arc"], float), n); k = np.cross(t, e); k = u(k * np.sign((k * U).sum(1, keepdims=True) + 1e-9)); c = m - k * np.asarray(arc)[:, None]; return c - e * w[:, None] / 2, c + e * w[:, None] / 2, m


def gather(doc, q, head):
    """束の根元を、頭の上の1点へなめらかにつなぐ → 直した束の名前。from より上は作り直すので、同じ値で何度掛けても同じ形になる"""
    ids = q.get("ids") or []; each = q.get("each") or {}; L = [l for l in doc["locks"] if kind(l) == "panel" and l["id"].startswith(tuple(ids))]; unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9); miss = [i for i in ids if not any(l["id"].startswith(i) for l in L)] + [i for i in each if i not in {l["id"] for l in L}]; soft = lambda x: x * x * (3 - 2 * x)
    if not ids or miss: raise ValueError(f"gather の ids に、束（panel）の名前の頭を書いてください（見つからない名前：{'、'.join(miss) or 'なし'}）")
    for l in L:
        e = dict(q, **each.get(l["id"], {})); az, el = np.radians(np.asarray(e.get("to", [180, 53]), float)); A = np.array([-np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]); a, b, m = edges(l, head.C); z = float(e.get("from", 70)); j = int(np.argmax(m[:, 2] <= z)); lift = float(e.get("lift", 8)); w0 = float(e.get("width", 6))
        if m[j, 2] > z or j > len(m) - 4: raise ValueError(f"gather：束「{l['id']}」に、高さ {z:g} mm より下の点が足りません")
        g0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))]; T = unit(m[j + 1] - m[j]); J = m[j]; far = np.linalg.norm(J - A * (head.radius(A) * 1000 + lift)); K = unit(J - T * far * float(e.get("bow", .5))); t = np.linspace(0, 1, 121)[:, None]; D = unit((1 - t) ** 2 * A + 2 * t * (1 - t) * K + t * t * unit(J)); own = np.linalg.norm(J) - head.radius(unit(J)) * 1000; k = soft(t)
        M = D * (head.radius(D)[:, None] * 1000 + lift * (1 - k) + own * k); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(M, axis=0), axis=1))]; n = max(4, int(round(s_[-1] / max(6., (g0[-1] - g0[j]) / (len(m) - 1 - j))))); v = np.linspace(0, 1, n + 1)[:-1]; f = lambda X: np.stack([np.interp(v * s_[-1], s_, X[:, c]) for c in range(3)], 1); M, D = f(M), unit(f(D)); k = soft(v)[:, None]
        E = b[j] - a[j]; wj = np.linalg.norm(E); S = unit(np.cross(D, np.gradient(np.r_[M, J[None]], axis=0)[:-1])); S *= np.sign((S[-1] * E).sum() + 1e-9); side = unit(S * (1 - k) + unit(E) * k); w = w0 + (wj - w0) * v[:, None] ** float(e.get("fan", 1.)); c = M + ((a[j] + b[j]) / 2 - J) * k * v[:, None]      # まん中の丸まりも、つなぎ目の値へ近づける
        r = ribbon(np.r_[c - side * w / 2, a[j:]], np.r_[c + side * w / 2, b[j:]], np.r_[c + unit(M) * ((1 - k) * w ** 2 / 10 / np.linalg.norm(M, axis=1, keepdims=True) + k * np.linalg.norm(J - (a[j] + b[j]) / 2)), m[j:]], head.C); top, cut, all_ = s_[-1], g0[j], s_[-1] + g0[-1] - g0[j]; to = lambda x: float(np.clip((top + x * g0[-1] - cut) / all_, 0, 1))
        if isinstance(l.get("ribs"), list): l["ribs"] = [[u, d, 0. if x < .16 else round(to(x), 3), 1 if y >= 1 else round(to(y), 3)] for u, d, x, y in l["ribs"]]
        if isinstance(l.get("cuts"), list): l["cuts"] = [[u, round(to(x), 3)] for u, x in l["cuts"]]
        l.update({x: round(to(l[x]), 3) for x in ("taper", "seam") if 0 < l.get(x, 0) < 1})
        if "lead" in l: l["lead"] = round(l["lead"] * g0[-1] / all_, 3)
        l.update(r, **{x: copy.deepcopy(e[x]) for x in ("root", "sink", "order", "tuck", "under", "over") if x in e})
    return [l["id"] for l in L]


def run(doc, q, hair, art=None):
    """doc を1つ直す（その場で書き換える）→ 添える情報"""
    op = q.get("op")
    if op not in OPS: raise ValueError(f"知らない直し方です: {op}（{'・'.join(OPS)}）")
    if op in ("trace",) or op == "move" and "to" in q or op == "pull" and "view" in q:
        if art is None: raise ValueError(f"{op} には設定画が要ります")
    if op == "trace": return trace(doc, q, art, hair.head, int(q.get("points", 7)))
    if op == "move": return dict(動かしたmm=move(doc, q, art, hair))
    if op == "width": return width(doc, q)
    if op == "smooth": return smooth(doc, q)
    if op == "split": return dict(できた束=split(doc, q, hair))
    if op == "bake":
        from . import bake as B
        s = q.get("sheet") or next((n for n in art.marks if art.ref(n).get("main")), next(iter(art.marks))); t = B.bake(hair, art, s, tuple(q.get("skip", ("編み込み", "後ろ髪", "後ろ髪 内"))), float(q.get("low", -150)), q.get("clean"), q.get("only")); doc["paint"] = {**doc.get("paint", {}), "art": B.save(art.folder, t)}; return {"写した束": {k: f"{v[..., 3].mean() / 2.55:.0f}%" for k, v in t.items()}}
    if op in ("volume", "thin"): doc[op] = q["value"]; return
    if op == "girth":
        from . import girth
        return girth.run(doc, q, hair)
    if op == "core":
        from . import core
        return core.run(doc, q, hair)
    if op == "dome":
        from . import girth
        return girth.dome(doc, q, hair)
    if op == "sway": doc["sway"] = q["groups"]; return
    if op == "view": doc["view"] = q["groups"]; return
    if op in ("inner", "edges"):
        from . import around
        return getattr(around, op)(doc, q, hair)
    if op == "layer": return dict(できた束=layer(doc, q, hair))
    if op == "sweep": return dict(できた束=sweep(doc, q, hair.head))
    if op == "gather": return dict(つないだ束=gather(doc, q, hair.head))
    if op == "rim": return dict(できた束=rim(doc, q, hair.head))
    if op == "shell": return dict(できた束=shell(doc, q, hair.C))
    if op == "pull": return pull(doc, q, art, hair)
    if op == "comb": return dict(できた束=comb(doc, q, hair))
    if op == "free": return free(doc, q, hair)
    if op in ("fit", "cap", "cover", "gathered", "tail", "hang", "bun", "drill"):
        from . import cover
        return cover.run(doc, q, hair)
    if op == "way":
        from . import ways
        return ways.run(doc, q, hair)
    if op == "arrange":
        from . import arrange
        return arrange.run(doc, q, hair)
    if op in ("strands", "tie", "untie", "rest", "cut"):
        from . import strands
        return strands.run(doc, q, hair)
    if op == "style":
        from . import ways
        return ways.style(doc, q, hair)
    if op == "drape": return drape(doc, q, art, hair.head)
    if op == "belt": return belt(doc, q, art, hair.head)
    if op == "fall": return fall(doc, q)
    if op == "paint":
        from .paint import check
        check(q["value"]); doc["paint"] = {**doc.get("paint", {}), **q["value"]}; return
    if op == "add": doc["locks"].append(copy.deepcopy(q["lock"])); return
    if op == "child":
        p = find(doc, q["parent"]); i = doc["locks"].index(p) + 1
        while i < len(doc["locks"]) and doc["locks"][i].get("parent"): i += 1
        doc["locks"].insert(i, {k: copy.deepcopy(v) for k, v in q.items() if k != "op"}); return
    if op == "remove":
        gone = {find(doc, q["id"])["id"]}
        while more := {l["id"] for l in doc["locks"] if l.get("parent") in gone} - gone: gone |= more
        doc["locks"][:] = without(doc, lambda l: l["id"] in gone)["locks"]; return dict(消した束=sorted(gone))
    l = find(doc, q["id"]); ok = set(NUM[kind(l)]) | (LISTS[kind(l)]) | {"zone", "level", "mirror", "section", "closed", "note", "edit"} | ({"root"} if kind(l) != "sheet" else set()); x = set(q) - {"op", "id"} - ok      # set
    if x: raise ValueError(f"「{l['id']}」に無い項目です：{'、'.join(sorted(x))}（使えるのは {'、'.join(sorted(ok))}）")
    l.update({k: v for k, v in q.items() if k not in ("op", "id")})
    if "mirror" in q: [c.update(mirror=q["mirror"]) for c in doc["locks"] if c.get("parent") == l["id"]]
