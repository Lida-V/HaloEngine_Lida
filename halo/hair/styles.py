# Copyright (c) 2026 Lida
"""髪型の見本（テンプレート）。

    python -m halo hair --styles                              一覧（名前・長さ・検索の言葉）
    python -m halo hair --styles --out 一覧.png               3D で組んだ一覧の絵。モデルはエリース（ほかの作品は作品名を前に書く）
    python -m halo hair --styles ボブ 団子 --out 図.png       その髪型だけを、手本の絵と4方向で並べる
    python -m halo hair --learn 名前 --art 絵.png              絵から見本を作る（learn.py）
    python -m halo hair projects/<名前> --style ショートボブ --length 肩 --color "#8a5a44"      作品の髪にする

見本は assets/hair/styles/<名前>.json。
  {"name", "tags": […], "color": "#rrggbb", "sheet": "1_下ろす短い髪", "row": 0, "length": -128, "ops": [{"op": "cover", …}, …]}
ops は ops.py・cover.py の操作の並び。上から順に当てる。length はいちばん下の毛先の高さ mm（標準の頭の寸法）で、長さを変えるときの基準になる。
length には、目・あご・肩・胸・腰の名前か、高さ mm（頭の中心が 0、下が負）を書ける。前髪など、長さを変えたくない操作には "long": false を書く。
手本の絵 assets/hair/styles/<sheet>.png は、カラーのほかにグレースケール・法線・深度・色分けがある（同じ配置）。"""
import copy, json
from pathlib import Path
import numpy as np
from .cover import STD
DIR = Path(__file__).resolve().parents[2] / "assets" / "hair" / "styles"
KEYS = {"name", "tags", "color", "sheet", "row", "length", "note", "ops", "seed", "paint", "ramp", "sway"}
CUT = -20.                                               # これより上の毛先は、長さを変えても動かさない


def files():
    out = {}
    for f in sorted(DIR.glob("*.json")):
        d = json.loads(f.read_text("utf8"))
        if "ops" in d: out[d["name"]] = d
    return dict(sorted(out.items(), key=lambda x: (x[1].get("sheet", "~"), x[1].get("row", 0))))


STYLE_ALIASES = {
    # English aliases
    "short_bob": "ショートボブ",
    "wolf_cut": "ウルフ",
    "mash_short": "マッシュショート",
    "center_part_long": "センター分けロング",
    "soft_wave": "ゆるふわウェーブ",
    "hime_cut": "姫カット",
    "one_eye_long": "片目隠しロング",
    "flicked_medium": "外ハネミディアム",
    "ponytail": "ポニーテール",
    "side_tail": "サイドテール",
    "half_up": "ハーフアップ",
    "low_chignon": "ローシニヨン",
    "twintail": "ツインテール",
    "drill_twin": "縦ロールツイン",
    "twin_buns": "ツイン団子",
    "twin_braids": "三つ編みおさげ",
    # Simplified Chinese aliases
    "短波波头": "ショートボブ",
    "狼尾短发": "ウルフ",
    "狼尾": "ウルフ",
    "蘑菇头": "マッシュショート",
    "中分长发": "センター分けロング",
    "柔和波浪": "ゆるふわウェーブ",
    "波浪长发": "ゆるふわウェーブ",
    "公主切": "姫カット",
    "遮眼长发": "片目隠しロング",
    "外翘中发": "外ハネミディアム",
    "马尾": "ポニーテール",
    "高马尾": "ポニーテール",
    "侧马尾": "サイドテール",
    "半扎发": "ハーフアップ",
    "低发髻": "ローシニヨン",
    "双马尾": "ツインテール",
    "螺旋双马尾": "縦ロールツイン",
    "双丸子头": "ツイン団子",
    "双麻花辫": "三つ編みおさげ",
}
LENGTH_ALIASES = {
    "eye": "目",
    "chin": "あご",
    "shoulder": "肩",
    "chest": "胸",
    "waist": "腰",
    # Simplified Chinese aliases
    "眼": "目",
    "眼睛": "目",
    "下巴": "あご",
    "肩": "肩",
    "胸": "胸",
    "腰": "腰",
}
WAY_ALIASES = {
    "fixed": "固定",
    "tie": "結ぶ",
    "untie": "下ろす",
    # Simplified Chinese aliases
    "固定": "固定",
    "扎起": "結ぶ",
    "绑起": "結ぶ",
    "放下": "下ろす",
    "散开": "下ろす",
}


def find(name):
    S = files()
    if isinstance(name, str):
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        name = STYLE_ALIASES.get(key, STYLE_ALIASES.get(name.strip(), name))
    if name in S: return S[name]
    hit = [d for n, d in S.items() if name in n or name in d.get("tags", ())]
    if len(hit) == 1: return hit[0]
    choices = "、".join(d["name"] for d in hit) if hit else "、".join(S)
    if hit:
        raise ValueError(
            f"髪型「{name}」がいくつもあります / Ambiguous hairstyle {name!r} / 发型「{name}」存在多个匹配。候補: {choices}"
        )
    raise ValueError(
        f"髪型「{name}」がありません / Unknown hairstyle {name!r} / 未找到发型「{name}」。使えるのは: {choices}"
    )


def height(v):
    """長さの名前か数 → 標準の頭での高さ mm"""
    if isinstance(v, str):
        raw = v.strip()
        v = LENGTH_ALIASES.get(raw.lower(), LENGTH_ALIASES.get(raw, v))
        if v in STD: return STD[v]
        try: v = float(v)
        except ValueError:
            raise ValueError(
                f"長さは {'・'.join(STD)} ({'/'.join(k for k in LENGTH_ALIASES if k.isascii())} / 眼・下巴・肩・胸・腰) "
                f"か高さ mm（頭の中心が 0、下が負）で指定してください / Invalid length {v!r} / 长度参数无效：{v!r}"
            ) from None
    if not -1400 <= v <= -30:
        raise ValueError(
            f"長さは -30〜-1400 の mm です（今は {v}） / Length must be -30..-1400 mm (got {v}) / 长度须为 -30～-1400 mm（当前 {v}）"
        )
    return float(v)


def stretch(ops, was, now):
    """毛先の高さを、was から now へ。CUT より上は動かさず、下ほど大きく動かす"""
    if abs(was - now) < .5: return ops
    from .readart import reach, to_v, to_z
    vt = float(np.interp(-now, [-v for v in STD.values()], [-.36, -1, -2, -3, -4])) if now >= STD["腰"] else -4 + (now - STD["腰"]) / (STD["胸"] - STD["腰"]); r = reach(ops, vt)
    f = lambda z: z if z > CUT else CUT + (z - CUT) * (now - CUT) / (was - CUT); ops = copy.deepcopy(ops)
    for q in ops:
        if q.get("long") is False: continue
        if q["op"] == "fit": q["reach"] = r
        for k in ("end",):
            if k in q: q[k] = f(q[k]) if isinstance(q[k], (int, float)) else [[a, f(z)] for a, z in q[k]]
        if "line" in q: q["line"] = [[x, y, float(to_z(-.1 + (to_v(z) + .1) * r)) if to_v(z) < -.1 else z] for x, y, z in q["line"]]
        if "via" in q: q["via"] = [[x, y, f(z)] for x, y, z in q["via"]]
        for l in q.get("layers") or []:
            if "end" in l: l["end"] *= (now - CUT) / (was - CUT)
    return ops


def tint(color, bands=((62, 19),)):
    """髪の色1つ → 塗りの設定（影・地・つや）。影は青紫へ、つやは白へ寄せる"""
    from .paint import rgb
    c = rgb(color) / 255; g = c @ [.3, .59, .11]; c = g + (c - g) * .84; warm = np.clip((c[0] - c[2]) * 2.5 + .5, 0, 1); deep = np.array([.34, .15, .12]) * warm + np.array([.17, .14, .30]) * (1 - warm); hx = lambda v: "#" + "".join(f"{int(round(float(np.clip(x, 0, 1)) * 255)):02x}" for x in v); dark = lambda k, m: (c * k) * (1 - m) + deep * m * max(g, .25) / .5; lit = lambda m: c * (1 - m) + np.array([1, .985, .97]) * m
    return dict(style="form", ink=hx(dark(.30, .30)), tones=[[hx(dark(.46, .28)), 1], [hx(dark(.66, .16)), 1], [hx(dark(.85, .06)), 1], [hx(dark(.96, .02)), 1], [hx(c), 1], [hx(lit(.16 + .10 * (1 - g))), 1]], line=hx(dark(.34, .35)), shine=hx(lit(.34 + .3 * g)), recess=hx(dark(.36, .30)), strands=.5, silk=.5, shadow=1., crisp=.8, bands=[list(b) for b in bands])


def recolor(ramp, color):
    """絵から取った色の並び（暗い線 → 地 → つや）を、別の髪の色へ。影は地との比、つやは白への寄りを保つ"""
    from .paint import rgb
    R = np.array([rgb(c) for c in ramp]) / 255; b = np.array([np.interp(.8, np.linspace(0, 1, len(R)), R[:, i]) for i in range(3)]); c = rgb(color) / 255; g = R @ [.3, .59, .11] / max(float(b @ [.3, .59, .11]), 1e-3); tilt = R / np.maximum(b, .04) / np.maximum(g, 1e-3)[:, None]; dark = c * g[:, None] * (1 + .6 * (np.clip(tilt, .5, 1.6) - 1)); hi = np.clip((R - b) / np.maximum(1 - b, .05), 0, 1).mean(1); out = np.where((g > 1)[:, None], c + (np.array([1, .985, .97]) - c) * hi[:, None], dark); return ["#" + "".join(f"{int(round(float(np.clip(v, 0, 1)) * 255)):02x}" for v in x) for x in out]


def ramp_paint(ramp):
    """色の並び → 塗りの設定。絵から写さない束（尾・編み込み・下地）も、同じ色で塗る"""
    n = len(ramp) - 1; at = lambda v: ramp[int(round(v * n))]; return dict(style="form", ramp=ramp, ink=ramp[0], tones=[[at(v), 1] for v in (.125, .25, .5, .75, .8, .95)], line=at(.125), shine=at(1), recess=at(.25), strands=.5, silk=.35, shadow=1., crisp=.9, bands=[])


WAYS = ("固定", "結ぶ", "下ろす")


def _swing(rows, way):
    """固定の手順の揺れの組を、通しの束へ引き継ぐ。結んだ形は結び目の先だけ、下ろした形は背中へ垂れた所を揺らす"""
    from .learn import SWAY
    tail = [r for r in rows if any(x.startswith("髪 尾") for x in r["of"])]; rest = [r for r in rows if r not in tail]
    if way == "結ぶ": return [{**r, "of": ["毛", *[x for x in r["of"] if not x.startswith("髪 尾")]], "off": 24} for r in tail] + rest
    return [dict(name="下ろした髪", of=["毛"], at=-.6, cols=6, joints=6, **SWAY["back"])] + rest


def build(hair, name, length=None, color=None, seed=None, way=None):
    """見本 → 髪の設計値（doc）。hair は頭と体の入れ物（Hair か desk._bare）。way は作り方：固定（結んだ形をそのまま作る）・結ぶ（通しの束を結ぶ）・下ろす（同じ通しの束を下ろす）"""
    if isinstance(way, str):
        raw_way = way.strip()
        way = WAY_ALIASES.get(raw_way.lower(), WAY_ALIASES.get(raw_way, way))
    if way not in (None, *WAYS):
        raise ValueError(
            f"way は {'・'.join(WAYS)} (fixed/tie/untie / 固定・扎起・放下) のどれかです（今は {way!r}） / "
            f"Invalid way {way!r} / 制作方式 way 无效：{way!r}"
        )
    from . import ops as O
    t = find(name) if isinstance(name, str) else name; x = set(t) - KEYS
    if x: raise ValueError(f"見本「{t.get('name')}」に知らない項目があります：{'、'.join(sorted(x))}")
    L = t["ops"] if length is None else stretch(t["ops"], t["length"], height(length)); doc = {"format": "halo-hair", "version": 1, "seed": int(seed or t.get("seed", 1)), "locks": [], "paint": {**(tint(color or t["color"]) if "ramp" not in t else ramp_paint(recolor(t["ramp"], color) if color else t["ramp"])), **t.get("paint", {})}}
    if way in WAYS[1:]:      # 固定の手順から、結び目・尾の道筋・太さ・色を引き継ぐ
        from . import strands as ST
        i = next((i for i, q in enumerate(L) if q["op"] == "fit"), None)
        if i is None: raise ValueError(f"見本「{t['name']}」は、結ぶ作り方で作れません")
        new, more, extra = ST.plan(t["name"], L[i], hair, doc); drop = lambda l: way == "下ろす" and any(l["id"].startswith(n + " ") for n in extra); new["leaves"] = [l for l in new["leaves"] if not drop(l)]; L = [*L[:i], new, *more, *([{"op": "untie", "ids": ["毛"]}] if way == "下ろす" else []), *[q for q in L[i + 1:] if way == "結ぶ" or q["op"] not in ("drill", "hang")]]; t = {**t, "sway": _swing(t.get("sway") or [], way)}      # 尾の先に付けた巻き・三つ編みは、下ろすと外れる
    for q in L:
        try: O.run(doc, copy.deepcopy(q), hair)
        except (ValueError, KeyError) as e: raise ValueError(f"見本「{t['name']}」の {q.get('op')}「{q.get('id', '')}」：{e}") from None
    if t.get("sway"):      # 揺れ始める高さ at は、目 0・あご -1 の比で書く
        from .cover import Maker
        from .fit import Person
        from .readart import to_v
        per = Person(Maker(doc, dict(op="cap", id="揺れ"), hair)); ids = [l["id"] for l in doc["locks"]]; doc["sway"] = [{**{k: v for k, v in r.items() if k != "at"}, "top": round(float(per.height(to_v(r["at"]))), 1)} for r in t["sway"]]; doc["sway"] = [{**r, "of": o} for r in doc["sway"] for o in [[x for x in r["of"] if any(i.startswith(x) for i in ids)]] if o]
    return doc


def apply(doc, q, hair):
    """{"op": "style", …}：今の束を全部、見本の束に置き替える"""
    x = set(q) - {"op", "name", "length", "color", "seed", "way"}
    if x or "name" not in q: raise ValueError(f'style は {{"op":"style","name":"…"}} に、length・color・seed・way（固定・結ぶ・下ろす）を足せます' + (f"（知らない項目：{'、'.join(sorted(x))}）" if x else ""))
    new = build(hair, q["name"], q.get("length"), q.get("color"), q.get("seed"), q.get("way")); [doc.pop(k, None) for k in ("sway", "volume", "head", "paint", "seed", "color")]; doc.update(new); return dict(髪型=find(q["name"])["name"], できた束=[l["id"] for l in doc["locks"]])


# ---- 3D で見る
class View:
    """作品の人物（服つき。halo notes <作品> --build が保存した物）に、見本の髪を付けて描く。人物の髪・冠・花・羽は隠す。作品のファイルは変えない"""
    def __init__(s, project="projects/sample"):
        from .. import notes
        from .desk import _bare
        s.scene = notes.Scene(project); s.b = s.scene.base; s.bare = _bare(s.b); s.bare.C = s.bare.head.C; s.scene.pose_name = "立ち"; s.hair = s.old = None; s.n = 0; s.plain = [n for n in s.b.parts if n.startswith(("Halo_Hair", "冠", "頭の", "背中の羽", "Hair.", "Head_Ponytail", "Acc_HairOrnament"))]; o = s.scene.off; s.scene.off = lambda: set(o()) | set(s.plain)

    def wear(s, doc):
        from . import Hair
        c = s.scene
        if not c.sent: s.shot([0, 0, 1.4], 0, 0, 1., (64, 64))
        if s.old: c.R.show(s.old, False); s.b.parts.pop(s.old, None)
        s.n += 1; s.hair = Hair(s.b, doc, f"Halo_Style_{s.n}"); p = s.hair.part(); s.b.parts[p.name] = p; c.R.add(p, s.b.rig.i); s.old = p.name; return s.hair

    def shot(s, at, yaw, pitch, tall, size, look="toon", ss=1):
        """平行投影。at 中心（素体の座標 m）、tall 縦の長さ m"""
        from ..core.render import look_at, ortho
        c = s.scene; A = c.root[:3, :3]; k = float(np.linalg.norm(A[:, 0])); a, b = np.radians([yaw, pitch]); n = A @ np.array([np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), np.sin(b)]) / k; t = A @ np.asarray(at, float) + c.root[:3, 3]; c.yaw, c.pitch, c.look_name, c.target, c.dist = yaw, pitch, look, t, 4.; m = (t + 8 * n, look_at(t + 8 * n, t), ortho(tall * k, size[0] / size[1], .1, 60.)); c.matrices = lambda: m
        try: return np.asarray(c.draw(size, ss))[..., :3]
        finally: del c.matrices

    def draw(s, yaw=0., pitch=0., px=512, tall=4.6, drop=.40, look="toon", size=None):
        """tall・drop は絵のシートのカメラ（顔の長さの倍数）と同じ"""
        from ..face.turn import cams
        c = cams(s.b.landmarks, [(yaw, pitch)], tall, drop)[0]; return s.shot(c["o"], yaw, pitch, c["h"], size or (px, px), look, 2)


def art(t, view, px=512, kind=None):
    """見本の手本の絵の1コマ → (絵, カメラの縦の長さ, 下げ)"""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; f = DIR / f"{t['sheet']}{'_' + kind if kind else ''}.png"
    if not f.exists(): return None
    m = json.loads((DIR / f"{t['sheet']}.json").read_text("utf8")); im = Image.open(f).convert("RGB"); w = im.width / m["cols"]; r = t["row"]; return np.asarray(im.crop((int(view * w), int(r * w), int((view + 1) * w), int((r + 1) * w))).resize((px, px), Image.NEAREST if kind == "parts" else Image.LANCZOS))


def frame(v, t, high=16.):
    """手本の絵と、頭のてっぺん（髪の厚み high mm を足した所）とあごがそろうカメラ"""
    m = json.loads((DIR / f"{t['sheet']}.json").read_text("utf8")) if t.get("sheet") else dict(top=.0625, chin=.62); L = v.b.landmarks; c, ch = float(L["head_center"][2]), float(L["chin"][2]); up = float(v.bare.head.C[2] + v.bare.head.radius(np.array([[0, 0, 1.]]))[0]) - c + high / 1000
    H = (c + up - ch) / (m["chin"] - m["top"]); o = ch - (.5 - m["chin"]) * H; return dict(tall=H / (c - ch), drop=(c * .93 + ch * .07 - o) / (c - ch))


def compare(v, name, px=420, look="toon", views=(0, 1, 2, 3), **k):
    """上：手本、下：3D。4方向（正面・斜め・横・真後ろ）"""
    t = find(name) if isinstance(name, str) else name; v.wear(build(v.bare, t, **k)); f = frame(v, t); Y = (0, 45, 90, 180); kind = "gray" if look == "clay" else None; a = [art(t, i, px, kind) for i in views]; b = [v.draw(Y[i], 0, px, look=look, **f) for i in views]; return np.concatenate([np.concatenate([x if x is not None else np.full((px, px, 3), 255, np.uint8) for x in a], 1), np.concatenate(b, 1)])


def gallery(v, names=None, px=380, cols=4, yaw=35., fine=.55):
    """見本を1枚に並べる。斜め前と真後ろを1組にする。fine は髪の絵の細かさ（1 で本番と同じ。小さい一覧なので、粗くして速く描く）"""
    from . import paint
    was = paint.PX, paint.PY; paint.PX, paint.PY = was[0] * fine, was[1] * fine
    try: return _gallery(v, names, px, cols, yaw)
    finally: paint.PX, paint.PY = was


def _gallery(v, names, px, cols, yaw):
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    S = files(); L = names or list(S); f = font(22, True); T = []
    for n in L:
        t = find(n); v.wear(build(v.bare, t)); long = t["length"] < -330; k = dict(tall=8.6, drop=2.3) if long else dict(tall=5.2, drop=.62); im = Image.fromarray(np.concatenate([v.draw(yaw, 0, size=(int(px * .72), px), **k), v.draw(180 - 25, 0, size=(int(px * .72), px), **k)], 1)); o = Image.new("RGB", (im.width, px + 36), "white"); o.paste(im, (0, 36)); ImageDraw.Draw(o).text((8, 4), t["name"], fill="#222222", font=f); T.append(np.asarray(o))
    T += [np.full_like(T[0], 255)] * (-len(T) % cols); return np.concatenate([np.concatenate(T[i:i + cols], 1) for i in range(0, len(T), cols)])


def put(project, **q):
    """設定画のシートがまだ無い作品へ、見本の髪を付ける（hair.json を書く。前の hair.json は hair_前.json に残す）。シートがあれば None を返すので、髪の作業台で付ける"""
    from .. import graphics, portable, see
    from ..stage import Stage
    from . import data
    from .desk import _bare
    f = Path(project).resolve(strict=True)
    if f.is_file() and f.name == "project.json":
        f = f.parent
    source = f / "project.json"
    if not source.is_file():
        raise ValueError(f"作品のフォルダか project.json を指定してください（{project}）")
    if any(p.with_suffix(".png").exists() and '"cams"' in p.read_text("utf8") for p in (f / "design").glob("*.json")): return None
    path, backup = f / "hair.json", f / "hair_前.json"
    sources = {source: source.read_bytes()}
    state, previous = portable.snapshot_output(path)
    files, before = {}, {}
    if previous is not None:
        # 壊れた原本で読み直せる控えを置き換えない。控えには整形前の内容をそのまま使う。
        data.normalize(graphics.read_for_save(previous.decode("utf-8-sig")))
        before[backup], prior = portable.snapshot_output(backup)
        if prior is not None:
            data.normalize(graphics.read_for_save(prior.decode("utf-8-sig")))
        files[backup] = previous
    before[path] = state
    template = find(q["name"])
    b = Stage(see._board_spec(f, None, None), f, world=False, plan_only=True, detail="元").base
    doc = build(_bare(b), template, q.get("length"), q.get("color"), q.get("seed"), q.get("way"))
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data.normalize(graphics.read_for_save(text))
    files[path] = text.encode("utf8")
    portable.save_documents(files, before, sources)
    result = {"髪型": template["name"], "束": len(doc["locks"]), "書いた所": str(path)}
    if previous is not None:
        result["前の髪"] = str(backup)
    return result


def report(names=None, project=None, out=None):
    """命令 halo hair --styles の答え"""
    S = files(); L = [find(n)["name"] for n in names or ()]
    if not out: return {"髪型": {n: f"{'・'.join(t.get('tags', []))}（毛先 {t['length']} mm、{t['color']}）" for n, t in S.items() if not L or n in L}, "使い方": "halo hair projects/<名前> --style <髪型> --length <あご・肩・胸・腰> --color #rrggbb"}
    from PIL import Image
    v = View(project or "projects/sample"); a = np.concatenate([compare(v, n) for n in L]) if L else gallery(v); Path(out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(a).save(out); return {"絵": str(out), "髪型": L or list(S)}
