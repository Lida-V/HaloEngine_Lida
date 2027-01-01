# Copyright (c) 2026 Lida
"""つやを重ねるアニメ塗り。トゥーンの上に、髪の天使の輪・束のつや・色のついた縁の光・革やサテンの光・透ける花・光る瞳を足す。

作品に luster.json を置くと、静止画・動画・ゲームのトゥーン（look.preset "toon"）に掛かる。写実・無地には掛からない。
  "gloss"                                                       見本の値をそのまま使う
  {"style": "gloss", "amount": 0.8,                             全体の強さ 0〜1.5
   "tone": "own",                                               光の色みの選び方（下）
   "hair": {"ring": "#8fd8ff", "ring_width": 0.06},             種類ごとに変える
   "parts": {"胴着": {"coat": 0.9, "rough": 0.25}}}             部品か材質の名前（一部でもよい）で変える

  python -m halo.shade.luster projects/lida --out 図.png        つやなし・ありを、同じ向きで上下に並べる
      --yaw 0 40 180  --near 顔|上半身|全身  --light 0 60 180   光をまわした図　--set hair.ring=#ffd0e8 cloth.coat=.8　試す値　--save luster.json に書く
  python -m halo.shade.luster --keys                            種類と項目の一覧

種類は skin hair cloth metal gem flower wing trim eye（分け方は halo/vfx/skin.py の kind。材質の Material.glow で指定できる）。項目は KEYS。
tone は、輪・縁の光・照り返し・影・内蔵のマットキャップの色みを、何から取るか（tones.py）
  "own"      そのキャラクターの髪と服の影の色み（既定）     "accent"   石・瞳・花など、いちばん鮮やかな差し色
  "#rrggbb"  この色                                       "style"    STYLES に書いた色のまま（青緑と紫）
色は "#rrggbb"。種類や部品に書いた色は、そのまま使う。"style" の色は、明るい材質では自動で淡くする（白い髪や服を染めないため）。肌の影は、指定しなければ材質が持つ色のまま。
計算は engine/shaders.hlsl の lusterShade。値は材質の定数の空いた枠で、マットキャップは粗さの画像の枠で渡すので、DLL は変わらない。写実の値には触れず、写実・無地へ切り替えても混ざらない"""
import copy, json, re
from pathlib import Path
import numpy as np
from . import matcap, tones

CODE = dict(skin=1, hair=2, cloth=3, trim=3, metal=4, gem=5, flower=6, wing=6, eye=7)
KEYS = dict(
    rim=("色", "縁の光の色"), rim_amount=(0, 3, "縁の光の強さ"), rim_width=(.02, 1, "縁の光の広さ"),
    coat=(0, 3, "つやの強さ"), rough=(.02, 1, "つやの広がり。小さいほど鋭い"), coat_color=("色", "つやの色"), second=("色", "2つ目の反射の色（下や横からの照り返し）"),
    ring=("色", "天使の輪の色"), ring2=("色", "輪の外側と、2本目の輪の色"), ring_height=(-1, 1, "輪の高さ。0 は光の来る高さ、正で上"), ring_width=(0, .5, "輪の太さ"), jag=(0, 1, "輪のギザギザ"),
    shade=("色", "影の色（元の色に掛ける）"), soft=(.005, 1, "影の境目のやわらかさ"), line=(0, 2, "輪郭線の太さの倍率"), matcap=("絵", "重ねるマットキャップ。内蔵の名前（matcap.py）か画像の場所、\"none\""), matcap_amount=(0, 3, "マットキャップの強さ"), glow=(0, 3, "光る強さ（瞳・石・花）"), clear=(0, .9, "透ける割合（花・羽）"))
COLORS = [k for k, v in KEYS.items() if v[0] == "色"]
BASE = dict(rim="#9fd4ff", rim_amount=.5, rim_width=.45, coat=.3, rough=.4, coat_color="#ffffff", second="#8a7bd8", ring="#86cfe6", ring2="#a893dc", ring_height=0., ring_width=.042, jag=.85, shade="#a9a3d6", soft=.18, line=.45, matcap="none", matcap_amount=1., glow=0., clear=0.)
STYLES = {"gloss": dict(
    skin=dict(matcap="skin", rim="#ffb9c4", rim_amount=.22, rim_width=.5, coat=.05, rough=.45, shade=None, soft=.34, line=.5),
    hair=dict(matcap="hair", matcap_amount=.8, rim="#74c9ea", rim_amount=.75, rim_width=.55, coat=.45, rough=.32, coat_color="#e8f2ff", second="#7f6fd6", shade="#8c93dc", soft=.30, line=.35),
    cloth=dict(matcap="satin", matcap_amount=.8, rim="#c9b2f2", rim_amount=.45, rim_width=.42, coat=.55, rough=.38, second="#8f86e0", shade="#9b9bd2", soft=.24),
    trim=dict(matcap="leather", matcap_amount=.8, rim="#c9b2f2", rim_amount=.35, coat=.35, rough=.35),
    metal=dict(matcap="metal", matcap_amount=.3, rim="#dfe8ff", rim_amount=.5, coat=1., rough=.18, second="#7d8bd0", shade="#8f8fc0", soft=.2),
    gem=dict(matcap="glass", matcap_amount=.4, rim="#bfe6ff", rim_amount=.6, coat=.8, rough=.10, second="#9fd0ff", glow=.12, soft=.2),
    flower=dict(matcap="glass", matcap_amount=.6, rim="#a9e4ff", rim_amount=1.1, rim_width=.85, coat=.35, rough=.3, second="#b7a7f2", shade="#a9b6ea", soft=.5, glow=.25, line=.35, clear=.25),
    wing=dict(matcap="pearl", matcap_amount=.4, rim="#a9d8ff", rim_amount=.6, rim_width=.6, coat=.2, rough=.5, second="#b7a7f2", shade="#a7b0e4", soft=.4, glow=.1, line=.4),
    eye=dict(glow=.8))}


def _rgb(h):
    if not re.fullmatch("#[0-9a-fA-F]{6}", str(h)): raise ValueError(f"色は #rrggbb で書いてください。指定 {h!r}")
    return int(h[1:], 16)


def linear(h): c = np.array([_rgb(h) >> k & 255 for k in (16, 8, 0)]) / 255; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def normalize(q):
    """設計の "luster" → {"style", "amount", "kinds": {種類: 値}, "parts": {名前: 値}}。None・False・"off" は使わない"""
    if q in (None, False, "off", ""): return None
    q = {"style": q} if isinstance(q, str) else {} if q is True else dict(q); st = q.pop("style", "gloss"); tone = q.pop("tone", "own"); am = q.pop("amount", 1.); parts = q.pop("parts", {})
    if st not in STYLES: raise ValueError(f"luster.json の style は {'・'.join(STYLES)}。指定 {st!r}")
    if isinstance(am, bool) or not isinstance(am, (int, float)) or not 0 <= am <= 1.5: raise ValueError(f"luster.json の amount は 0〜1.5。指定 {am!r}")
    if tone not in ("own", "accent", "style"):
        try: _rgb(tone)
        except (ValueError, TypeError): raise ValueError(f"luster の tone は own・accent・style か #rrggbb。指定 {tone!r}") from None
    if bad := sorted(set(q) - set(CODE)): raise ValueError(f"luster.json に知らない種類 {'・'.join(bad)}。使えるのは {'・'.join(CODE)}")
    if not isinstance(parts, dict): raise ValueError("luster.json の parts は {名前: 値} で書いてください")
    def check(where, v):
        if not isinstance(v, dict): raise ValueError(f"luster.json の {where} は {{項目: 値}} で書いてください")
        for k, x in v.items():
            if k not in KEYS: raise ValueError(f"luster.json の {where} に知らない項目 {k!r}。使えるのは {'・'.join(KEYS)}")
            if KEYS[k][0] == "色":
                _rgb(x)
            elif KEYS[k][0] == "絵":
                if not isinstance(x, str): raise ValueError(f"luster.json の {where}.{k} は、内蔵の名前か画像の場所を文字で書いてください。指定 {x!r}")
            elif isinstance(x, bool) or not isinstance(x, (int, float)) or not KEYS[k][0] <= x <= KEYS[k][1]: raise ValueError(f"luster.json の {where}.{k}（{KEYS[k][2]}）は {KEYS[k][0]}〜{KEYS[k][1]}。指定 {x!r}")
        return dict(v)
    return dict(style=st, tone=tone, amount=float(am), kinds={k: check(k, v) for k, v in q.items()}, parts={k: check(k, v) for k, v in parts.items()})


def values(q, part, m):
    """材質1つの (種類の番号, 値, 書いてある項目)。つやを掛けない物は None"""
    from ..vfx.skin import kind
    if m.world or m.solid is not None or m.noise or hasattr(m, "model_maps") or m.role in ("world", "water") or not m.visible: return None
    k = kind(m)
    if k not in CODE or (m.role == "flat" and k != "eye") or m.name == "影の代理": return None
    own = dict(q["kinds"].get(k, {}))
    for n, x in q["parts"].items():
        if n in part or n in m.name: own.update(x)
    return CODE[k], {**BASE, **STYLES[q["style"]].get(k, {}), **own}, set(own)


def bright(p, i, m):
    """材質の見た目の明るさ 0〜1（画像・点の色・材質の色から）"""
    c = np.asarray(m.color[:3], float) * np.ones(3)
    if m.texture is not None: a = np.asarray(m.texture)[::16, ::16, :3].reshape(-1, 3) / 255.; c = c * np.median(a[a.sum(1) > .15] if (a.sum(1) > .15).any() else a, 0) ** 2.2
    elif m.vcol and p.col is not None: f = p.T[p.mat == i] if getattr(p, "mat", None) is not None and len(p.mats) > 1 else p.T; c = c * np.median(p.col[np.unique(f)][:, :3], 0) if len(f) else c
    return float(np.clip(c @ (.3, .5, .2), 0, 1) ** .5)


def soften(v, light):
    """明るい材質ほど、足す色を白へ、影を元の色へ寄せる"""
    v = dict(v); k = float(np.clip((light - .45) / .45, 0, 1))
    def to(h, a): c = np.array([_rgb(h) >> n & 255 for n in (16, 8, 0)], float); return "#%02x%02x%02x" % tuple(int(round(x)) for x in c + (255 - c) * a)
    for n, a in (("rim", .45), ("ring", .62), ("ring2", .45), ("second", .35), ("shade", .35)): v[n] = to(v[n], a * k)
    return v


def read(*folders):
    """作品の luster.json。先に見つかった物を使う。無ければ None"""
    for f in folders:
        p = Path(f) / "luster.json"
        if p.is_file():
            try: return dict(normalize(json.loads(p.read_text("utf8"))), folder=str(Path(f)))
            except ValueError as e: raise ValueError(f"{p}: {e}") from None
    return None


def wear(base, q, inplace=False):
    """人物の材質へ、つやの値を付ける。inplace でなければ、部品と材質の写しを作り、元の人物は変えない。描画は m.luster を読む"""
    from ..vfx.skin import kind
    q = normalize(q) if not (isinstance(q, dict) and "kinds" in q) else q; out = base if inplace else copy.copy(base); parts = {}; done = {}; tone = q["tone"] if q else "style"; who = tones.read(base) if tone != "style" else None; ab, gain = tones.pick(tone, who) if who else (None, 1.)
    for n, p in base.parts.items():
        p = p if inplace else copy.copy(p); M = []
        for i, m in enumerate(p.mats):
            v = values(q, n, m) if q else None; cap = None
            if v:
                c, w, given = v; k = kind(m); look = (who or {"mats": {}})["mats"].get((n, i)); folders = [q["folder"]] if q.get("folder") else []
                if c not in (1, 7) and look is not None: w = {**w, **{a: x for a, x in tones.dress(k, look, ab, gain, tone).items() if a not in given}}
                elif c != 1: w = {**soften(w, bright(p, i, m)), **{a: w[a] for a in given}}
                name = w["matcap"]; mid = look["mid"][1:] if look is not None else ab; vivid = look is not None and np.hypot(*mid) > (.06 if k == "metal" else .012)
                cap = None if c == 7 else matcap.tinted(name, mid if k in ("gem", "flower") and vivid else ab, gain) if look is not None and c != 1 and name in matcap.CAPS and name != "gold" and not (k == "metal" and vivid) else matcap.load("gold" if k == "metal" and vivid and "matcap" not in given else name, *folders); v = c, w
            key = (id(m), n)
            if key not in done:
                w = copy.copy(m); w.luster = None if v is None else (*v, q["amount"]); w.matcap = cap; w.ink = m.ink * (v[1]["line"] if v and v[0] != 7 else 1.); w.alpha = m.alpha * (1 - v[1]["clear"] * min(q["amount"], 1)) if v and v[0] == 6 else m.alpha; done[key] = w
            M.append(done[key])
        p.mats = M; parts[n] = p
    if not inplace: out.parts = parts
    return out


def constants(m, p, orm=-1, image=None):
    """描画の材質の値 p（40個）の空いた枠へ入れ、粗さの画像の番号を返す（トゥーンでは空いているので、マットキャップをそこへ入れる）"""
    L = getattr(m, "luster", None)
    if L is None: return orm
    c, v, am = L; C = lambda k: float(_rgb(v[k]))
    p[19] = c + 8 * (1 + round(v["jag"] * 255)) + 4096 * round(v["soft"] * 255); p[9] = v["glow"] * am
    if c == 7: return orm
    p[16:19] = C("rim"), C("coat_color"), C("second"); p[24:27] = C("ring"), C("ring2"), v["ring_height"]; p[28:31] = v["ring_width"] * min(am, 1), v["coat"] * am, v["rough"]
    p[10], p[12] = v["rim_amount"] * am, v["rim_width"]
    if v["shade"]: p[4:7] = linear(v["shade"])      # None は、材質が持つ影の色のまま（肌）
    if image is not None and orm < 0 and getattr(m, "matcap", None) is not None and (a := min(15, round(v["matcap_amount"] * am * 5))) > 0: orm = image(m.matcap, 0); p[19] += a * 2 ** 20
    return orm


NEAR = dict(顔=(1.15, 1.45), 上半身=(2.0, 1.12), 全身=(4.2, .84))


def picture(folder, q=None, yaws=(0, 40), near="顔", lights=(None,), size=(560, 640), plain=True):
    """つやなし（plain）とありを、視点と光をそろえて並べた図"""
    from .. import notes
    s = notes.Scene(folder); base = s.base; R = []; d, z = NEAR[near]
    for w in ([None] if plain else []) + [q or read(s.folder) or "gloss"]:
        s.base = wear(base, w) if w else base; s.sent = False; row = []
        for y in yaws:
            for l in lights:
                s.yaw, s.pitch, s.dist, s.target = float(y), 3., d, np.array([0., 0., z]); s.sun = (float(l), None) if l is not None else type(s).sun; s.bloom = float(s.look.get("bloom", .25)); row.append(s.draw(size, 2))
        R.append(np.concatenate(row, 1))
    return np.concatenate(R)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m halo.shade.luster", description="つやを重ねるアニメ塗り"); p.add_argument("project", nargs="?"); p.add_argument("--out"); p.add_argument("--yaw", type=float, nargs="+", default=[0, 40]); p.add_argument("--near", choices=list(NEAR), default="顔")
    p.add_argument("--light", type=float, nargs="+", help="光の向き（カメラから横へ何度）"); p.add_argument("--set", nargs="+", default=[], metavar="種類.項目=値"); p.add_argument("--amount", type=float); p.add_argument("--tone", help="own・accent・style か #rrggbb"); p.add_argument("--keys", action="store_true"); p.add_argument("--save", action="store_true"); a = p.parse_args(argv)
    if a.keys:
        print("種類：" + "・".join(CODE)); [print(f"  {k:12} {v[-1]}（{'#rrggbb' if v[0] == '色' else '名前・画像' if v[0] == '絵' else f'{v[0]}〜{v[1]}'}）") for k, v in KEYS.items()]; return 0
    if not a.project: p.error("作品のフォルダを書いてください")
    f = Path(a.project); own = f / "luster.json"; q = json.loads(own.read_text("utf8")) if own.is_file() else {"style": "gloss"}; q = {"style": q} if isinstance(q, str) else dict(q)
    for x in a.set:
        k, _, v = x.partition("="); kind, _, item = k.partition(".")
        if not item or not v: p.error(f"--set は 種類.項目=値。指定 {x!r}")
        q.setdefault(kind, {})[item] = v if v.startswith("#") or item == "matcap" else float(v)
    if a.amount is not None: q["amount"] = a.amount
    if a.tone: q["tone"] = a.tone
    normalize(q); r = dict(設定=q)
    if a.out:
        from PIL import Image
        Image.fromarray(picture(f, q, a.yaw, a.near, a.light or (None,))).save(a.out); r["図"] = a.out
    if a.save: own.write_text(json.dumps(q, ensure_ascii=False, indent=1) + "\n", "utf8"); r["保存"] = str(own)
    print(json.dumps(r, ensure_ascii=False, indent=1)); return 0


if __name__ == "__main__": raise SystemExit(main())
