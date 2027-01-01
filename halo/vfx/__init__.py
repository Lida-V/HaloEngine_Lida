# Copyright (c) 2026 Lida
"""VFX設計値とCLI。描画・画像ライブラリは使用時だけ読む。"""
import json
import math
import re
from pathlib import Path

CLASSIC = ("crescent", "pyre", "tide")
PRESETS = CLASSIC + ("seal", "impact", "wisp", "bud", "pierce", "moonwing", "frost", "bolt", "iai", "shroud",
                     "sakura", "blast", "gale", "aura", "ray", "volley","slash","aether")
ART = Path(__file__).parent / "presets" / "art"
COMMON = dict(start=(0, 120), life=(.01, 30), origin=3, opacity=(0, 1), glow=(0, 3), soft=(0, 5))
FIELDS = {
    "stroke": dict(width=(.0001, 2), branches=(0, 16), rays=(1, 16), tilt=3,
                   jitter=(0, 1), warp=(0, 2), scroll=(-100, 100), dissolve=(0, 1),
                   draw_in=(.001, 30), flicker=(0, 60), seed=(0, 2**32-1),
                   branch_length=(0,1), spin=(-1440,1440), depth=(0,1),
                   trace=(.02,10), rough=(0,1)),
    "shell": dict(radius=(.001, 30), growth=(0, 1), tilt=3, stretch=3, rim=(0, 1),
                  warp=(0, .8), scroll=(-100, 100), dissolve=(0, 1)),
    "particles": dict(count=(1, 4096), emit=(0, 30), radius=(0, 10), velocity=3,
                      speed=(0, 100), lift=(0, 100), gravity=3, wind=3, drag=(0, 30),
                      floor=(-100, 100), bounce=(0, 1), friction=(0, 1), swirl=(-50, 50),
                      width=(.0001, 2), trail=(0, 24), star=(0, 1), flow=(0, 30), follow=(0, 1)),
    "arc": dict(radius=(.001, 30), width=(.0001, 5), tilt=3, sweep=(-720, 720),
                angle=(-720, 720), spin=(-1440, 1440), growth=(0, 1), jagged=(0, 1),
                draw_in=(.001, 30), sides=(3, 32)),
    "gas": dict(cells=(16, 64), span=(.1, 20), emit=(.001, 30), radius=(.001, 5),
                velocity=3, lift=(0, 100), swirl=(-50, 50), cooling=(0, 30),
                density=(.001, 100), bands=(0, 12), turbulence=(0, 100)),
}
for kind in ("arc","stroke","shell"):
    FIELDS[kind]["up"] = 3
for kind in ("arc","stroke"):
    FIELDS[kind]["draw_out"] = (.001,30)
FIELDS["body"] = {}
FIELDS["shell"].update(cover=(0,1),sector=(.01,360),angle=(-720,720))
FIELDS["particles"].update(star_axis=3,star_aspect=(.1,12),seed=(0,2**32-1))
TOP = dict(seed=(0, 2**32-1), fps=(1, 120), frames=(1, 512), columns=(1, 64),
           size=(32, 2048), target=3, height=(.01, 100), yaw=(-360, 360), pitch=(-89, 89))
INTS = {"seed", "fps", "frames", "columns", "size", "count", "trail", "cells", "bands", "sides",
        "branches", "rays", "step"}


def number(v, lo, hi):
    return type(v) in (int, float) and lo <= v <= hi and math.isfinite(v)


def fields(d, spec, extra, path):
    if not isinstance(d, dict) or set(d) - set(spec) - set(extra):
        raise ValueError(f"{path} 項目を確認してください {set(d)-set(spec)-set(extra) if isinstance(d,dict) else d}")
    for k, limits in spec.items():
        if k not in d:
            continue
        v = d[k]
        if limits == 3:
            ok = isinstance(v, list) and len(v) == 3 and all(number(x, -1000, 1000) for x in v)
        else:
            ok = number(v, *limits) and (k not in INTS or type(v) is int)
        if not ok:
            raise ValueError(f"{path}.{k} 範囲 {limits}、指定 {v}")


def check_curve(keys, limit, path):
    if not isinstance(keys, list) or not 1 <= len(keys) <= 256:
        raise ValueError(f"{path} は [秒,値] の配列")
    last = -1
    for pair in keys:
        if (not isinstance(pair,list) or len(pair)!=2 or not number(pair[0],0,512)
                or pair[0]<=last or not number(pair[1],*limit)):
            raise ValueError(f"{path} は秒数の昇順、値の範囲は {limit}")
        last = pair[0]


def backdrop(d, path):
    if "backdrop" in d and d["backdrop"]!="auto" and not number(d["backdrop"],0,1):
        raise ValueError(f"{path}.backdrop は 0（暗い背景）〜1（白い背景）か auto")


def sheet_fits(n, c, s):
    """コマ数・列数・1コマの辺が範囲内と分かった後に呼ぶ。"""
    return n % c == 0 and max(c, n // c) * s <= 8192 and n * s * s <= 32 * 1024**2


def check_layer(q, path, names):
    """描画部品の読込前に、層の種類・名前・表示・色を確認する。"""
    if not isinstance(q, dict) or q.get("type") not in tuple(FIELDS):
        raise ValueError(f"{path}.type は {' / '.join(FIELDS)}")
    name = q.get("name")
    if not isinstance(name, str) or not name.strip() or name in names or type(q.get("enabled", True)) is not bool:
        raise ValueError(f"{path} 固有のnameと真偽値のenabledが必要です")
    names.add(name)
    colors = q.get("colors")
    if not isinstance(colors, list) or not 2 <= len(colors) <= 12 or not all(
            isinstance(x, str) and re.fullmatch("#[0-9a-fA-F]{6}", x) for x in colors):
        raise ValueError(f"{path}.colors は #RRGGBB を2〜12個")


def validate(d):
    fields(d, TOP | dict(step=(1,12), depth_slices=(2,64)), ["layers","clock","particle_backend","fluid_backend","depth_sort","light","parts","backdrop","controls","line"], "vfx")
    backdrop(d, "vfx")
    if "line" in d and not (isinstance(d["line"],list) and len(d["line"])==2 and all(isinstance(p,list) and len(p)==3 and all(number(x,-100,100) for x in p) for p in d["line"])
                            and math.dist(*d["line"])>.05):
        raise ValueError("line は、端から端までの [[x,y,z],[x,y,z]]")
    if "light" in d:
        from .light import check
        check(d["light"], "vfx.light")
    if type(d.get("depth_sort",False)) is not bool:
        raise ValueError("depth_sort は真偽値")
    if "depth_slices" in d and (type(d["depth_slices"]) is not int or not d.get("depth_sort")):
        raise ValueError("depth_slices は整数。depth_sort を true にして指定")
    if d.get("fluid_backend","cpu") not in ("cpu","cuda","auto"):
        raise ValueError("fluid_backend は cpu / cuda / auto")
    if set(TOP) - set(d):
        raise ValueError(f"vfx 必須項目 {sorted(set(TOP)-set(d))}")
    n, c, s = d["frames"], d["columns"], d["size"]
    if "clock" in d:
        check_curve(d["clock"], (0,n/d["fps"]), "clock")
        if any(b[1]<a[1] for a,b in zip(d["clock"],d["clock"][1:])):
            raise ValueError("clock の効果時刻は単調増加または停止")
    if d.get("particle_backend","cpu") not in ("cpu","cuda","auto"):
        raise ValueError("particle_backend は cpu / cuda / auto")
    if not sheet_fits(n, c, s):
        from .recipes import grid
        good = grid(d, n) if n<=512 else None
        why = f"frames {n} は columns {c} で割り切れません" if n % c else f"シートが大きすぎます（各辺8192px、全体32M画素まで）。今は {c*s}×{math.ceil(n/c)*s}"
        raise ValueError(why+(f"。frames={good['frames']}・columns={good['columns']}・size={good['size']} なら収まります" if good else ""))
    if not isinstance(d.get("layers"), list) or not 1 <= len(d["layers"]) <= 64:
        raise ValueError("layers は1〜64個")
    gas = False
    names = set()
    for i, q in enumerate(d["layers"]):
        path = f"layers[{i}]"
        check_layer(q, path, names)
        kind = q["type"]
        extra = ["name","type","colors","enabled","keys","curves","muted","light","refract","material","model","shadow","off","group","role","drape","gust"]
        if not isinstance(q.get("off",{}),dict):
            raise ValueError(f"{path}.off は外した部品の控え")
        if not isinstance(q.get("group",""),str):
            raise ValueError(f"{path}.group は、まとめて動かす層に付ける名前")
        if "role" in q:
            from .parts import ROLES
            if q["role"] not in ROLES:
                raise ValueError(f"{path}.role は {' / '.join(ROLES)}")
        if "model" in q:
            from .model import check
            check(q, path)
        if "material" in q:
            from .material import check
            check(q["material"], kind, path+".material")
        if "shadow" in q and ("model" not in q or not number(q["shadow"],0,1)):
            raise ValueError(f"{path}.shadow は立体の粒（model）の影の濃さ 0〜1")
        if "light" in q:
            from .light import check
            check(q["light"], path+".light")
        if "drape" in q or "gust" in q:
            from .land import check
            check(q, path)
        if "refract" in q:
            from .refract import check
            check(q["refract"], kind, path+".refract")
        if kind=="gas" and q.get("soft"):
            raise ValueError(f"{path}.soft は気体には不要です。奥行きの所で止まります")
        if kind in ("arc","stroke","shell"):
            extra.append("orient")
            if "orient" in q and (q["orient"]!="path" or "keys" not in q):
                raise ValueError("orient は path、位置の keys が必要です")
        if kind in ("arc","stroke"):
            extra.append("erase_from")
            if q.get("erase_from","start") not in ("start","end"):
                raise ValueError("erase_from は start / end")
        if kind=="particles":
            from .emit import KEYS
            extra.extend(KEYS)
            extra.append("star_velocity")
            if type(q.get("star_velocity",False)) is not bool or (q.get("star_velocity") and "star_axis" in q):
                raise ValueError("star_velocity は真偽値、star_axis と併用不可")
        if kind=="body":
            from . import body
            extra += body.KEYS
            body.check(q, path)
            if any(k in q for k in ("keys","curves","soft","material","refract")):
                raise ValueError(f"{path} 体の効果に keys・curves・soft・material・refract は使えません")
        if kind=="gas":
            extra.append("jets")
            jets = q.get("jets",[])
            if not isinstance(jets,list) or len(jets)>64:
                raise ValueError(f"{path}.jets は64件まで")
            for jet in jets:
                fields(jet,dict(t=(0,30),duration=(.001,30),radius=(.001,10),
                                at=3,velocity=3,dye=(0,1)),[],path+".jets")
                if not {"t","duration","at","velocity","radius"} <= jet.keys():
                    raise ValueError("jets に t,duration,at,velocity,radius が必要です")
        if kind == "stroke":
            points = q.get("points")
            if (not isinstance(points,list) or not 2 <= len(points) <= 512 or
                    any(not isinstance(p,list) or len(p)!=3 or
                        not all(number(x,-100,100) for x in p) for p in points)
                    or any(a==b for a,b in zip(points,points[1:]))):
                raise ValueError(f"{path}.points は隣同士が異なるXYZを2〜512点")
            extra += ["points", "smooth"]
            if type(q.get("smooth", False)) is not bool:
                raise ValueError(f"{path}.smooth は真偽値")
        from .recipes import widest                        # 写実の連番は、1枚で技の全体を描くので広い
        fields(q, COMMON | FIELDS[kind] | (dict(width=(.0001, widest(q))) if kind == "particles" else {}), extra, path)
        for key in ("up","star_axis"):
            if key in q and not any(q[key]):
                raise ValueError(f"{path}.{key} はゼロ以外の方向")
        if type(q.get("muted",False)) is not bool:
            raise ValueError(f"{path}.muted は真偽値")
        if "stretch" in q and min(q["stretch"])<=0:
            raise ValueError(f"{path}.stretch は各軸を正にしてください")
        curves = q.get("curves", {})
        if not isinstance(curves,dict):
            raise ValueError(f"{path}.curves は項目ごとの配列")
        for field, keys in curves.items():
            if field in ("tilt_x","tilt_y","tilt_z") and "tilt" in FIELDS[kind]:
                check_curve(keys,(-3600,3600),path+".curves."+field)
                continue
            if field not in ({"glow","opacity"} | ({"width","radius","warp","dissolve","rim","cover","sector","angle"}
                    & FIELDS[kind].keys() if kind in ("arc","stroke","shell") else set())):
                raise ValueError(f"{path}.curves.{field} は未対応")
            check_curve(keys,(COMMON | FIELDS[kind])[field],path+".curves."+field)
        if q.get("follow") and "keys" not in q:
            raise ValueError(f"{path}.follow には移動のkeysが必要です")
        if "keys" in q:
            keys = q["keys"]
            if kind == "gas" or not isinstance(keys, list) or not keys:
                raise ValueError(f"{path}.keys は粒子・弧の位置キー配列")
            last = -1
            for a in keys:
                if not isinstance(a, list) or len(a) != 4 or not all(number(x, -1000, 1000) for x in a) or a[0] < 0 or a[0] <= last:
                    raise ValueError(f"{path}.keys は [秒,x,y,z] を昇順で指定")
                last = a[0]
        if q.get("enabled", True):
            if kind == "gas":
                if gas:
                    raise ValueError("gas は1作品に1層まで")
                gas = True
    if not gas and any(q.get("flow") and q.get("enabled", True) for q in d["layers"]):
        raise ValueError("flow に有効な gas が必要です")
    from .emit import check, KEYS
    if any(k in q for q in d["layers"] for k in KEYS):
        check(d)
    if "parts" in d:
        from .parts import check as split
        split(d["parts"], d["layers"])
    if "controls" in d:
        from .catalog import check_controls
        check_controls(d)
    return d


def read(source):
    if source in PRESETS:
        p = (Path(__file__).parent if source in CLASSIC else ART) / (source + ".json")
    else:
        p = Path(source)
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    if isinstance(data,dict) and "nodes" in data:
        from .compose import assemble
        return assemble(data)
    from .solid import settle
    return validate(settle(data,p.parent))


def check_cue(q):
    """配布前にも使う配置の検査。描画やシミュレーションを読み込まない。"""
    fields(q, dict(t=(-30, 120), seconds=(.001, 120), at=3, scale=(.001, 100), light=(0, 20), shadow=(0, 1), reach=(.3, 4), swing=(1, 99)), ["source", "anchor", "loop","ground","crater","demolition","backdrop","accent","from","to","on","leave"], "vfx")
    backdrop(q, "vfx")
    if type(q.get("ground", True)) is not bool:
        raise ValueError("vfx.ground は、地面に沿わせるなら true、平らなままなら false")
    if type(q.get("loop", False)) is not bool:
        raise ValueError("vfx.loop は真偽値")
    if not isinstance(q.get("source"), str) or not q["source"] or not isinstance(q.get("anchor", ""), str):
        raise ValueError("vfx.source にプリセット名かJSON、anchor に目印名を指定")


def cues(items):
    if not isinstance(items, list):
        raise ValueError("vfx は配列")
    for q in items:
        check_cue(q)
        from .tie import check as tied
        tied(q)
        if "accent" in q:
            from .finish import ACCENTS
            v = q["accent"]
            if not isinstance(v, list) or not v or any(k not in ACCENTS for k in v) or len(set(v)) != len(v):
                raise ValueError(f"vfx.accent は {', '.join(ACCENTS)} の並び（例：[\"impact\",\"kanada\"]）")
            if any(q.get(k) for k in ("loop","anchor","from","on")):
                raise ValueError("vfx.accent は、固定位置で1回だけ出す効果に指定。動く物へつないだ効果では、カットの fx に impact・kanada・rush を時刻と場所つきで書いてください")
        if "seconds" in q and ("demolition" in q or "crater" in q):
            raise ValueError("vfx.seconds は demolition・crater と併用できません")
        if "demolition" in q:
            from .fracture import design
            design(q["demolition"])
            if q.get("anchor") or q.get("loop") or "crater" in q:
                raise ValueError("demolition は固定位置の単発で、crater とは別の場面に指定")
        if "crater" in q:
            fields(q["crater"],dict(delay=(0,120),duration=(.01,30),radius=(.1,3),
                                    depth=(.001,2),seed=(0,2**32-1),cracks=(0,24)),[],"vfx.crater")
            if type(q["crater"].get("cracks",8)) is not int or q.get("anchor") or q.get("loop"):
                raise ValueError("crater は固定位置の単発、cracks は整数")
    return items


def register(add):
    p = add("vfx", run, "立体粒子、流体、斬撃の制作・透過シート出力", False)
    p.add_argument("source", help="new / recipes / modules / guide / list / compose / materials / プリセット名 / 作品JSON")
    p.add_argument("word", nargs="?", help="guide で探す言葉。例 vfx guide 追尾")
    p.add_argument("--prompt", help="compose 用の日本語指示")
    p.add_argument("--revert", help="changes.json に記録した調整を取り消す")
    p.add_argument("--particles",choices=["cpu","cuda"],help="3D再生用の粒子軌道の事前計算")
    p.add_argument("--lock-particles",action="store_true",help="今の散り方を保ち、粒子の乱数を層ごとに固定")
    p.add_argument("--fluid",choices=["cpu","cuda"],help="ライブ再生の立体流体を逐次CUDA計算")
    p.add_argument("--crater",action="store_true",help="--live で破壊可能な地面を置く")
    p.add_argument("--demolition",action="store_true",help="作品JSONの破砕と地下室を --live で確認")
    p.add_argument("--search", help="list から作品名・タグ・操作名で絞り込み")
    p.add_argument("--adjust", "--set", action="append", default=[], help="外周の半径を1.3倍 / 層名.項目=JSON値（複数可）")
    p.add_argument("--add", action="append", default=[], metavar="ひな形:項目=値,…", help="ひな形を足す。例 霧:色=緑,大きさ=1.4,開始=0.2,場所=0/0/1（複数可。一覧は vfx recipes）")
    p.add_argument("--module", action="append", default=[], metavar="層:部品", help="部品を足す。外すときは 層:-部品（複数可。一覧は vfx modules）")
    p.add_argument("--drop", action="append", default=[], metavar="層", help="層を消す")
    p.add_argument("--path", action="append", default=[], metavar="層:道:項目=値,…", help="層を道に沿って動かす。例 embers:らせん:半径=0.9,高さ=2.3,回転=1.5,秒=1.2")
    p.add_argument("--copy", action="append", default=[], metavar="層=新しい名前", help="層を複製")
    p.add_argument("--rename", action="append", default=[], metavar="層=新しい名前", help="層の名前を変える")
    p.add_argument("--order", action="append", default=[], metavar="層=+1", help="描く順を動かす。＋で手前、－で奥")
    p.add_argument("--grade", help="主役のひな形に、予兆・当たり・余韻・空気までそろえて付ける。控えめ / 標準 / 必殺技 / なし。compose は書かなくても標準")
    p.add_argument("--fit", action="store_true", help="中身に合わせて、写す中心・高さ・全体の長さを決め直す")
    p.add_argument("--recolor", action="append", default=[], metavar="[層=]色", help="全体か1つの層を、1色から塗り直す")
    p.add_argument("--style", help="画風を替える。セル / ソフト / ゲーム（日光で陰影の付く煙と炎、細い光の筋。new・compose では、作る時からこの質感にする）")
    p.add_argument("--against", metavar="作品JSON", help="--look で上の段に並べる前の版")
    p.add_argument("--layer", metavar="層か種類", help="vfx modules の絞り込み。particles / arc / stroke / shell / gas")
    p.add_argument("--repair", action="store_true", help="検査で見つかった不具合のうち、値で直せる物を直す")
    p.add_argument("--out", help="出力フォルダ")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--info", action="store_true", help="調整先と変更差分を保存せず表示")
    mode.add_argument("--init", action="store_true", help="編集用JSONだけ新規作成")
    mode.add_argument("--parts", action="store_true", help="要素ごとの分解図 parts.png と点検表 parts.json を --out へ")
    mode.add_argument("--check", action="store_true", help="不具合を、層・時刻・理由・直し方つきで返す。--out で図も")
    mode.add_argument("--look", action="store_true", help="時刻順の絵を正面・横・昼で1枚 look.jpg に。数秒で終わる。--against で前の版と並べる")
    p.add_argument("--on", metavar="作品フォルダ", help="--look に、その作品の人物へ付けた姿 on.jpg も足す。体の効果はこれで見る。例 projects/lida")
    mode.add_argument("--live", action="store_true", help="専用エンジンの3D窓で再生。Bで遮蔽板")
    p.add_argument("--size", type=int, help="1コマの辺の画素数")
    p.add_argument("--yaw", type=float)
    p.add_argument("--pitch", type=float)
    p.add_argument("--sequence", action="store_true", help="透過PNG連番も保存")
    p.add_argument("--movie", action="store_true", help="確認用MP4も保存")
    mode.add_argument("--edit", action="store_true", help="対話式の編集机を開く")


def rework(d, a):
    """層と部品の増減。--add → --drop → --copy → --rename → --module → --path → --order の順"""
    from . import recipes, route, stack
    pair = lambda x, sep="=": [v.strip() for v in x.partition(sep)[::2]]
    for x in a.add:
        name, k = recipes.graded(*recipes.read_row(x), a.grade)
        d = recipes.fit(stack.insert(d, recipes.make(name, **k))[0])
    for x in a.drop:
        for name in stack.pick(d, x):
            d = stack.delete(d, name)
    for x in a.copy:
        d = stack.copy(d, *pair(x))
    for x in a.rename:
        d = stack.rename(d, *pair(x))
    for x in a.module:
        name, _, key = x.rpartition(":")
        if not name or not key.strip("-"):
            raise ValueError(f"--module {x!r} は 層:部品、外すときは 層:-部品")
        for one in stack.pick(d, name):
            d = stack.remove(d, one, key[1:]) if key.startswith("-") else stack.add(d, one, key)
    for x in a.path:
        name, way = pair(x, ":")
        d = recipes.fit(route.lay(d, stack.pick(d, name), route.read(way)))
    for x in a.order:
        name, step = pair(x)
        if not re.fullmatch(r"[+-]?\d+", step):
            raise ValueError(f"--order {x!r} は 層=+1 か 層=-1")
        d = stack.move(d, name, int(step))
    return d


def run(a):
    if a.lock_particles and (a.demolition or a.source in ("materials","list")):
        raise ValueError("--lock-particles は粒子を含む効果に指定してください")
    if a.demolition:
        if (not (a.live or a.info) or a.crater or a.revert or a.prompt or a.out
                or a.particles or a.fluid or a.size or a.yaw is not None or a.pitch is not None):
            raise ValueError("vfx 作品JSON --demolition (--live / --info) [--adjust 強度=値] で指定")
        from .fracture import inspect_project
        return inspect_project(Path(a.source),a.adjust,a.live)
    if a.crater and not a.live:
        raise ValueError("--crater は --live の確認用です。作品では配置に crater を指定")
    from .catalog import search, describe, adjust, differ, revert
    graph, blank = None, not a.add
    if a.prompt is not None and a.source!="compose":
        raise ValueError("--prompt は vfx compose で指定")
    if getattr(a, "word", None) and a.source != "guide":
        raise ValueError(f"{a.word!r} は読めません。探す言葉を続けて書けるのは vfx guide だけです")
    if a.source=="materials":
        if not a.out or a.live or a.edit or a.init or a.adjust or a.info or a.revert:
            raise ValueError("materials --out 出力先 [--size 512] で指定")
        if a.size is not None and not 32<=a.size<=2048:
            raise ValueError("素材の辺は32〜2048")
        from .geometry import materials
        return materials(a.out,a.size or 512)
    if a.source == "recipes":
        from .recipes import listing, HUES, USAGE
        from .route import USE
        return dict(recipes=listing(), colors=list(HUES), items=USAGE, path=USE, write="霧:色=緑,差し色=紫,大きさ=1.4,量=2,開始=0.2,長さ=1.5,場所=0/0/1")
    if a.source == "modules":
        from .stack import MODULES
        return dict(modules=[dict(id=m.id, title=m.title, group=m.group, layers=list(m.kinds), base=m.base,
                                  needs=list(m.needs), clash=list(m.clash), fields=[f.spec() for f in m.fields]) for m in MODULES if not a.layer or a.layer in m.kinds or a.layer in (m.id, m.title)],
                    write="--set 層.項目=値（JSON）/ 層.項目=1.3倍 / 層.項目+=0.2。層の所は jet_*,ring やひな形の名前でもよい。全体は --set height=6。--module 層:部品 で足し、層:-部品 で外す")
    if a.source == "guide":                               # VX38 参考。検査には使わない
        from .guide import find
        return find(getattr(a, "word", None) or a.search or "")
    if a.source == "list":
        if a.adjust or a.live or a.edit or a.init or a.out:
            raise ValueError("list は検索専用です")
        return dict(presets=search(a.search or ""))
    if a.search is not None:
        raise ValueError("--search は vfx list で使います")
    from .finish import looking
    game = a.style if a.style in ("ゲーム", "リアル") and a.source in ("new", "compose") else None
    if a.source == "compose":
        if not a.prompt:
            raise ValueError("compose --prompt で指示を指定してください")
        from .compose import assemble, prompt
        with looking(game):
            graph = prompt(a.prompt, a.grade)
        d = assemble(graph)
    elif a.source == "new":
        from . import recipes
        # 画面で作り始めるときは、何も書かなくてよい
        with looking(game):
            d = recipes.new([recipes.graded(*recipes.read_row(x), a.grade) for x in a.add or (["きらめき"] if a.edit else [])])
        a.add = []
    elif a.live and a.source == "-":
        import sys
        d = validate(json.loads(sys.stdin.buffer.read()))
    else:
        d = read(a.source)
    original = d
    d = d | {k: getattr(a, k) for k in ("size", "yaw", "pitch") if getattr(a, k) is not None}
    if a.particles:
        d["particle_backend"]=a.particles
    if a.fluid:
        d["fluid_backend"]=a.fluid
    if graph:
        graph.update({k:v for k,v in d.items() if k!="layers"})
    validate(d)
    if a.revert:
        d = revert(d,json.loads(Path(a.revert).read_text(encoding="utf-8-sig")))
    from . import stack
    d = rework(d, a)
    d, changes = adjust(d, a.adjust)
    edited = a.source in ("new","compose") or any((a.add,a.drop,a.module,a.path,a.copy,a.rename,a.order,a.adjust,a.recolor,a.style,a.fit,a.repair,a.revert))
    for x in a.recolor:
        from .recipes import recolor
        name, _, color = x.rpartition("=")
        old, d = d, recolor(d, color, stack.pick(d, name) if name else None)
        changes = changes+differ(old, d)
    if a.style and not game:
        from .recipes import style
        old, d = d, style(d, a.style)
        changes = changes+differ(old, d)
    if a.fit or a.source in ("new","compose") and any("role" in q for q in d["layers"]) and not any(x.startswith(("height","target","frames")) for x in a.adjust):
        from .review import frame
        old, d = d, frame(d)
        changes = changes+[dict(layer="全体", field=k, before=old[k], after=d[k]) for k in ("target","height","frames","columns","size") if old[k]!=d[k]]
    if a.repair:
        from .review import repair
        d, done, left = repair(d)
        changes = changes+[dict(repair=x) for x in done]
        if not (a.out or a.live or a.edit or a.check):
            return dict(design=d, repaired=done, left=left["issues"])
    if a.lock_particles:
        from .catalog import lock_particles
        d, locked = lock_particles(d)
        changes.extend(locked)
    if a.info:
        return dict(**describe(d), changes=changes, whole={k:v for k,v in d.items() if k not in ("layers","parts","controls")},
                    timing=[dict(layer=q["name"],group=q.get("group",""),start=q.get("start",0),life=q.get("life",1),
                                 emit=q.get("emit",0)) for q in d["layers"]])
    if a.check:
        from .review import check, sheet
        r = check(d, pictures=bool(a.out), advice=True)
        if a.out:
            from .bake import save
            out = Path(a.out)
            sheet(d, out/"check.jpg", r)
            r.pop("pictures", None)
            save(out/"check.json", r)
            if edited:
                save(out/"effect.json", d)
                r["saved"] = str(out/"effect.json")
        elif edited:
            r["note"] = "変えた設計は保存していません。--out を付けると effect.json に残ります"
        return r | dict(changes=changes)
    if a.on and not a.look:
        raise ValueError("--on は --look と一緒に使います")
    if a.look:
        if not a.out:
            raise ValueError("--look には --out が必要です")
        from .bake import save
        from .review import look
        r = look(d, Path(a.out)/"look.jpg", read(a.against) if a.against else None)
        if a.on:
            from .body import on
            r["on"] = on(d, a.on, Path(a.out)/"on.jpg")
        elif any(q["type"]=="body" for q in d["layers"]):
            r["note"] = "体に掛ける層は、この絵には写りません。--on 作品フォルダ を付けると、人物に付けた姿を on.jpg に出します"
        save(Path(a.out)/"look.json", r)
        if edited:
            save(Path(a.out)/"effect.json", d)
            r["saved"] = str(Path(a.out)/"effect.json")
        return r | dict(changes=changes)
    if a.against:
        raise ValueError("--against は --look と一緒に使います")
    if a.parts:
        if not a.out:
            raise ValueError("--parts には --out が必要です")
        from .bake import save
        from .parts import sheet
        r = sheet(d,Path(a.out)/"parts.png",a.source)
        save(Path(a.out)/"parts.json",r)
        return r
    if a.live:
        from .preview import show
        return show(d,crater=a.crater)
    if not a.out:
        raise ValueError("--out で保存場所を指定してください")
    from .bake import save, bake
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    if a.init and any((out/name).exists() for name in ("effect.json","changes.json","graph.json")):
        raise ValueError("初期化には別の出力先を指定してください")
    if graph:
        save(out/"graph.json",graph,new=a.init)
    if changes:
        save(out/"changes.json",changes,new=a.init)
    if a.init:
        save(out/"effect.json", d, new=True)
    elif a.edit:
        from .desk import edit
        edit(d, out, original, a.source=="new" and blank)
    else:
        return bake(d, out, a.movie, a.sequence) | dict(changes=changes)
    return dict(out=str(out), changes=changes)
