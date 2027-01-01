# Copyright (c) 2026 Lida
"""時間の依存関係を解いて、単体再生可能な層の配列を作る。"""
from copy import deepcopy
import math
import re
from . import PRESETS, fields, validate, read
from .catalog import adjust, catalog

PALETTES = {
    "青白": ["#2416A8","#135CFF","#29DBFF","#BDFFFF","#FFFFFF"],
    "紫": ["#4C0F88","#9B27FD","#FD6EFF","#FFEDF9"],
    "赤": ["#930D4C","#F3201E","#FF963B","#FFF5DC"],
    "金": ["#AA3405","#FF9B23","#FFE661","#FFFFE0"],
    "緑": ["#004E75","#05CF98","#AAFF83","#F1FFFF"],
}


def assemble(graph):
    if not isinstance(graph,dict) or graph.get("format")!="halo.vfx/1":
        raise ValueError("設計の format は halo.vfx/1")
    nodes = graph.get("nodes")
    if not isinstance(nodes,list) or not 1<=len(nodes)<=64:
        raise ValueError("nodes は1〜64個")
    paths = graph.get("paths",{})
    if not isinstance(paths,dict):
        raise ValueError("paths に名前と位置キーを指定")
    by_id = {}
    for node in nodes:
        fields(node,dict(delay=(0,120), at=3,lag=(0,120)),
               ["id","after","source","layer","adjust","palette","pick","path"],"node")
        if "path" in node or "lag" in node:
            if not isinstance(node.get("path"),str) or node["path"] not in paths:
                raise ValueError("path は paths 内の名前を指定")
        name = node.get("id")
        if not isinstance(name,str) or not re.fullmatch(r"[\w-]+",name) or name in by_id:
            raise ValueError("node.id は一意の名前")
        if "after" in node and not isinstance(node["after"],str):
            raise ValueError("after に接続元のidが必要です")
        by_id[name]=node
    starts = {}
    def start(name, trail=()):
        if name not in by_id or name in trail:
            raise ValueError(f"未定義または循環する接続 {trail} → {name}")
        if name not in starts:
            node = by_id[name]
            base = start(node["after"],trail+(name,)) if "after" in node else 0
            starts[name] = base+node.get("delay",0)
        return starts[name]

    result = {k:v for k,v in graph.items() if k not in ("nodes","format","paths")}
    layers = []
    for name,node in by_id.items():
        delay = start(name)
        if "layer" in node:
            if any(k in node for k in ("source","pick","adjust")) or not isinstance(node["layer"],dict):
                raise ValueError(f"{name} はlayerかsourceの一方を指定")
            items = [deepcopy(node["layer"]) | dict(name=name)]
        else:
            src = node.get("source")
            if src not in PRESETS:
                raise ValueError(f"{name} のsourceは登録済みの名前を指定")
            changes = node.get("adjust",[])
            if not isinstance(changes,list) or not all(isinstance(x,str) for x in changes):
                raise ValueError("adjust は変更指示の配列")
            preset,_ = adjust(read(src),changes)
            pick = node.get("pick",[q["name"] for q in preset["layers"]])
            if not isinstance(pick,list) or not pick or not all(isinstance(x,str) for x in pick):
                raise ValueError("pick は層名の配列")
            items = [deepcopy(q) | dict(name=name+"."+q["name"]) for q in preset["layers"] if q["name"] in pick]
            from .stack import relink
            relink(items, {n: name+"."+n for n in pick})
            if len(items)!=len(pick):
                raise ValueError(f"{name} のpickに存在しない層か重複があります")
        for q in items:
            fields(q,dict(start=(0,120),origin=3),q.keys(),name)
            q["start"] = round(delay+q.get("start",0),8)
            if "path" in node:
                from .sim import origin
                keys = paths[node["path"]]
                shift = q["start"]-node.get("lag",0)
                if not isinstance(keys,list) or not keys:
                    raise ValueError("paths に [秒,x,y,z] の配列が必要です")
                last = -1
                for key in keys:
                    if (not isinstance(key,list) or len(key)!=4 or
                        not all(type(x) in (int,float) and -1000<=x<=1000 for x in key)
                        or key[0]<0 or key[0]<=last):
                        raise ValueError("paths は [秒,x,y,z] を昇順で指定")
                    last=key[0]
                q["keys"] = [[0,*origin(dict(keys=keys),shift).tolist()]]
                q["keys"] += [[k[0]-shift,*k[1:]] for k in keys if k[0]>shift]
            if "at" in node:
                q["origin"] = [a+b for a,b in zip(q.get("origin",[0,0,0]),node["at"])]
            if "palette" in node:
                q["colors"] = deepcopy(node["palette"])
            layers.append(q)
    return validate(result | dict(layers=layers))


def header(frames=48):
    return dict(format="halo.vfx/1",seed=713,fps=24,frames=frames,columns=8,
                size=256,target=[0,0,.86],height=4.15,yaw=0,pitch=19,nodes=[])


def strikes(count, lightning, fracture, colors):
    d = header()
    nodes = d["nodes"]
    for i in range(count):
        name = f"hit{i+1}"
        last = i==count-1
        reverse = i%2==1
        duration = .56 if last else .41
        tilt = [62,27,0] if last else ([8,-47,21] if reverse else [12,41,-18])
        cut = dict(id=name,source="crescent",pick=["Blade","Veil","Filament","Shards"],
                   palette=colors,at=[0 if last else (.23 if reverse else -.23),0,-.08])
        if i:
            cut.update(after=f"hit{i}",delay=.36)
        cut["adjust"] = ["Shards.count=52","Shards.life=0.43","Shards.emit=0.06",
                         "Shards.speed=2.8","Shards.lift=3.9"]
        for layer,offset in (("Blade",0),("Veil",5),("Filament",-5)):
            angle = 20 if reverse else (158 if last else 109)
            cut["adjust"].extend([f"{layer}.tilt={tilt}",f"{layer}.life={duration}",
                                  f"{layer}.angle={angle+offset}",f"{layer}.sweep={-202 if reverse else 202}",
                                  f"{layer}.spin={-265 if reverse else 265}"])
        nodes.append(cut)
        if lightning:
            points=[]
            for k in range(23):
                a=math.radians(angle+(-1 if reverse else 1)*(51+k*7))
                points.append([round(1.09*math.cos(a),4),round(1.09*math.sin(a),4),0])
            nodes.append(dict(id=name+"_edge",after=name,delay=.095,
                at=[cut["at"][0],0,.92],layer=dict(type="stroke",points=points,
                colors=colors,life=.23,width=.024,jitter=.012,draw_in=.08,branches=3,
                branch_length=.115,spin=-265 if reverse else 265,
                tilt=tilt,glow=1.9,seed=50+i,flicker=14)))
    nodes.append(dict(id="burst",after=name,delay=.135,layer=dict(type="shell",origin=[0,0,.46],
        colors=colors,life=.36,radius=1.03,stretch=[1,1,.39],growth=1,warp=.14,scroll=.8,
        rim=.993,opacity=.54,curves={"dissolve":[[0,0],[.13,.21],[.35,1]]})))
    nodes.append(dict(id="flash",after="burst",layer=dict(type="particles",colors=colors,
        origin=[0,0,.49],count=6,width=.073,gravity=[0,0,0],speed=.02,lift=.02,
        life=.18,star=1,glow=3,curves={"opacity":[[0,1],[.046,.97],[.085,0]]})))
    if fracture:
        nodes.append(dict(id="cracks",after="burst",delay=.035,
            layer=dict(type="stroke",points=[[0,0,.018],[.38,.14,.018],[.83,.03,.018],[1.61,.25,.018]],
                       colors=["#170D38",colors[1],colors[-1]],life=.72,seed=52,width=.037,
                       rays=8,jitter=.023,branches=4,depth=0,branch_length=.2,draw_in=.21,glow=1.5,
                       curves={"dissolve":[[0,0],[.4,.11],[.72,1]]})))
    if lightning:
        nodes.append(dict(id="discharge",after="burst",delay=.04,
            layer=dict(type="stroke",points=[[0,0,.12],[.44,.04,.49],[.91,.07,.36],[1.41,.15,1.03]],
                       colors=colors,life=.54,seed=72,width=.031,rays=7,jitter=.038,
                       branches=3,flicker=10,draw_in=.14,glow=2.2,
                       curves={"opacity":[[0,.3],[.06,1],[.15,.63],[.18,1],[.28,.77]]})))
    return d


def prompt(text, grade=None):
    """対応語を部品へ割り当てる。外部モデルの呼び出しは行わない。"""
    from unicodedata import normalize
    text = normalize("NFKC",text)
    from . import words
    def layered(made):
        d = {k:v for k,v in made.items() if k!="layers"}
        d.update(format="halo.vfx/1",nodes=[dict(id=q["name"],layer={k:v for k,v in q.items() if k!="name"}) for q in made["layers"]])
        return d
    game = re.search(r"(ゲーム|リアル|写実|実写)(?:調の?|風の?|寄りの?|的な|な)|(?:写実|実写)の",text)      # 「ゲーム調の爆発」「写実の煙」。煙と炎を、日光で陰影の付く連番で描く
    if game:
        from .finish import looking
        with looking("ゲーム" if game[1]=="ゲーム" else "リアル"):
            return layered(words.build(text.replace(game[0],""),grade))
    look = re.search(r"(?:セル|アニメ)(?:調|風)の?",text)      # 「セル調の血の斬撃」。組み立ててから、色の面へ塗り分ける
    if look:
        from .recipes import style
        return layered(style(words.build(text.replace(look[0],""),grade),"セル"))
    named = not grade and any(text in (r["title"],*r["tags"]) for r in catalog().values())      # 見本の名前そのもの（氷柱 など）
    if (grade and grade!="なし") or words.solid_of(text) or words.asked(text) and not named:       # 仕上げの指定があれば、見本を使わずに組み立てる
        return layered(words.build(text, grade))
    palette = next((v for k,v in PALETTES.items() if k in text),None)
    if palette is None and "青" in text:
        palette = PALETTES["青白"]
    strike = re.search(r"([123一二三])連(?:撃|斬)",text)
    if re.search(r"\d+連[撃斬]|[四五六七八九十]連[撃斬]",text) and not re.search(r"(?<!\d)[123]連[撃斬]",text):
        raise ValueError("連撃は1〜3回")
    if any(x in text for x in ("地形破壊","地面を破壊","クレーター","rift")):
        import json
        from pathlib import Path
        path = Path(__file__).resolve().parents[2]/"projects/vfx_break/rift.json"
        d = json.loads(path.read_text(encoding="utf-8-sig"))
        if palette:
            for node in d["nodes"]:
                if node["id"] not in ("tail","orbit","cinders","aftershock"):
                    node["palette"] = palette
    elif strike or any(x in text for x in ("刀","剣","斬撃","剣閃")) and not words.special(text,catalog()):
        count = "123一二三".index(strike[1])%3+1 if strike else 1
        d = strikes(count,any(x in text for x in ("雷","放電","電撃")),
                    any(x in text for x in ("亀裂","ひび","地割れ")),palette or PALETTES["青白"])
        if "停止" in text or "ヒットストップ" in text:
            t = .36*(count-1)+.16
            d["clock"] = [[0,0],[t,t],[t+.083333,t],[2,1.916667]]
    else:
        if not named and (words.special(text,catalog()) or words.prefer(text,catalog())):                 # 見本に無い形は、ひな形から組み立てる
            return layered(words.build(text, grade))
        matches = [n for n,r in catalog().items() if any(k in text for k in [n,r["title"],*r["tags"]])]
        if not matches:
            from .recipes import BOOK
            raise ValueError(f"対応する見本もひな形もありません。ひな形は {' / '.join(BOOK)}。見本は vfx list で探せます")
        # 長い検索語を優先する。「火花」は炎の「火」と区別する。
        if len(matches)>1:
            def specificity(name):
                r = catalog()[name]
                return max(len(k) for k in [name,r["title"],*r["tags"]] if k in text)
            best=max(map(specificity,matches))
            matches=[n for n in matches if specificity(n)==best]
        if len(matches)>1:
            raise ValueError(f"候補が複数あります {matches}。作品名を1つに絞るかnodesで連結してください")
        src = matches[0]
        original = read(src)
        d = {k:v for k,v in original.items() if k!="layers"}
        node = dict(id="main",source=src)
        if palette:
            node["palette"]=palette
        d.update(format="halo.vfx/1",nodes=[node])
    m = re.search(r"(\d+)コマ打ち",text)
    if m:
        d["step"]=int(m[1])
    return d
