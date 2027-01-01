"""AP02〜04. 小物用の実行可能な操作と工程。"""
from copy import deepcopy
from graphlib import TopologicalSorter
import math
import hashlib
from pathlib import Path
import inspect
from .. import doctor
from . import operations
from .requirements import diagnose
from .intent import AXES

TOOLS = {
    "design": ("箱の元寸法を編集。角の面取り幅を維持", "parts → parts", "poly.box"),
    "mesh": ("中心を固定して指定軸だけ頂点を移動。面取りも伸縮", "parts → parts", "poly.move"),
    "export": ("静止物のGLB保存", "parts → GLB", "portable.save_glb"),
    "audit": ("寸法・面の向き・材質・再読込の照合", "parts, GLB → 検査結果", "production.audit"),
    "views": ("同一倍率で正面・斜め・横・後ろと無地を比較", "parts → PNG", "portable.views"),
}
VERSION = 1

# 説明だけでは一致しにくい依頼語。実在する入口だけを返す。
HINTS = {
    "produce": ("人物", "キャラクター", "新規", "ポニーテール", "ドレス", "動作をつな", "構図", "自動修正", "箱", "幅", "高さ", "奥行", "小物の寸法", "肩幅", "身長", "歩かせ", "走らせ", "目の大きさ"),
    "see": ("重ね", "設定画に合わせ", "ずれ"),
    "edit": ("直接直", "つかむ", "膨らま", "ならす"),
    "check": ("貫通", "突き抜け", "食い込", "破綻"),
    "morph": ("胸の大き", "バスト", "脚を長", "脚を短", "脚の長", "くびれ", "腰幅", "お尻", "二の腕", "肉づき"),
    "bodyfit": ("体の線", "脚の線", "足先", "足の形", "お尻", "付け根", "水着"),
    "joints": ("ひざ", "ひじ", "膝", "肘", "長袖", "ジーンズ", "ズボン", "タイツ"),
    "loops": ("へそ", "わき", "脇", "肩の網目", "肩まわり", "肩周り", "網目の輪", "胸の谷", "胸の真ん中", "胸の間", "胸の下", "アンダーバスト", "バストライン", "胸の網目", "トポロジー", "リトポ", "網目を整え"),
    "hips": ("股", "お尻", "おしり", "脚の付け根", "足の付け根", "内もも", "骨盤", "脚を開", "足を開"),
    "physics": ("揺れの量", "揺れが効", "揺れを見", "揺れを確", "ひざの断面", "膝の断面", "肉がつぶれ", "ぶつかった力", "物理の中身", "物理が効"),
    "review": ("無地", "四方向", "多方向", "確認図"),
    "vfx": ("花びら","粒子","パーティクル","エフェクト"),
    "motion-studio": ("カメラ","歩行", "足滑り", "足が滑", "接地", "演技", "振り返"),
    "motion": ("関節", "歩行", "接地"),
    "movie": ("映像", "動画", "ムービー", "絵コンテ"),
    "play": ("自分で歩", "歩き回", "操作したい", "ゲーム"),
    "lighting": ("夕景", "夕暮れ", "照明", "光源"),
    "audio": ("足音", "音響", "効果音"),
    "export": ("glb", "書き出し"),
}


def requirements(job):
    studio = job["studio"]
    keys = ["productionactor"]
    if len(studio["shots"])>1:
        keys.append("productionsequence")
    if "gait" in studio["tools"]:
        keys.append("gait")
    if job["spin"] or studio["video"] or studio["views"]:
        keys.append("render")
    if job["spin"] or studio["video"]:
        keys.append("movie")
    return keys


def readiness(keys):
    # doctor.look は前提の簡易検査のみ。実行試験を呼ばない。
    return {name:doctor.look(doctor.FEATURES[name]) for name in keys}


def discover(commands, query, *, feature=None):
    """入口を登録時の説明から列挙。利用環境の診断と目的語の一致は分ける。"""
    import re
    text = (query or "").strip().lower()
    if query is not None and not text:
        raise ValueError("検索する目的を指定してください")
    hits = []
    checked,versions = {},{}
    tokens = re.findall(r"[a-z0-9_-]{2,}|[一-龠ァ-ヺー]{2,}",text)
    for name,(help_text,parser) in commands.items():
        if text in commands and name!=text:
            continue
        words = {w for w in HINTS.get(name, ()) if w in text}
        _,use,output,_ = operations.profile(name)
        description = " ".join((name,help_text,use,output)).lower()
        words.update(w for w in tokens if w in description)
        if feature:
            if name!="produce":
                continue
        elif text and not words:
            continue
        elif text and name=="landscape" and words=={"自然"} and "自然に" in text:
            continue
        elif "カメラ" in text and name in ("output-match","turn") and words=={"カメラ"}:
            continue
        handler = parser.get_default("f")
        filename = inspect.getsourcefile(handler) if inspect.isfunction(handler) else None
        if filename and filename not in versions and Path(filename).is_file():
            versions[filename] = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
        keys = operations.requirements(name)
        if name=="produce":
            if feature:
                keys = (feature,)
            elif any(k in text for k in ("人物","キャラ","歩","身長","髪","肩幅","ドレス","ポニーテール")):
                keys = ("productionactor",)
        item = dict(command=name, purpose=help_text, matched=sorted(words),
                    module=getattr(handler,"__module__",None),entry_sha256=versions.get(filename),
                    **diagnose(name,keys,checked,readiness))
        data = operations.metadata(name,parser)
        if query is None:
            for key in ("arguments","exclusive_groups","subcommands"):
                data.pop(key,None)
        else:
            item["usage"] = parser.format_usage().strip()
            if name=="produce":
                from ..film_review.__main__ import parser as review_parser
                extra = review_parser("halo produce")
                item["review_usage"] = extra.format_usage().strip()
                item["review_arguments"] = operations.metadata(name,extra)["arguments"]
        item.update(data)
        hits.append(item)
    # 一致語があっても実行を許可するのは専用の制作経路だけ。
    hits.sort(key=lambda h:(h["state"]=="missing",h["command"]!=text,-len(h["matched"]),h["command"]))
    return hits


def catalog():
    status = doctor.look(doctor.FEATURES["still"])
    return dict(version=VERSION, environment=status, scope="単体の箱。座標は正面+X、寸法指定はmm",
                tools=[dict(id=k, purpose=v[0], io=v[1], entry=v[2]) for k,v in TOOLS.items()],
                methods=["auto","design","mesh"], axes=AXES, criteria=["AI","GEO","GLB"])


def order(steps):
    graph, files = {}, set()
    for step in steps:
        name = step["op"]
        if name not in TOOLS or name in graph:
            raise ValueError("未登録または重複した工程 " + name)
        for file in step["outputs"]:
            if file.casefold() in files:
                raise ValueError("出力の衝突 " + file)
            files.add(file.casefold())
        graph[name] = step["needs"]
    if any(set(deps)-graph.keys() for deps in graph.values()):
        raise ValueError("前提工程がありません")
    try:
        return list(TopologicalSorter(graph).static_order())
    except ValueError as e:
        raise ValueError("工程が循環しています") from e


def workflow(method):
    steps = [dict(op=method, needs=[], outputs=["model.json"]),
             dict(op="export", needs=[method], outputs=["model.glb"]),
             dict(op="audit", needs=["export"], outputs=["audit.json"]),
             dict(op="views", needs=["audit"], outputs=["before.png","after.png"])]
    order(steps)
    return steps


def check_source(spec):
    if not isinstance(spec,dict) or not isinstance(spec.get("parts"),list) or len(spec["parts"]) != 1:
        raise ValueError("編集対象は単体の箱です。複数部品は分けて指定してください")
    part = spec["parts"][0]
    steps = part.get("steps") if isinstance(part,dict) else None
    if not isinstance(steps,list) or not steps:
        raise ValueError("parts[0].steps が必要です")
    ops = []
    for i, step in enumerate(steps):
        if not (isinstance(step,list) and len(step)==2 and isinstance(step[1],dict)):
            raise ValueError("操作は名前と設定の組で指定してください")
        op, args = step
        if i == 0 and op == "box":
            dims = args.get("size")
            if not isinstance(dims,list) or len(dims)!=3 or not all(type(x) in (float,int) and 0<x<=1000 for x in dims):
                raise ValueError("box.size に奥行き・幅・高さをmで指定してください")
            if args.get("div",[1,1,1]) != [1,1,1]:
                raise ValueError("分割した箱は対象外です")
        elif i == 1 and op == "bevel" and set(args) <= {"width","angle"}:
            if not 0 < args.get("width",.01) < min(dims)/2:
                raise ValueError("面取り幅は最短辺の半分未満にしてください")
        elif i and op == "move" and set(args) <= {"scale","at","vec"}:
            scale = args.get("scale",1.)
            if not isinstance(scale,list):
                scale = [scale]*3
            if len(scale)!=3 or not all(type(x) in (int,float) and 0<x and math.isfinite(x) for x in scale):
                raise ValueError("拡縮率は正の有限値です")
        else:
            raise ValueError(f"steps[{i}] は対象外です。箱、面取り、全頂点の平行移動と正の拡縮に対応")
        ops.append(op)
    return ops


def choose(spec, intent):
    status = catalog()["environment"]
    if not status["ok"]:
        raise ValueError("小物の検査を使えません " + status.get("reason",status["state"]))
    ops = check_source(spec)
    methods = ["design","mesh"]
    excluded = {"uniform":"指定外の寸法も変わる可能性があるため"}
    if "move" in ops:
        excluded["design"] = "既に頂点の移動・拡縮があり、元寸法だけでは最終形が決まらないため"
        methods.remove("design")
    selected = intent["method"]
    if selected != "auto":
        if selected not in methods:
            raise ValueError("指定方式を使えません " + excluded[selected])
        excluded.update({x:"依頼で別の方式を指定" for x in methods if x != selected})
        methods = [selected]
    return dict(methods=methods, excluded=excluded, environment=status,
                routes=[dict(reason=TOOLS[m][0], steps=workflow(m)) for m in methods])


def edit(spec, method, target, size, center):
    """最良候補の補正も毎回原本から作り直し、変換の積み重ねを避ける。"""
    out = deepcopy(spec)
    steps = out["parts"][0]["steps"]
    if method == "design":
        for i, key in enumerate(AXES):
            if key in target:
                steps[0][1]["size"][i] = target[key]
    elif method == "mesh":
        scale = [float(target[k]/size[i]) if k in target else 1. for i,k in enumerate(AXES)]
        steps.append(["move",dict(scale=scale, at=center.tolist())])
    else:
        raise ValueError("編集方式が未登録です")
    check_source(out)
    return out
