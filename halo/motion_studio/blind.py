# Copyright (c) 2026 Lida
"""会話の印象評価。対応表は制作者だけが持ち、計測結果や案名は回答画面に渡さない。"""
from pathlib import Path
from secrets import token_hex, SystemRandom
from tempfile import TemporaryDirectory
from ..acting_pair import render_pair
from . import design,results


def conditions(r):
    plan = r.get("effective_plan",r["plan"])
    q = plan["dialogue"] or {}
    if not (q or acted(r)) or not r.get("video") or not r.get("camera"):
        raise ValueError("会話か役の指定と動画を有効にした、MP21以降の2案が必要です")
    shots = [{k:v for k,v in s.items() if k!="name"} for s in plan["shots"]]
    return (r["project"],r["fps"],r["frames"],r["cuts"],r["camera"],q.get("発話"),q.get("配置"),
            r["main"],plan["task"],r.get("events"),shots)


def acted(r):
    """役・感情・疲労（MP32・33）の比較。片方は指定なしの基準でもよい。"""
    return "acting" in r.get("effective_plan",r["plan"])


def prepare(a,b,out,sample=None):
    """sample: 別の動作の動画。A・Bのどちらが同じ役に見えるかを尋ねる。"""
    a,b,out = map(Path,(a,b,out))
    if a.resolve()==b.resolve() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("別の2案と空の出力先を指定してください")
    x,y = results.load(a),results.load(b)
    if conditions(x)!=conditions(y):
        raise ValueError("作品・人物配置・発話・作業・尺・本番カメラをそろえてください")
    cast = [r.get("effective_plan",r["plan"]).get("acting") for r in (x,y)]
    if sample is not None:
        z = results.load(sample)
        role = (z.get("effective_plan",z["plan"]).get("acting") or {}).get("役")
        if not z.get("video") or not role or not any(q and q.get("役")==role for q in cast):
            raise ValueError("見本には、A・Bのどちらかと同じ役の動画が必要です")
        if z["plan"]["shots"]==x["plan"]["shots"] and z["plan"]["task"]==x["plan"]["task"]:
            raise ValueError("見本には別の動作を指定してください")
    order = [a,b]
    SystemRandom().shuffle(order)
    code = token_hex(6)
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        folder = Path(temp)
        render_pair(order,folder,x["frames"],x["fps"],x["camera"]["size"])
        data = dict(id=code,frames=x["frames"],fps=x["fps"])
        page = "blind.html.in"
        if any(cast) or sample is not None:
            from ..acting.roles import EMOTION,ROLES
            page = "blind_role.html.in"
            data.update(roles=[*ROLES,"特に無い","分からない"],moods=[*EMOTION,"疲れている","分からない"],sample=sample is not None)
        if sample is not None:
            from shutil import copyfile
            copyfile(Path(sample)/"preview.mp4",folder/"sample.mp4")
        text = Path(__file__).with_name(page).read_text("utf8")
        (folder/"index.html").write_text(text.replace("__DATA__",design.encode(data)),"utf8")
        folder.rename(out/"review")
    key = dict(id=code,A=str(order[0].resolve()),B=str(order[1].resolve()))
    if sample is not None:
        key["sample"] = str(Path(sample).resolve())
    design.save(out/"key.json",key)
    return dict(page=str(out/"review/index.html"),id=code)
