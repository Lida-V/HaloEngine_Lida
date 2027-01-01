"""AP08。ローカルの画像言語モデルに試写を渡し、演出意図との一致を評価する。"""
import base64
import http.client
import io
import json
import os
from pathlib import Path

from copy import deepcopy
import numpy as np
from PIL import Image,ImageDraw

ACTIONS = ("smile","gaze","tilt","nod","ease","hold")
LABELS = dict(smile="笑顔を徐々に加える",gaze="視線をカメラに向ける",tilt="首を少し傾ける",
              nod="うなずく",ease="手足や重心の急変を抑える",hold="現状を保つ")
MODEL = "qwen3.8-27b-local"


def selected_model():
    """画像評価AIのモデル名を返す。HALO_CRITIQUE_MODEL > HALO_DIALOGUE_MODEL > HALO_AUTO_TUNE=1 時のPCプロファイル > 既定 MODEL。"""
    for key in ("HALO_CRITIQUE_MODEL", "HALO_DIALOGUE_MODEL"):
        explicit = os.environ.get(key, "").strip()
        if explicit:
            return explicit
    if os.environ.get("HALO_AUTO_TUNE", "").strip().lower() in ("1", "true", "yes"):
        try:
            from ..core import profile
            rec = profile.load(save=False)["tools"]["ai"].get("llm_model")
            if rec:
                return str(rec)
        except Exception:
            pass
    return MODEL


def sheet(folder,record,cut,target,mesh=None):
    import cv2
    from ..vision import xray_view as xr
    from ..core.render import perspective
    from .visual import region
    from ..core.replay import Replay
    start,n = record["cuts"][cut]
    if n<5:
        raise ValueError("演技の比較には同一カットの5コマ以上が必要です")
    samples = np.linspace(start,start+n-1,min(n,8)).round().astype(int).tolist()
    video = cv2.VideoCapture(str(folder/"studio/preview.mp4"))
    replay = mesh if mesh is not None else Replay(folder/"studio/motion.glb")
    board = Image.new("RGB",(192*len(samples),408),(242,242,240))
    try:
        for f in range(samples[-1]+1):
            if not video.grab():
                raise ValueError("演技の試写を取得できません")
            if f not in samples:
                continue
            ok,img = video.retrieve()
            if not ok:
                raise ValueError("演技の試写を復号できません")
            im = Image.fromarray(img[:,:,::-1])
            view,fov = record["camera"]["views"][f]
            cam = (np.asarray(view),perspective(fov,im.width/im.height),im.width,im.height)
            vertices = replay.vertices(f)
            pts = np.vstack(list(vertices.values()))
            xy = xr.project(pts,cam)[0]
            center = (xy.max(0)+xy.min(0))/2
            radius = max(10.,np.ptp(xy,axis=0).max()*.55)
            x = samples.index(f)*192
            if not np.isfinite(center).all() or not np.isfinite(radius) or radius>max(im.size)*2:
                raise ValueError("人物の投影範囲を読み取れません")
            box = (*np.floor(center-radius),*np.ceil(center+radius))
            # 顔寄りの構図では欠けた全身を黒く埋めず、実際の画角を保つ。
            if radius*2>max(im.size):
                im.thumbnail((192,192),Image.Resampling.LANCZOS)
                board.paste(im,(x+(192-im.width)//2,(192-im.height)//2))
                im = Image.fromarray(img[:,:,::-1])
            else:
                board.paste(im.crop(box).resize((192,192),Image.Resampling.LANCZOS),(x,0))
            try:
                _,gap,(left,top,right,bottom) = region(replay,f,record,vertices=vertices)
                cx,cy = (left+right)/2,(top+bottom)/2
                size = gap*1.58
                if gap>=8 and 0<=cx<im.width and 0<=cy<im.height:
                    crop=im.crop((cx-size,cy-size,cx+size,cy+size))
                    board.paste(crop.resize((192,192),Image.Resampling.LANCZOS),(x,192))
            except ValueError:
                pass
            ImageDraw.Draw(board).text((x+6,388),f"Frame {f}    {f/record['fps']:.2f}s",fill="#183b3d")
    finally:
        video.release()
    board.save(target)
    return samples


def paired(a,b):
    """同じ列に同時刻を置く。画像間で表情を取り違えないよう1枚にまとめる。"""
    with Image.open(a) as first,Image.open(b) as second:
        if first.size!=second.size or first.height!=408 or first.width%192 or not 5<=first.width//192<=8:
            raise ValueError("比較する演技のコマ配置が異なります")
        board = Image.new("RGB",(first.width+48,2*first.height+8),"#203541")
        draw = ImageDraw.Draw(board)
        for y,label,im in ((0,"A",first),(416,"B",second)):
            board.paste(im,(48,y))
            for dy in (75,267):
                draw.text((12,y+dy),label,fill="white",font_size=32)
        buf = io.BytesIO()
        board.thumbnail((1152,824),Image.Resampling.LANCZOS)
        board.save(buf,format="PNG")
        return buf.getvalue()


def ask(prompt,images):
    content = [dict(type="text",text=prompt)]
    if [label for label,_ in images]==["A","B"]:
        images = [("上半分がA、下半分がB。同じ列の顔・姿勢を比べてください。",paired(images[0][1],images[1][1]))]
    for label,path in images:
        content.append(dict(type="text",text=label))
        if not isinstance(path,bytes):
            buf = io.BytesIO()
            with Image.open(path) as im:
                im.thumbnail((1152,408),Image.Resampling.LANCZOS)
                im.save(buf,format="PNG")
            path = buf.getvalue()
        data = base64.b64encode(path).decode("ascii")
        content.append(dict(type="image_url",image_url=dict(url="data:image/png;base64,"+data)))
    from . import dialogue_model
    host, port, path = dialogue_model.endpoint()
    payload = dict(model=selected_model(),messages=[dict(role="user",content=content)],stream=False,
                   temperature=0,max_tokens=320,chat_template_kwargs=dict(enable_thinking=False))
    # 接続先はPC内ループバックに固定。プロキシ・リダイレクト・外部APIを使わない。
    client = http.client.HTTPConnection(host,port,timeout=420)
    try:
        client.request("POST",path,json.dumps(payload).encode(),{"Content-Type":"application/json"})
        response = client.getresponse()
        if response.status!=200:
            raise ValueError(f"ローカル画像推論が失敗しました HTTP {response.status}")
        message = json.loads(response.read(65536))["choices"][0]["message"]["content"].strip()
        return json.loads(message.removeprefix("```json").removesuffix("```").strip())
    except TimeoutError as exc:
        raise ValueError("PC内の画像評価が時間切れです。試写を保持しました") from exc
    except (OSError,http.client.HTTPException,KeyError,IndexError,AttributeError,TypeError,json.JSONDecodeError) as exc:
        raise ValueError("PC内の画像推論を確認できません。LocalLLM の起動・応答形式を確認してください") from exc
    finally:
        client.close()


def review(folder,record,cut,intent,dest,mesh=None):
    image = dest/f"acting-{cut}.png"
    frames = sheet(folder,record,cut,image,mesh)
    return rate(image,frames,cut,intent)


def rate(image,frames,cut,intent):
    prompt = f"""アニメーションの演出担当として試写を評価。目標は「{intent}」。横は時系列、上段は画面内の人物、下段は同じ時刻の顔。キャラクターの魅力は表情、視線、ポーズが役柄の気持ちを伝える度合い、自然さは動作の間、重心、目線と表情の連動で評価。外見の優劣は採点しない。見えないことは断定しない。各1〜5点、3は普通、4は十分、5は非常に明快。目標に足りない場合だけ最も効く変更を1つ選ぶ。smile=徐々に笑顔、gaze=カメラ目線、tilt=首を傾ける、nod=うなずき、ease=足や重心の急変緩和、hold=維持または判断不能。JSONだけを返す。形式は {{"appeal":整数,"natural":整数,"action":"英単語","reason":"根拠を見えるコマ番号とともに日本語で短く"}}"""
    r=ask(prompt,[("試写",image)])
    if (not isinstance(r,dict) or any(type(r.get(k))!=int or not 1<=r[k]<=5 for k in ("appeal","natural"))
            or r.get("action") not in ACTIONS or not isinstance(r.get("reason"),str) or not r["reason"].strip()):
        raise ValueError("演技の画像評価の応答が不正です")
    return dict(cut=cut,frames=frames,sheet=str(image),appeal=r["appeal"],natural=r["natural"],
                action=r["action"],reason=r["reason"][:400])


def assess(folder,record,dest,intent):
    if not intent:
        return []
    from ..core.replay import Replay
    mesh = Replay(folder/"studio/motion.glb")
    return [review(folder,record,i,intent,dest,mesh) for i in range(len(record["cuts"]))]


def pending(rows):
    return any(min(r["appeal"],r["natural"])<4 for r in rows)


def compare(a,b,intent):
    """同じ時刻の二案を上下の順を入れ替えて比較する。"""
    votes = []
    prompt = f"""演出目標「{intent}」。縦に並んだ4行のうち上2行はA、下2行はB。各案の1行目は画面内の人物、2行目は同時刻の顔。左端から右端まで目元・口元の変化と動作をそれぞれ確認する。役の魅力、表情の伝わり方、仕草や間の自然さを比べ、明確に優れた方だけ選ぶ。同等・画像で判断できない場合はtie。JSONのみ {{"winner":"A または B または tie","reason":"時刻やコマにも触れた日本語の根拠"}}"""
    for left,right in ((a,b),(b,a)):
        vote=ask(prompt,[("A",left["sheet"]),("B",right["sheet"])])
        if (not isinstance(vote,dict) or vote.get("winner") not in ("A","B","tie")
                or not isinstance(vote.get("reason"),str) or not vote["reason"].strip()):
            raise ValueError("演技の比較結果が不正です")
        votes.append(dict(winner=vote["winner"],reason=vote["reason"][:400]))
    return votes


def prefers(old,new,intent,step):
    gain = False
    for a,b in zip(old,new,strict=True):
        if (a["frames"]!=b["frames"] or a["cut"]!=b["cut"] or b["appeal"]<a["appeal"]
                or b["natural"]<a["natural"]):
            raise ValueError("演技または魅力の評価が低下、または評価時刻が不一致")
        if a["appeal"]+a["natural"]<b["appeal"]+b["natural"]:
            votes=compare(a,b,intent)
            step.setdefault("votes",[]).append(dict(cut=a["cut"],comparisons=votes))
            if [v["winner"] for v in votes]==["B","A"]:
                gain = True
            else:
                raise ValueError("順序を入れ替えた試写で優位を確認できません")
    return gain


def actions(request,record,rows):
    for row in rows:
        if not pending([row]):
            continue
        i = row["cut"]
        a,n = record["cuts"][i]
        if any(a<=f<a+n for f in request.get("protect",[])):
            continue
        action = row["action"]
        shot = record["plan"]["shots"][i]
        effects = deepcopy(request.get("performance",{}))
        item = effects.setdefault(str(i),{})
        if action=="smile" and not shot.get("expression"):
            for level in (.85,.65,.4):
                item["smile"] = level
                yield action,dict(performance=deepcopy(effects))
        if action=="gaze" and "look_at_camera" not in shot and not shot.get("look"):
            item["gaze"]=True
            yield action,dict(performance=effects)
        if action in ("nod","tilt") and n>=7:
            edits = request.get("edits",[])
            if any(e["part"] in ("Head","Neck","gaze") and a<=e["frame"]<a+n for e in edits):
                continue
            for angle in (6.,3.):
                turn = [0,angle,0] if action=="nod" else [angle,0,0]
                key = dict(part="Head",method="joint",frame=a+n//2,range=[a,a+n-1],turn=turn)
                yield action,dict(edits=[*edits,key])


def apply(shots,effects):
    if not isinstance(effects,dict):
        raise ValueError("performance はカット番号ごとの演出です")
    for name,values in effects.items():
        if (name not in {str(i) for i in range(len(shots))} or not isinstance(values,dict)
                or not values or set(values)-{"smile","gaze","mouth"}):
            raise ValueError("演出のカットまたは項目が不正です")
        shot = shots[int(name)]
        if "mouth" in values:
            if "smile" not in values or values["mouth"] not in ("closed","slightly_open"):
                raise ValueError("笑顔の口は closed または slightly_open を指定してください")
            if shot.get("say") or shot.get("tongue"):
                raise ValueError("既存の発話・舌の動きを保護するため笑顔の口を指定できません")
        if "smile" in values:
            level=values["smile"]
            if shot.get("expression") or type(level) not in (float,int) or not 0<level<=1:
                raise ValueError("表情の指定を保護します。笑顔は0より大きく1以下です")
            face = dict(t=round(.06*shot["seconds"],5),over=round(min(.6,shot["seconds"]*.58),5),smile=level)
            if values.get("mouth")=="slightly_open":
                face["joy"] = min(.2,level)
                face["smile"] = level-face["joy"]
            elif level>.7 and "mouth" not in values:
                # 強い笑顔では目を細め、顎も少し開ける。口角の合計は1以内に保つ。
                face["joy"] = round((level-.7)*2.5,5)
                face["smile"] = level-face["joy"]
            shot["expression"] = [face]
        if "gaze" in values:
            if "look_at_camera" in shot or shot.get("look") or values["gaze"] is not True:
                raise ValueError("既存の視線を保護します")
            shot["look_at_camera"] = True
