"""試写の演技に、全コマの動作と表情キーの裏付けを付ける。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from math import isfinite
from sys import float_info
import shutil
import numpy as np
from ..production import critique
from ..core.replay import Replay
from ..production.execute import save
from ..reconsider.history import read, digest

TRACKS = ("Head","Hand.L","Hand.R","Foot.L","Foot.R","com_m")


def smile_track(mesh):
    """笑顔の左右差や途中の変化も検査できるよう、時刻列と各キーを個別に記録する。"""
    face = "Face.Skin"
    if face not in mesh.parts or face not in mesh.weights:
        return None
    keys = mesh.parts[face].keys
    weights = mesh.weights[face]
    if weights.shape != (mesh.frames,len(keys)) or not np.isfinite(mesh.times).all():
        return None
    tracks = {}
    for i,key in enumerate(keys):
        if not key.startswith("mouthSmile"):
            continue
        values = weights[:,i]
        if key in tracks or not np.isfinite(values).all():
            return None
        tracks[key] = sha256(values.tobytes()).hexdigest()
    if tracks:
        return dict(times=sha256(mesh.times.tobytes()).hexdigest(),weights=tracks)
    return None


def timing(record,mesh):
    if (type(record["frames"]) is not int or mesh.frames!=record["frames"] or
            mesh.frames<1 or len(record["timeline"])!=mesh.frames):
        raise ValueError("演技と計測のコマ数が不一致")
    end = 0
    if not isinstance(record.get("cuts"),(list,tuple)):
        raise ValueError("カットの一覧が必要です")
    for pair in record["cuts"]:
        if (not isinstance(pair,(tuple,list)) or len(pair)!=2 or any(type(x) is not int for x in pair)
                or pair[0]!=end or pair[1]<1):
            raise ValueError("カットの開始位置または長さが不正です")
        end += pair[1]
    if end!=mesh.frames:
        raise ValueError("カットの合計と計測のコマ数が不一致です")
    weights = {}
    if "Face.Skin" in mesh.parts:
        for k,w in zip(mesh.parts["Face.Skin"].keys,mesh.weights["Face.Skin"].T):
            for prefix in ("mouthSmile","eyeBlink","cheekSquint"):
                if k.startswith(prefix):
                    weights[prefix] = np.maximum(weights.get(prefix,0),w)
    cuts = []
    for start,n in record["cuts"]:
        rows = record["timeline"][start:start+n]
        tracks = {}
        for key in TRACKS:
            if not all(key in x for x in rows) or n<3:
                continue
            pts = np.array([x[key] for x in rows],float)
            if pts.shape!=(n,3) or not np.isfinite(pts).all():
                raise ValueError("動作の計測値が不正です")
            d = np.linalg.norm(np.diff(pts,n=2,axis=0),axis=1)
            # 速度が切り替わる時刻を示す。強調した仕草を自動で失敗にしない。
            tracks[key] = dict(frame=start+int(d.argmax())+1,
                               peak_m_s2=round(float(d.max()*record["fps"]**2),4))
        face = {}
        for key,w in weights.items():
            v = w[start:start+n]
            face[key] = dict(frame=start+int(v.argmax()),peak=round(float(v.max()),4),
                             span=round(float(np.ptp(v)),4))
        cuts.append(dict(start=start,frames=n,tracks=tracks,face=face))
    return cuts


def verify_sheet(score):
    """採点時の画像と、比較・試写に使う画像をそろえる。"""
    if "sheet" not in score:
        return
    path = Path(score["sheet"])
    if not path.is_file() or digest(path)!=score.get("sheet_sha256"):
        raise ValueError(f"採点対象の画像が変わりました: {path.name}")


def rate_sheet(path,samples,i,intent):
    before = digest(path)
    try:
        row = critique.rate(path,samples,i,intent)
    except ValueError as exc:
        row = dict(cut=i,frames=samples,sheet=str(path),error=str(exc))
    row["sheet_sha256"] = before
    verify_sheet(row)
    return row


def evaluate(glb,video,record,intent,out):
    import cv2
    fps = record.get("fps")
    if type(fps) not in (float,int) or not 0<fps<=float_info.max:
        raise ValueError("計測のフレームレートが不正です")
    out.mkdir(parents=True,exist_ok=False)
    mesh = Replay(glb)
    source = cv2.VideoCapture(str(video))
    try:
        size = [source.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        rate = source.get(cv2.CAP_PROP_FPS)
        if (not source.isOpened() or any(not isfinite(v) or v<1 or v!=int(v) for v in size) or
                source.get(cv2.CAP_PROP_FRAME_COUNT)!=mesh.frames or
                not isfinite(rate) or rate<=0 or abs(rate-fps)>.01):
            raise ValueError("動画の寸法、コマ数、フレームレートを確認してください")
    finally:
        source.release()
    rec = dict(record,camera=dict(record["camera"],size=list(map(int,size))))
    cuts = timing(rec,mesh)
    scores = []
    with TemporaryDirectory(dir=out) as temp:
        folder = Path(temp)
        (folder/"studio").mkdir()
        copy = folder/"studio/preview.mp4"
        shutil.copyfile(video,copy)
        version = digest(copy)
        if version!=digest(video):
            raise ValueError("採点用に複製した試写が元の動画と一致しません")
        for i,cut in enumerate(cuts):
            if cut["frames"]<5:
                scores.append(dict(cut=i,error="同一カットで5コマ未満"))
                continue
            path = out/f"acting-{i}.png"
            samples = critique.sheet(folder,rec,i,path,mesh)
            scores.append(rate_sheet(path,samples,i,intent))
        if digest(copy)!=version or digest(video)!=version:
            raise ValueError("採点中に試写が変わりました")
    result = dict(model=critique.MODEL,intent=intent,glb=digest(glb),video=version,cuts=cuts,scores=scores,
                  smile_track=smile_track(mesh))
    save(out/"performance.json",result)
    return result


def regressions(before,after):
    problems = []
    for i,(a,b) in enumerate(zip(before,after,strict=True)):
        if a["start"]!=b["start"] or a["frames"]!=b["frames"]:
            raise ValueError("カット構成が変わりました")
        for k,x in a["tracks"].items():
            y = b["tracks"].get(k)
            if not y or y["peak_m_s2"]>x["peak_m_s2"]*1.2+.5:
                problems.append(dict(cut=i,track=k,before=x,after=y))
    return problems
