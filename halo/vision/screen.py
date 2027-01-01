# Copyright (c) 2026 Lida
"""画面の候補を逆引きする。画像の変化だけで貫通を確定しない。"""
from collections import deque
import cv2
import numpy as np
from PIL import Image

from .common import rgb, read, mark, regions, color_mask, number


def same(a,b):
    if a.shape!=b.shape: raise ValueError("比較する画像の寸法が違います")
    return b


def locate(q, root, out):
    if ("image" in q)==("watch" in q):
        raise ValueError("image か watch の片方を指定してください")
    if any(k in q for k in ("ids","allowed","color")) and not all(k in q for k in ("ids","allowed","color")):
        raise ValueError("露出検出は ids・allowed・color を一緒に指定します")
    cam = root/q["watch"] if q.get("watch") else None
    if cam:
        data = read(cam)
        file = root/data["image"]
        if not file.is_file(): file = cam.with_suffix(".png")
        image = rgb(file)
        if data["size"] != list(image.shape[1::-1]): raise ValueError("watchの寸法が違います")
    else:
        image = rgb(root/q["image"])
    masks = {}
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    if "baseline" in q:
        ref = same(image,rgb(root/q["baseline"]))
        old = cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY)
        dark = number(q,"ink",75,0,255)
        masks["lost_ink"] = (old<dark) & (gray>dark+24)
        masks["changed"] = cv2.absdiff(ref,image).max(2)>number(q,"delta",24,0,255)
    if "ids" in q:
        ids = same(image,rgb(root/q["ids"]))
        allowed = same(image,rgb(root/q["allowed"])).max(2)>127
        masks["exposed"] = color_mask(ids,q["color"],q.get("tolerance",0)) & ~allowed
    med = cv2.medianBlur(image,5)
    masks["spike"] = cv2.absdiff(image,med).max(2)>=number(q,"spike",100,1,255)
    valid = np.ones_like(gray,bool)
    if cam:
        valid[:] = False
        for p in data["panels"]:
            if p["kind"]!="model": continue
            x,y,r,b = p["rect"]
            valid[y:b,x:r] = True
    if "roi" in q: valid &= same(image,rgb(root/q["roi"])).max(2)>127
    flagged = np.zeros_like(valid)
    records = []
    limit = number(q,"limit",6,1,64)
    for name,m in masks.items():
        m &= valid
        flagged |= m
        for item in regions(m,number(q,"min_area",1,1,1000000),limit):
            records.append(dict(kind=name,**item))
    records.sort(key=lambda x:({"exposed":0,"lost_ink":1,"spike":2,"changed":3}[x["kind"]],-x["area"]))
    if cam:
        from ..pick import pick_from_json
        for row in records[:limit]:
            row["pick"] = pick_from_json(cam,row["at"],coord="px")
    Image.fromarray(mark(image,flagged)).save(out/"locations.png")
    return dict(regions=records,summary={k:int(m.sum()) for k,m in masks.items()})


def difference(a,b,tolerance):
    delta = cv2.absdiff(a,same(a,b)).max(2)
    edges = [cv2.Canny(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),50,130)>0 for x in (a,b)]
    def absent(x,y):
        return x & (cv2.dilate(y.astype("uint8"),np.ones((3,3),np.uint8))==0)
    lost,new = absent(*edges),absent(*edges[::-1])
    bad = delta>tolerance
    row = dict(changed=int(bad.sum()),max=int(delta.max()), mean=float(delta.mean()),
               lost_edges=int(lost.sum()),new_edges=int(new.sum()),regions=list(regions(bad,1,8)))
    return row,bad


def watch_panels(path):
    data = read(path)
    picture = path.parent/data["image"]
    image = rgb(picture if picture.is_file() else path.with_suffix(".png"))
    if list(image.shape[1::-1])!=data["size"]: raise ValueError("watchの寸法が異なります")
    panels = {}
    for p in data["panels"]:
        if p.get("kind","model")!="model": continue
        x,y,r,b = p["rect"]
        if not (0<=x<r<=image.shape[1] and 0<=y<b<=image.shape[0]): raise ValueError("枠が画像外です")
        direction = f'{p["yaw"]:g}_{p.get("pitch",0):g}'
        # 同じコマ番号でも、丸め前の指定時刻が違うパネルを上書きしない。
        key = f'{direction}/{p["frame"]}_{p.get("t",0):.9g}'
        if key in panels: raise ValueError(f"重複した向きと時刻 {key}")
        panels[key] = (image[y:b,x:r],p)
    if not panels: raise ValueError("watchにモデルの枠がありません")
    return data,panels


def regression_pairs(q,a,b):
    from itertools import zip_longest
    from contextlib import closing
    if a.is_dir()!=b.is_dir(): raise ValueError("フォルダとファイルは比較できません")
    if a.is_dir():
        names = lambda d: {p.relative_to(d) for p in d.rglob("*.png") if p.is_file()}
        left,right = names(a),names(b)
        if not (left|right) and not ("angles" in q or "frames" in q): raise ValueError("比較するPNGがありません")
        expected = left|right
        if "angles" in q or "frames" in q:
            angles,files = q.get("angles"),q.get("frames")
            for group in (angles,files):
                if (not isinstance(group,list) or not group or
                    any(not isinstance(x,str) or not x or x in (".","..") or "/" in x or chr(92) in x
                        or ":" in x for x in group) or len(set(group))!=len(group)):
                    raise ValueError("angles と frames は重複のないフォルダ名・PNG名一覧です")
            if any(not f.lower().endswith(".png") for f in files): raise ValueError("frames はPNG名です")
            from pathlib import Path
            expected = {Path(angle)/f for angle in angles for f in files}
        for path in sorted(expected|left|right):
            issue = "unexpected" if path not in expected else "missing_both" if path not in left|right else (
                "missing_baseline" if path not in left else "missing_image" if path not in right else None)
            if issue:
                yield path.as_posix(),None,None,issue
            else:
                yield path.as_posix(),rgb(a/path),rgb(b/path),None
        return
    if "angles" in q or "frames" in q: raise ValueError("方向とコマの指定にはフォルダが必要です")
    if a.suffix.lower()==".json":
        first,left = watch_panels(a)
        second,right = watch_panels(b)
        if first.get("fps")!=second.get("fps"): raise ValueError("watch のfpsをそろえてください")
        for name in sorted(left.keys()|right.keys()):
            if name not in left or name not in right:
                yield name,None,None,"missing_image" if name in left else "missing_baseline"
                continue
            x,p = left[name]
            y,q2 = right[name]
            match = all(np.allclose(p[key],q2[key],atol=1e-7,rtol=0) for key in ("view","proj"))
            yield name,x,y,None if match else "camera"
    elif a.suffix.lower() in (".mp4",".mov",".avi",".mkv",".webm"):
        with closing(frames(a)) as ref, closing(frames(b)) as cur:
            for i,(x,y) in enumerate(zip_longest(ref,cur)):
                issue = "missing_baseline" if x is None else "missing_image" if y is None else None
                yield str(i),x,y,issue
    else:
        yield a.name,rgb(a),rgb(b),None


def regress(q,root,out):
    a,b = (root/q[k] for k in ("baseline","image"))
    budget = number(q,"allow_pixels",0,0,100000000)
    tolerance = number(q,"tolerance",1,0,255)
    rows = []
    worst = -1
    worst_name = None
    by_view = {}
    for name,ref,cur,issue in regression_pairs(q,a,b):
        if not issue and ref.shape!=cur.shape: issue = "size"
        if issue:
            rows.append(dict(name=name,ok=False,issue=issue))
        else:
            row,bad = difference(ref,cur,tolerance)
            rows.append(dict(name=name,ok=row["changed"]<=budget,**row))
            if row["changed"]>worst:
                worst,worst_name = row["changed"],name
                Image.fromarray(np.concatenate([ref,cur,mark(cur,bad)],1)).save(out/"worst.png")
        group = by_view.setdefault(name.rpartition("/")[0] or ".",dict(total=0,failed=0))
        group["total"] += 1
        group["failed"] += int(not rows[-1]["ok"])
    if not rows: raise ValueError("比較する画像がありません")
    failed = sum(not r["ok"] for r in rows)
    return dict(checked=True,ok=not failed,frames=rows,directions=by_view,
                summary=dict(total=len(rows),failed=failed,worst_px=worst if worst_name else None,
                             worst=worst_name,uncompared=sum("issue" in r for r in rows)))


def frames(path):
    if path.is_dir():
        for p in sorted(path.glob("*.png")):
            yield rgb(p)
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"動画を読めません {path}")
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n = 0
        while True:
            ok,bgr = cap.read()
            if not ok: break
            yield cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            n += 1
        if count>0 and n<count: raise ValueError(f"動画が途中で終了しました {n}/{count}")
    finally:
        cap.release()


def track(q,root,out):
    from ..flicker import transient
    from contextlib import closing, nullcontext
    from itertools import zip_longest
    ids = q.get("ids")
    if ids and "roi" in q:
        raise ValueError("部品IDか追跡範囲の片方を指定してください")
    window = deque(maxlen=3)
    trail, rows = [], []
    last = None
    cuts = set(q.get("cuts",[]))
    if any(type(n)!=int or n<0 for n in cuts):
        raise ValueError("cuts はカット先頭のコマ番号（0から）です")
    minimum = number(q,"min_area",6,1,10000000)
    worst = -1
    id_stream = closing(frames(root/ids)) if ids else nullcontext()
    with closing(frames(root/q["video"])) as video, id_stream as colors:
        pairs = zip_longest(video,colors) if ids else ((im,None) for im in video)
        for n,(im,labels) in enumerate(pairs):
            if im is None or (ids and labels is None):
                raise ValueError("部品IDの枚数が違います")
            h,w = im.shape[:2]
            if window: same(im,window[-1][0])
            if n in cuts:
                window.clear()
                last = None
            if labels is not None:
                region = color_mask(same(im,labels),q["color"],q.get("tolerance",8))
            else:
                gray = cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
                if last is None:
                    x,y,r,b = q.get("roi",[0,0,w,h])
                    if not 0<=x<r<=w or not 0<=y<b<=h: raise ValueError("roi が範囲外です")
                    region = np.zeros((h,w),bool)
                    region[y:b,x:r] = True
                elif "roi" in q:
                    flow = cv2.calcOpticalFlowFarneback(gray,last,None,.5,4,19,4,5,1.2,0)
                    v,u = np.indices((h,w),dtype="float32")
                    region = cv2.remap(region.astype("uint8"),u+flow[...,0],v+flow[...,1],cv2.INTER_NEAREST)>0
                last = gray
            m = cv2.moments(region.astype("uint8"))
            center = [m["m10"]/m["m00"],m["m01"]/m["m00"]] if m["m00"] else None
            record = dict(frame=n,center=center,area=int(m["m00"]))
            if trail and n not in cuts and center and trail[-1]["center"]:
                record["speed_px"] = float(np.linalg.norm(np.subtract(center,trail[-1]["center"])))
            if not center: record["hold"] = "部品が見えません"
            trail.append(record)
            window.append((im,region,record))
            if len(window)<3: continue
            a,b,c = window
            hit,info = transient([z[0] for z in window])
            hit &= b[1]
            # 画面内で部品が消失した前後はちらつきの根拠にしない。
            if any(not z[2]["center"] for z in window):
                hit[:] = False
                info["保留"] = "部品が見えません"
            _,labels,stats,_ = cv2.connectedComponentsWithStats(hit.astype("uint8"))
            keep = stats[:,4]>=minimum
            keep[0] = False
            hit = keep[labels]
            row = dict(frame=n-1,flash_px=int(hit.sum()),regions=list(regions(hit,minimum,8)))
            if "保留" in info: row["hold"] = info["保留"]
            if all(z[2]["center"] for z in window):
                row["turn_px"] = float(np.linalg.norm(np.array(a[2]["center"])+c[2]["center"]-2*np.array(b[2]["center"])))
            rows.append(row)
            if row["flash_px"]>worst:
                worst = row["flash_px"]
                Image.fromarray(np.concatenate([a[0],mark(b[0],hit),c[0]],1)).save(out/"peak.png")
    if not rows: raise ValueError("同じカット内で連続3コマ以上が必要です")
    if cuts and max(cuts)>=len(trail): raise ValueError("カット番号が動画の長さを超えています")
    ranked = sorted((r for r in rows if r["flash_px"]),key=lambda r:-r["flash_px"])
    return dict(trajectory=trail,windows=rows,summary=dict(frames=len(trail),windows=len(rows),
                peak_frames=[r["frame"] for r in ranked[:8]],
                flashes=sum(r["flash_px"]>0 for r in rows),hidden=sum("hold" in t for t in trail),
                turns=sorted([r["frame"] for r in rows if r.get("turn_px",0)>=q.get("turn_px",10)])))
