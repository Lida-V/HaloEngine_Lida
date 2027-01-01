# Copyright (c) 2026 Lida
"""CV06・07 描いた線や範囲の中の可視面を選び、保存せず同じ姿勢から案を比べる。"""
import cv2
import numpy as np
from PIL import Image
from .. import maps, diagnostic
from .common import array, number, save, mark, regions


def choose(board, q, out):
    from ..edit_compare import verify
    from ..inspect_maps import name
    sh,i = q["sheet"],q["view"]
    a,c = board.panel(sh,i)
    h = number(q,"height",512,128,1536)
    w = round(h*a.shape[1]/a.shape[0])
    size = (w,h)
    ids,_,_,faces = board.shot.surface(c,size,board.fix)
    line = "stroke" in q
    if line and "polygon" in q: raise ValueError("線か囲みの片方を指定します")
    path = array(q["stroke" if line else "polygon"],2,2 if line else 3)
    if (path<0).any() or (path>1).any(): raise ValueError("コマ内の割合0〜1で指定します")
    points = np.rint(path*[w-1,h-1]).astype("int32")
    brush = np.zeros((h,w),np.uint8)
    if line: cv2.polylines(brush,[points],False,1,number(q,"width",7,1,128))
    else: cv2.fillPoly(brush,[points],1)
    mask = (brush>0) & (ids>=0)
    names = board.shot.names
    counts = np.bincount(ids[mask].astype(int),minlength=len(names))
    options = [int(j) for j in np.argsort(-counts) if counts[j] and
               ("part" not in q or names[j][0]==q["part"])]
    if not options: raise ValueError("範囲内に指定した可視部品がありません")
    j = options[0]
    selected = mask & (ids==j)
    x,y = next(regions(selected))["at"]
    at = [(x+.5)/w,(y+.5)/h]
    part = verify(board,sh,i,dict(at=at,部品=name(names[j])))
    art = cv2.resize(a[:,:,:3],size)
    view = board.draw(sh,i,size,(.5,.5,1.),"clay")
    cv2.polylines(art,[points],not line,(0,145,255),2)
    overlay = mark(view,selected)
    cv2.circle(overlay,(x,y),5,(10,220,150),2)
    Image.fromarray(np.concatenate([art,overlay],1)).save(out/"selection.png")
    return dict(at=at, part=part, faces=np.unique(faces[selected]), pixels=int(counts[j]),
                candidates=[dict(part=names[k][0], pixels=int(counts[k])) for k in options])


def operation(q, target, proposal):
    if not isinstance(proposal,dict) or proposal.get("op") not in ("grab","push","scale","turn","smooth"):
        raise ValueError("修正案は grab・push・scale・turn・smooth から選びます")
    if set(proposal)&{"at","parts","view","on"}: raise ValueError("選んだ場所と部品は変更できません")
    return dict({"mirror":False}, **proposal, parts=[target["part"]], at=target["at"], view=[q["sheet"],q["view"]])


def select(q,root,out):
    if "plans" in q: raise ValueError("複数の修正案は variants で扱います")
    return evaluate(q,root,out,[q["edit"]] if "edit" in q else [])


def variants(q,root,out):
    if "edit" in q: raise ValueError("修正案は plans にまとめてください")
    plans = q["plans"]
    if not isinstance(plans,list) or not 2<=len(plans)<=12:
        raise ValueError("plans に修正案を2〜12個指定します")
    return evaluate(q,root,out,plans)


def evaluate(q,root,out,plans):
    from ..sew.desk import Sewing
    from ..edit import Desk
    from ..spec import validate_edits
    sh,i = q["sheet"],q["view"]
    b = Sewing(root/q["project"])
    if sh not in b.sheets: raise ValueError("シートがありません")
    meta = b.cams(sh)
    views = list(dict.fromkeys([i,*q.get("views",[])]))
    if any(type(j)!=int or not 0<=j<len(meta["cams"]) for j in views):
        raise ValueError("向きが範囲外です")
    if len(plans)>1 and len(views)<2: raise ValueError("比較には別の向きも指定します")
    target = choose(b,q,out)
    if not plans: return dict(selection=target, summary=dict(part=target["part"]))
    tiles = maps.panels(b.sheets[sh].with_suffix(".png"),meta,views,512)
    cams = {}
    for j in views:
        a,c = b.panel(sh,j)
        size = (round(512*a.shape[1]/len(a)),512)
        cams[j] = (dict(c),size,maps.solid(tiles[j][None]),maps.alignment(tiles[j]))
    def capture():
        b.ready(sh)
        samples = {}
        for j,(c,size,ref,alignment) in cams.items():
            ids = b.shot.surface(c,size,b.fix)[0]
            silhouette = ids>=0
            scope = np.isin(ids,[k for k,p in enumerate(b.shot.names) if p[0]==target["part"]])
            mismatch = silhouette ^ ref
            clay = b.draw(sh,j,size,(.5,.5,1.),"clay")
            pic = clay.copy()
            pic[mismatch & ref] = (36,124,241)
            pic[mismatch & ~ref] = (236,54,42)
            samples[j] = (pic,scope,int(mismatch.sum()))
        return samples
    base = capture()
    original = {n:p.V.copy() for n,p in b.parts}
    normals = {n:None if p.N is None else p.N.copy() for n,p in b.parts}
    marks = dict(b.shot.b.landmarks)
    pose = b.shot.V.copy()
    rows = []
    for index,plan in enumerate(plans,1):
        op = operation(q,target,plan)
        validate_edits([op],allow_cli=True)
        action = op.copy()
        effect = Desk.do(b,action.pop("op"),**action)
        changes = {n:float(np.linalg.norm(p.V-original[n],axis=1).max()) for n,p in b.parts if len(p.V)}
        changed = {n:d for n,d in changes.items() if d>1e-7}
        if set(changed)-{target["part"]}: raise ValueError("選択外も動くため、部品名の前方一致を確認してください")
        after = capture()
        charts,stats = [],[]
        for j,(_,size,_,alignment) in cams.items():
            first,mask,d0 = base[j]
            last,other,d1 = after[j]
            delta = mask^other
            hold = [k for k in maps.KINDS if not alignment.get(k,{}).get("aligned")]
            stats.append(dict(view=j,before_px=d0,after_px=d1,change_px=d1-d0,
                              visible_change_px=int(delta.sum()),hold=hold))
            charts.append(diagnostic.strip(f"{sh}   #{j}    案 {index}",
                ["設定画","元の外形差","案の外形差","可視範囲の変化"],
                [tiles[j][None],first,last,mark(last,delta)],
                f"外形差 {d0} → {d1} px    選択部品の変化 {delta.sum()} px    "+("参考値・位置要確認" if hold else "")))
        Image.fromarray(np.concatenate(charts)).save(out/f"plan{index}.png")
        save(out/f"plan{index}.json",op)
        rows.append(dict(index=index,op=op,effect=effect,displacement_m=changed,views=stats))
        # 衣装の組み立て後の形を保存。履歴の再適用では、体に沿わせた服と肌の順が変わり得る。
        b.ops.pop()
        for n,p in b.parts:
            p.V,p.N = original[n],normals[n]
        b.shot.b.landmarks.update(marks)
        b._put(effect["動いた部品"])
        b.ready(sh)
        if not np.allclose(pose,b.shot.V,rtol=0,atol=1e-7):
            raise ValueError("元の形に復元できません")
    return dict(selection=target, plans=rows,summary=dict(part=target["part"],plans=len(plans),saved=False))
