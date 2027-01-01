# Copyright (c) 2026 Lida
"""MP23。体型別の結果を1枚の表で見せ、故障のコマの図・編集机の表示へつなぐ。"""
from html import escape
from pathlib import Path
import numpy as np
from . import design
from .checks import BAD,NONE,NOTE,OK,ORDER,OUT
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar

COLOR = {OK:"#237A5A",NOTE:"#B57618",BAD:"#B83B3B",NONE:"#4C586C",OUT:"#384050"}
STYLE = HALO_REVIEW_CSS + """
main{max-width:1520px;margin:auto;padding:22px 24px 44px}
table{font-size:13.5px}
td,th{border:1px solid var(--halo-border);padding:7px 9px;text-align:left;vertical-align:top}
th{background:rgba(9,10,13,.7);font-weight:600;white-space:nowrap}
.s{color:#EDF0F5;border-radius:2px;padding:1px 8px;font-size:12px;font-weight:600;white-space:nowrap;display:inline-block}
details{margin:4px 0}
summary{cursor:pointer;color:var(--halo-crystal-bright)}
.g{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px}
.g figure{margin:0;background:var(--halo-surface);border:1px solid var(--halo-border);padding:6px;max-width:460px}
.g img{width:100%}
figcaption{font-size:12.5px;color:var(--halo-ink-dim);padding-top:4px}
code{background:var(--halo-void);border:1px solid var(--halo-border);color:var(--halo-crystal-bright);padding:1px 6px;font-family:var(--halo-mono);font-size:12px;user-select:all}
.w{overflow-x:auto}
"""


def tag(state):
    return f'<span class="s" style="background:{COLOR.get(state,"#4C586C")}">{state}</span>'


def page(out,summary,rows):
    esc = lambda v: escape(str(v))
    bodies,tasks = summary["bodies"],summary["tasks"]
    total = summary["total"]
    h = [f'<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>体型別の動きの試験 ｜ LidaHaloEngine</title><style>{STYLE}</style><main>',
         halo_brand_bar("体型別の動きの試験", f"{len(bodies)} 体型 · {len(tasks)} 課題"),
         "<h1>体型別の動きの試験</h1>",
         "<p>"+"　".join(f"{tag(k)} {v}組" for k,v in total["states"].items())+f"　入れた故障 {total['faults']['tried']}件中 {total['faults']['detected']}件を検出、入れられなかった物 {total['faults']['not_tried']}件</p>",
         *([f"<p>関節・支持の補正　故障 {total['repairs']['tried']}件中 {total['repairs']['cured']}件を解消"+"".join("<br>直せない："+esc(f"{x['body']}　{x['task']}　{x['name']}　{'・'.join(x['reasons'])}") for x in total["repairs"]["left"])+"</p>"] if "repairs" in total else []),
         "<p>未測定が1つでもある組は、故障がなくても「正常」にしていません。測っていない物："+esc("、".join(summary["not_tested"]))+"</p>"]
    h.append('<div class="w"><table><tr><th>課題</th>'+"".join(f"<th>{esc(b)}</th>" for b in bodies)+"</tr>")
    for n in tasks:
        h.append(f"<tr><th>{esc(n)}</th>")
        for b in bodies:
            c = summary["table"][b][n]
            f = c["faults"]
            line = f'<a href="#{esc(b)}/{esc(n)}">{tag(c["state"])}</a>'
            if f["tried"]:
                line += f' 故障例 {f["detected"]}/{f["tried"]}'
            if c.get("reason"):
                line += "<br>"+esc(c["reason"])
            bad = [q["check"] for q in c[BAD]]
            line += "".join("<br>"+esc(k)+" "+esc("・".join(v)) for k,v in (("故障",bad),("未測定",[q["check"] for q in c[NONE]] if not c.get("reason") else [])) if v)
            h.append(f"<td>{line}</td>")
        h.append("</tr>")
    h.append("</table></div>")
    for b in bodies:
        for n in tasks:
            r = rows[b,n]
            folder = Path(out)/b/n
            h.append(f'<h2 id="{esc(b)}/{esc(n)}">{esc(b)}　{esc(n)}　{tag(r["state"])}</h2>')
            if not r["solved"]:
                h.append(f"<p>{esc(r['reason'])}</p>")
                continue
            build = r["conditions"]["same"]["体格"]
            h.append(f'<p>身長 {build["height_m"]:g} m　脚 {build.get("leg_m",0):g} m　腕 {build.get("arm_m",0):g} m　骨 {r["conditions"]["same"]["骨"]["count"]}　部品 {len(r["conditions"]["same"]["服"]["parts"])}　{r["frames"]}コマ・{r["fps"]}fps</p>')
            h.append('<div class="w"><table><tr><th>検査</th><th>結果</th><th>部位とコマ（0始まり）</th></tr>')
            groups = [("",r["checks"])]+[(w+"：",v) for w,v in r.get("others",{}).items()]
            for who,found in groups:
                for name in [k for k in [*ORDER,"基準との照合"] if k in found]:
                    v = found[name]
                    if who and v["state"] in (OK,OUT):
                        continue
                    text = esc(v.get("reason",""))
                    if name=="基準との照合" and "max_mm" in v:
                        text += f'{v["frames"]}コマ・{v["bones"]}関節　最大の差 {v["max_mm"]:g} mm'
                    text += "<br>".join(f'{tag(e["grade"])} {esc(e["text"])}　[{e["first"]}〜{e["last"]}]　<code>python -m halo motion-bodies --open "{esc(folder)}" --frame {e["frame"]}</code>' for e in v["events"][:14])
                    if len(v["events"])>14:
                        text += f'<br>ほか {len(v["events"])-14} 件は trial.json'
                    h.append(f"<tr><td>{esc(who+name)}</td><td>{tag(v['state'])}</td><td>{text}</td></tr>")
            h.append("</table></div>")
            if r["faults"]:
                h.append("<details><summary>わざと入れた故障</summary><table><tr><th>入れた故障</th><th>結果</th><th>見つけた部位とコマ</th></tr>")
                for f in r["faults"]:
                    if f["state"]==NONE:
                        h.append(f'<tr><td>{esc(f["name"])}</td><td>{tag(NONE)}</td><td>{esc(f["reason"])}</td></tr>')
                        continue
                    e = f["expect"]
                    found = "<br>".join(f'{esc(q["text"])}　[{q["first"]}〜{q["last"]}]' for q in f["hits"]) or "見つからない"
                    if "repair" in f:
                        q = f["repair"]
                        found += "<br>補正："+("採用" if q["applied"] else "元へ戻した")+f'　入れる前との差 最大 {q["distance_mm"]["mm"]:g} mm（{esc(q["distance_mm"]["bone"])}・{q["distance_mm"]["frame"]}コマ）　残り {len(q["left"])}件・悪化 {len(q["worse"])}件'
                    h.append(f'<tr><td>{esc(e["text"])}　[{e["frames"][0]}〜{e["frames"][-1]}]</td><td>{tag(OK if f["detected"] else BAD).replace(OK,"検出").replace(BAD,"見逃し")}</td><td>{found}</td></tr>')
                h.append("</table></details>")
            shots = sorted((folder/"図").glob("*.png")) if (folder/"図").is_dir() else []
            if shots:
                h.append('<div class="g">'+"".join(f'<figure><img src="{esc(b)}/{esc(n)}/図/{esc(s.name)}" loading="lazy"><figcaption>{esc(s.stem)}</figcaption></figure>' for s in shots)+"</div>")
    h.append("</main></html>")
    (Path(out)/"index.html").write_text("\n".join(h),"utf8")


VIEWS = (("正面",0),("斜め",45),("横",90),("後ろ",180))


def strip(s,rows,path,bone=None,cell=(230,380),note=""):
    """rows = [(見出し, Plan, コマ)]。4方向と、bone の寄りを、色付きと無地で並べる。bone には印を付ける。

    髪も服もない標準の素体は、目鼻も肌色もない灰色の人形として、無地だけで描く。"""
    s.R.clear()
    s._cleared = True           # 次に場面を描くときは、背景ごと入れ直す
    plain = s.base.info.get("made_by")=="halo.body" and s.spec["character"]["outfit"]["type"]=="none"
    kept = {}
    for part in s.base.parts.values():
        if plain:
            if part.name!="Face.Skin":
                continue
            for m in part.mats:
                kept[id(m)] = m,m.color,m.texture,m.vcol
                m.color,m.texture,m.vcol = (.36,.42,.48),None,False
        s.R.add(part,s.rig.i)
    try:
        board = _strip(s,rows,bone,cell,note,("toon",) if plain else ("toon","clay"))
    finally:
        for m,*old in kept.values():
            m.color,m.texture,m.vcol = old
    path.parent.mkdir(parents=True,exist_ok=True)
    board.save(path)


def _strip(s,rows,bone,cell,note,presets):
    from PIL import Image,ImageDraw
    from ..core.render import orbit,perspective
    from ..film import video
    from .. import film
    from ..stage import with_look
    font,small = video.font(16),video.font(13)
    W,H = cell
    left = 118
    columns = len(VIEWS)+(bone is not None)
    board = Image.new("RGB",(left+W*columns,26+H*len(rows)*len(presets)),"#eef3f8")
    pen = ImageDraw.Draw(board)
    for i,(name,_) in enumerate(VIEWS):
        pen.text((left+i*W+8,4),name,font=font,fill="#17293c")
    if bone is not None:
        pen.text((left+len(VIEWS)*W+8,4),"寄り",font=font,fill="#17293c")
    tall = s.scale*s.base.height
    index = None if bone is None else s.rig.i[bone]
    y = 26
    for title,p,f in rows:
        s.R.pose(s.base,p.D,p.P,f,p.root[f],film.frame_of(p.w,f))
        # 見出しの違う行でも同じ場所から見る
        first = rows[0][1]
        hips = first.P[s.rig.i["Pelvis"],f]@first.root[f,:3,:3].T+first.root[f,:3,3]
        center = hips+[0,0,-.02*tall]
        spot = None if index is None else p.P[index,f]@p.root[f,:3,:3].T+p.root[f,:3,3]
        aim = None if index is None else first.P[index,f]@first.root[f,:3,:3].T+first.root[f,:3,3]
        turned = np.degrees(np.arctan2(*(p.root[f,:3,:3]@[1.,0,0])[[0,1]]*[1,-1]))
        for preset in presets:
            x = left
            shots = [(center,yaw+turned,2.2*tall,30) for _,yaw in VIEWS]
            if index is not None:
                # 部位の外側・やや前から寄る
                side = 1 if bone.endswith(".L") else -1 if bone.endswith(".R") else .5
                shots.append(((spot+aim)/2,62*side+turned,.86*tall,30))
            for k,(point,yaw,far,fov) in enumerate(shots):
                _,view = orbit(point,yaw,4,far)
                proj = perspective(fov,W/H)
                img = Image.fromarray(s.R.frame(view,proj,s.sky,with_look(preset,s.look),(W,H),focus=point).copy()[:,:,:3])
                if spot is not None:
                    h = proj@view@np.r_[spot,1.]
                    if h[3]>0:
                        px,py = (h[0]/h[3]+1)*W/2,(1-h[1]/h[3])*H/2
                        r = 26 if k==len(VIEWS) else 13
                        ImageDraw.Draw(img).ellipse((px-r,py-r,px+r,py+r),outline="#e0492f",width=3 if k==len(VIEWS) else 2)
                board.paste(img,(x,y))
                x += W
            for j,line in enumerate([*title.split("\n"),f"f{f}"]):
                pen.text((8,y+10+j*21),line,font=font if j==0 else small,fill="#17293c")
            y += H
    if note:
        pen.text((8,5),note,font=small,fill="#b3261e")
    return board


def safe(text):
    return "".join("_" if c in '\\/:*?"<>|' else c for c in text)[:60]


def show(folder,frame=None):
    """編集机と同じ表示で1件を開き、指定のコマへ移る。"""
    import tkinter as tk
    from .viewer import Viewer
    from ..ui import theme as T
    folder = Path(folder).resolve()
    if not (folder/"result.json").is_file():
        row = folder/"trial.json"
        raise ValueError(design.read(row)["reason"] if row.is_file() else f"結果がありません {folder}")
    root = tk.Tk()
    root.title(f"Lida Halo   /   体型別の試験　{folder.parent.name}　{folder.name}")
    T.apply(root)
    root.geometry("980x820")
    T.header(root, "BODY MATRIX", subtitle_text=f"{folder.parent.name}  /  {folder.name}", compact=True).pack(fill="x")
    viewer = Viewer(root)
    viewer.pack(fill="both",expand=True)
    viewer.show(folder)
    if frame is not None:
        root.update_idletasks()
        viewer.seek(frame)
    root.protocol("WM_DELETE_WINDOW",lambda:(viewer.release(),root.destroy()))
    root.mainloop()
    return dict(opened=str(folder),frame=frame)
