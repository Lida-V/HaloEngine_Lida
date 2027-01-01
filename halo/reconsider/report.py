"""採用版と、次に再検査できる記録を同じ場所へ書く。"""
from pathlib import Path
from html import escape
from io import BytesIO
from ..production.execute import _new
from ..production import detail_views,feathers
from ..production.detail import face_counts
from .history import read,digest,commit
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar


def render(out,job,record):
    motion = out/"motion.glb"
    turn = read(out/"loop.json")["selected"]
    verified = read(out/"verified.json")
    focus = next((x["frame"] for x in verified if x["after"]<x["before"]),record.get("view_frame",0))
    detail_views.orbit_check(motion,out,focus)
    feathers.compare_render(Path(job["source"]),motion,out,dict(record,view_frame=turn["key"] if turn else focus))
    detail_views.render(Path(job["project"]),out,source=motion)
    for change in read(out/"inside.json"):
        if change["accepted"] and change["part"]=="Lash.Upper.R":
            eyelids(Path(job["source"]),motion,out,change["frame"])
            break


def eyelids(source,motion,out,f):
    from ..core.render import Renderer,orbit,perspective
    from ..core.replay import Replay
    from .. import spec
    from PIL import Image
    import numpy as np
    engine = Renderer()
    sheet = Image.new("RGB",(3*400,2*400))
    cfg = spec.normalize({})
    sky = dict(cfg["world"]["sky"],clouds=0.)
    for i,path in enumerate((source,motion)):
        obj = Replay(path)
        pts = obj.vertices(f)
        engine.clear()
        for k,v in pts.items():
            engine.add(obj.parts[k],V=v)
        head = pts["L1 | Sclera.R"].mean(0)
        for j,(preset,yaw) in enumerate((("toon",0),("toon",-38),("clay",-38))):
            _,view = orbit(head,yaw,0,.75)
            rgb = engine.frame(view,perspective(7,1),sky,dict(cfg["look"],preset=preset),
                               (400,400),head=head,vignette=0.).copy()
            sheet.paste(Image.fromarray(np.asarray(rgb)[:,:,:3]),(j*400,i*400))
    _save_eye(out,sheet)


def _save_eye(out,sheet):
    buffer = BytesIO()
    sheet.save(buffer,format="PNG")
    _new({out/"eye.png":buffer.getvalue()})



def publish(out,job,record):
    def get(k):
        return read(out/(k+".json"))
    source = Path(job["source"])
    if digest(source)!=job["input"] or digest(Path(job["project"])/"studio/result.json")!=job["studio"]:
        raise ValueError("計測中に入力が変更されました")
    rows = get("verified")
    a,b,parts,warnings = face_counts(rows,get("regions"))
    old,new = [{(x["part"],i,x["frame"]) for x in rows for i in x[key]}
               for key in ("faces_before","faces_after")]
    spans = get("intervals")
    if new-old or any(x["worse"] for x in spans) or get("blocked"):
        raise ValueError("前後の比較で悪化したため保留")
    arcs = get("arcs")["summary"]
    original = read(source.parent/"arcs.json")["summary"]
    hair,side,inside = get("hair-all"),get("wing-changes"),get("inside")
    wing = get("loop")["selected"]
    selected = out/"motion.glb"
    result = dict(reconsider={k:job[k] for k in ("protect","exclude","withdraw")},
                  scope="actor.mesh",engine_step="sweep",before=a,after=b,parts=parts,
                  frames=record["frames"],warnings=warnings,new_face_frames=len(new-old),
                  distinct_faces=[len({(k,i) for k,i,f in table}) for table in (old,new)],
                  checked=True,ok=False,executed=True,improved=b<a or bool(wing) or any(x["accepted"] for x in inside),
                  quality="変形・交差・未確定を別集計。残件あり",arcs=arcs,wing_changes=side,
                  source=str(source),actor_folder=job["project"],selected=selected.name,glb_file=str(selected.resolve()),
                  selected_sha256=digest(selected),review=str((out/"review.html").resolve()))
    def hits(data):
        return data["coarse"]+data["inner"]
    metrics = [("面の伸びと縮み",a,b),("重複を除いた面",*result["distinct_faces"])]
    if job.get("ignored"):
        from .history import pending_count
        metrics.append(("部品間の未確定（髪と羽の組を除く）",
                        pending_count(read(source.parent/"arcs.json"),job["ignored"]),
                        pending_count(get("arcs"),job["ignored"])))
    else:
        metrics.extend([("髪と羽の交差",hits(hair["before"]),hits(hair["after"])),
                        ("部品間の未確定",original["unresolved"],arcs["unresolved"])])
    metrics.extend([("途中だけの自己交差",original["self_pairs"]["inner"],arcs["self_pairs"]["inner"]),
                    ("部品内の未確定",original["self_pairs"]["unresolved"],arcs["self_pairs"]["unresolved"])])
    table = "".join(f"<tr><th>{k}</th><td>{x:,}</td><td>{y:,}</td></tr>" for k,x,y in metrics)
    lines = "".join(f"<li>{x['frame']} → {x['frame']+1} コマ　{escape(' / '.join(x['parts']))}　{x['delta']:+,} 組</li>" for x in side)
    details = [f"{x['frame']} コマ　{escape(x['part'])} の変形 {x['before']} → {x['after']} 件"
               for x in rows if x["after"]<x["before"]]
    for x in inside:
        if x["accepted"]:
            details.append(f"{x['frame']} コマ　{escape(x['part'])} の自己交差を16分割と32分割で再検査")
    if wing:
        details.append(f"{wing['key']} コマ　{escape(wing['wing'])} の付け根を胸の座標で {escape(str(wing['mm']))} mm 移動")
        for x in wing["fine"]["hair"]:
            details.append(f'{x["frame"]} → {x["frame"]+1} コマ　髪と羽の32分割での交差の増減 {x["confirmed"]:+,} 組、未確定を含む増減 {x["possible"]:+,} 組')
    steps = "".join(f"<li>{x}</li>" for x in details)
    eye = ('<h2>右目の比較</h2><p>上段は入力、下段は採用版です。</p><img src="eye.png" alt="閉じた右目を正面、斜め、無地で比較">'
           if (out/"eye.png").exists() else "")
    page = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>歩行の再検査 ｜ LidaHaloEngine</title>
<style>{HALO_REVIEW_CSS}
body{{max-width:1040px;margin:0 auto;padding:24px 4vw 48px}}
video{{max-height:56vh}}
</style>
{halo_brand_bar("AP11 / 歩行の再検査", f"{record['frames']} コマ")}
<h1>歩行の再検査</h1>
<video controls muted playsinline src="preview.mp4"></video>
<p><a href="motion.glb">採用GLB</a>　<a href="result.json">検査結果</a>　<a href="history.json">適用範囲</a>　<a href="arcs.json">全身の曲線</a></p>
<h2>変更と残件</h2><ul>{steps}</ul>
<p>表の曲線検査は全区間を16分割で比較しています。</p><table><tr><th>項目</th><th>入力</th><th>採用版</th></tr>{table}</table>
<p>変形は面とコマの延べ件数、交差は区間と三角形の組の延べ件数です。交差には意図的な重なりも含まれます。
未確定は交差の有無を判定し切れなかった組です。今回の検査で全ての貫通の解消は保証できません。</p>
<p><a href="retry.json">表面の再試行</a>　<a href="inside.json">自己交差</a>　<a href="loop.json">羽の採否</a>　<a href="wing-changes.json">左右の増減</a></p>
<h2>羽の比較</h2><ul>{lines}</ul><p>上段は入力、下段は採用版です。</p><img src="comparison.png" alt="羽を4方向から比較">
<h2>全身を15度ずつ確認</h2><img src="orbit.png" alt="24方向の立体形状">
{eye}<h2>顔と無地の確認</h2><img src="views.png" alt="4方向からの顔">
<p><a href="angles.png">距離と角度の比較</a>　<a href="detail.png">同じ視点からの拡大</a></p></html>"""
    commit(out,job,publication=(result,page))
    return result
