"""AP08。保存済みの人物を直接再生し、面の補正、全身交差、撮影条件の違いを確認する。"""
from collections import Counter
from html import escape
import json
from pathlib import Path

import numpy as np

from ..core.replay import Replay
from . import body_view,full_cross,refine,relief,visual,contact,wing_clearance
from .execute import save
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar


def camera_checks(base,out,record,height):
    mesh = Replay(base/"studio/motion.glb")
    ids = body_view.shoulder_skin(mesh)
    mesh.parts = {k:p for k,p in mesh.parts.items() if k in
                  ("Face.Skin","Nose.Light","L1 | Sclera.L","L1 | Sclera.R")}
    values = [body_view.shoulder_span(mesh.vertices(f)["Face.Skin"][ids],row,height)
              if ids is not None else None for f,row in enumerate(record["timeline"])]
    face = visual.inspect(base/"studio",record,out/"faces",mesh=mesh)
    save(out/"visual.json",dict(samples=face["samples"],shoulder=values))


def face_counts(rows,regions):
    summary = {}
    for k in sorted({x["part"] for x in rows}):
        marked = [x for x in rows if x["part"]==k]
        worst = max(marked,key=lambda q:q["after"])
        summary[k] = dict(before=sum(x["before"] for x in marked),after=sum(x["after"] for x in marked),
                          frame=worst["frame"],peak_mm=max(x["peak_mm"] for x in marked))
    if regions and "Face.Skin" in summary:
        body = summary.pop("Face.Skin")
        for k,label in (("head","肌（頭部）"),("body","肌（頭部以外）")):
            a,b = regions[k]
            summary[label] = dict(before=a,after=b,frame=None,peak_mm=None)
        if any(sum(x[i] for x in regions.values())!=body[key] for i,key in enumerate(("before","after"))):
            raise ValueError("肌の部位別集計が一致しません")
    a,b = [sum(x[k] for x in rows) for k in ("before","after")]
    warnings = [sum(int(x[k][i]>0) for x in rows for k in ("stretch","collapse")) for i in range(2)]
    return a,b,summary,warnings


def summarize(out):
    def read(file):
        return json.loads((out/file).read_bytes())
    before,after = read("cross/cross.json"),read("selected/cross.json")
    checks,rows = read("pairs.json"),read("verified.json")
    if before["triangles"]!=after["triangles"] or before["parts"]!=after["parts"]:
        raise ValueError("全身の比較に使った面数または部品数が不一致")
    if (not len(checks)==before["frames"]==after["frames"] or
            any(x["frame"]!=i or x["worse"] or a["total"]-b["total"]!=x["before"]-x["after"]
                for i,(a,b,x) in enumerate(zip(before["timeline"],after["timeline"],checks,strict=True)))):
        raise ValueError("交差の新規発生・延長、または全身と変更範囲の計測が不一致")
    v = read("visual.json")
    widths = [q for q in v["shoulder"] if q is not None]
    scores = Counter(x["pose"]["status"] for x in v["samples"])
    a,b,summary,warnings = face_counts(rows,read("regions.json"))
    peak = max(after["timeline"],key=lambda x:x["new_between"])
    counts = Counter()
    for frame in after["timeline"]:
        for p,q,_,n in frame["pairs"]:
            if p!=q and n:
                counts[p,q] += n
    angles = read("angles.json") if (out/"angles.json").is_file() else []
    lens = [sum(q[k]["status"]=="consistent" for q in angles) for k in ("pose","detail")]
    extras = {}
    if "intervals" in after:
        intervals = after["intervals"]
        totals = Counter()
        for row in after["timeline"]:
            if sum(row["contact"].values())!=row["total"] or row["contact"]["appeared"]!=row["new"]:
                raise ValueError("重なりの区分が全身の計測と一致しません")
            totals.update(row["contact"])
        extras["contact"] = dict(totals)
        extras["midpoints"] = dict(checked=len(intervals),only_mid=sum(t["only_mid"] for t in intervals),
                                   between=sum(t["between"] for t in intervals),
                                   peak=max(intervals,key=lambda t:t["between"])["start"] if intervals else None)
        sides = [q for q in angles if 70<=abs(q["yaw"])<=90]
        extras["profile"] = dict(samples=len(sides),**{k:sum(q[k]["status"]=="one_eye" for q in sides)
                                                       for k in ("pose","detail")})
    if (out/"mid-check.json").exists():
        mid_checks = read("mid-check.json")
        if [q["frame"] for q in mid_checks]!=[q["start"]+.5 for q in after["intervals"]]:
            raise ValueError("変更範囲の確認時刻と全身の検査時刻が一致しません")
        extras["midpoints"]["new_or_extended"] = sum(q["worse"] for q in mid_checks)
        extras["midpoints"]["changed"] = sum(q["after"]-q["before"] for q in mid_checks)
    selected = "motion.glb"
    if extras.get("midpoints",{}).get("new_or_extended"):
        final = read("retained-faces.json")
        ends,mid = read("retained-pairs.json"),read("retained-mid.json")
        if ([q["frame"] for q in ends]!=list(range(len(checks))) or [q["frame"] for q in mid]!=[q["frame"] for q in mid_checks]
                or any(q["worse"] for q in ends+mid) or sum(x["before"] for x in final)!=a):
            raise ValueError("区間再補正の記録が不一致または悪化")
        extras["initial_trial"] = dict(after=b,parts=summary,warnings=warnings,midpoints=extras.pop("midpoints"),
                                       contact=extras.pop("contact"),pairs_file="selected/cross.json")
        selected = "retained.glb"
        checks = ends
        _,b,summary,warnings = face_counts(final,read("retained-regions.json"))
        extras["midpoints"] = dict(checked=len(mid),new_or_extended=sum(t["worse"] for t in mid),
                                   changed=sum(t["after"]-t["before"] for t in mid))
    extras["selected"] = selected
    extras["whole_scan_file"] = after["file"]
    if (out/"wing-scan/cross.json").exists():
        shift = wing_clearance.compare(before["timeline"],read("wing-scan/cross.json")["timeline"],read("wing-shape.json"))
        rotation_checks = read("rotation.json")["checks"]
        rotation = wing_clearance.compare(after["timeline"],read("rotation-scan.json"),rotation_checks)
        rotation["edge_error_mm"] = max(x["edge_error_mm"] for x in rotation_checks)
        rotation["anchor_mm"] = max(x["anchor_mm"] for x in rotation_checks)
        extras["wings"] = dict(shift=shift,rotation=rotation)
    return dict(scope="actor.mesh",checked=True,executed=True,**extras,
                ok=selected=="motion.glb" and b==0 and peak["new_between"]==0 and not extras.get("midpoints",{}).get("only_mid")
                   and not extras.get("midpoints",{}).get("new_or_extended"),
                improved=b<a,before=a,after=b,parts=summary,warnings=warnings,
                angle_samples=len(angles),angle_consistent=lens,
                frames=len(checks),face=dict(scores),shoulder=float(np.median(widths)) if widths else None,
                shoulder_frames=len(widths),rest=after["rest"],triangles=after["triangles"],components=after["parts"],
                changed_crossings=sum(x["after"]-x["before"] for x in checks),new_or_extended=sum(x["worse"] for x in checks),
                peak_frame=peak["frame"],peak_new_between=peak["new_between"],
                pairs=[[p,q,n] for (p,q),n in counts.most_common(15)],
                source=before["file"],glb_file=str((out/selected).resolve()),review=str((out/"review.html").resolve()),
                quality="各コマと区間中点の計測。指定のない接触意図、完全内包、共面、連続時間の判定は未確認"
                if "midpoints" in extras else "コマ別の面と投影の計測。接触の意図、コマ間、完全に内側にある部品は未判定")


def publish(out,r):
    def jump(f):
        return "" if f is None else f'<button data-frame="{int(f)}">{int(f)} コマ</button>'
    table = "".join(f'<tr><th>{escape(k)}</th><td>{p["before"]}</td><td>{p["after"]}</td><td>{jump(p["frame"]) if p["after"] else "解消"}</td></tr>'
                    for k,p in r["parts"].items())
    pairs = "".join(f"<tr><th>{escape(a)}</th><td>{escape(b)}</td><td>{n:,}</td></tr>" for a,b,n in r["pairs"])
    width = f'{r["shoulder"]:.2%}' if r["shoulder"] is not None else "未測定"
    selected = r.get("selected","motion.glb")
    clip = "retained.mp4" if selected=="retained.glb" else "preview.mp4"
    verified = "retained-faces.json" if selected=="retained.glb" else "verified.json"
    video = f'<video controls muted playsinline src="{clip}"></video>' if (out/clip).exists() else ""
    pictures = "".join(f'<h3>{label}</h3><a href="{key}.png"><img loading="lazy" src="{key}.png" alt="{label}"></a>'
                       for key,label in (("angles","距離と角度を変えた試写"),("detail","同じ位置からレンズを替えた確認図"),("views","目まわりと肩の4方向・無地"),
                                         ("orbit","歩行姿勢を15度ずつ確認"))
                       if (out/(key+".png")).exists())
    ok = r["face"].get("consistent",0)
    blink = r["face"].get("blink",0)
    a,b = r["warnings"]
    x,y = r["angle_consistent"]
    more = ""
    if "initial_trial" in r:
        t = r["initial_trial"]
        more += f"""<h2>区間で見つけた悪化を戻す</h2><p>最初の案は延べ{t['after']}件まで減りましたが、
        中点で新しい交差または交線の延長が{t['midpoints']['new_or_extended']}組ありました。関係する頂点だけを両端から戻しました。
        採用版の{r['midpoints']['checked']}区間の中点では新規・延長は0組です。
        <a href="retained-mid.json">採用版の中点</a>　<a href="retained-pairs.json">各コマ</a></p>
        <p>全身の交差の内訳は取り消し前の試作を使っています。採用版は変更した面とその周囲を再検査しました。</p>"""
    if "midpoints" in r:
        trial = r.get("initial_trial",r)
        mid,c,p = trial["midpoints"],trial["contact"],r["profile"]
        more += f"""<h2>横顔と遮蔽</h2><p>横顔 {p['samples']}条件で片目を確認できたのは通常 {p['pose']}、寄り {p['detail']}。
        one_eye は片目のみ確認、obscured は両目が隠れています。どちらも両目と鼻の位置の合格には含めません。</p>
        <h2>試作でコマの途中に現れた交差</h2><p>{mid['checked']}区間の中点で、両端にない交差は延べ {mid['only_mid']:,}組。
        うち別部品どうしは {mid['between']:,}組です。カットの切れ目は除外しています。中点以外は未検査です。</p>
        <p>各コマで重なりの指定に一致した組 {c['declared']:,}、休止時から続く意図不明の組 {c['unconfirmed']:,}、
        固定された接合の候補 {c.get('likely_attachment',0):,}、交線か深さが増えた組 {c['increased']:,}、休止時になかった組 {c['appeared']:,}。自己交差を含みます。</p>"""
        if "new_or_extended" in mid:
            more += f"""<p>補正前と同じ中間姿勢で比べると、変更範囲の交差の増減は {mid['changed']:+,}組、
            新規交差または交線延長は {mid['new_or_extended']:,}組です。
            <a href="mid-check.json">区間ごとの照合</a></p>"""
        if mid["peak"] is not None:
            more += f'<a href="selected/{mid["peak"]:06}-mid.json">部品間の交差が最多の区間　{mid["peak"]} → {mid["peak"]+1} コマ</a>'
    if "wings" in r:
        more += '<h2>背中の羽と髪</h2><p>上から羽を変えていない版、付け根を残してずらす試作、付け根を中心に回す試作です。試作の変更は採用版に含めていません。</p>'
        for k,label in (("shift","移動"),("rotation","回転")):
            t = r["wings"][k]
            old,new = t["before"],t["after"]
            count = t["increased_in_frames"]
            more += f"""<p>{label}案　髪との交差 {old['hair']:,} → {new['hair']:,}組。
            羽の内部で増えたコマ {count['self']}、髪以外の部品との交差が増えたコマ {count['others']}。
            試作のコマ間は未検査です。</p>"""
        more += '<a href="wings.png"><img loading="lazy" src="wings.png" alt="羽の比較"></a>'
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>人物の再検査 · LidaHaloEngine</title><style>{HALO_REVIEW_CSS}
body{{max-width:1040px;margin:0 auto;padding:24px 3vw 48px}}
video{{max-height:58vh}}
strong{{color:var(--halo-gold-bright)}}
</style>{halo_brand_bar("人物の再検査", f"{r['frames']} コマ")}<h1>面の縮みと伸び　{r["before"]} → {r["after"]}</h1>
<p>コマごとの延べ面数です。部品・種類・コマでまとめた警告は {a}件 → {b}件。肌は各頂点に最も強く効く骨を使い、三角形の過半数で頭部を分けています。</p>
{video}<p><a href="{selected}">補正後のGLB</a>　<a href="result.json">検査結果</a>　<a href="{verified}">各コマの変形</a></p>
<table><tr><th>部品</th><td>初回</td><td>補正後</td><td>残りの多いコマ</td></tr>{table}</table>
<h2>肩の外幅と目印</h2><p>腕を下ろした{r["shoulder_frames"]}コマの肩の外幅は身長比 <strong>{width}</strong>。髪、羽、衣装は除きました。</p>
<p>元の試写で両目と鼻が投影位置と整合したのは{ok}コマ、まばたきは{blink}コマ。顔の大きさと向きに対する構図の評価は別です。<a href="visual.json">目印の記録</a></p>
<p>距離と角度の{r["angle_samples"]}条件で、投影と整合したのは通常の画角で{x}条件、同じ位置から寄った検査で{y}条件です。<a href="angles.json">角度別の記録</a></p>
<p>consistent は投影と整合、limited は画素不足や横顔、unknown は推定が不安定、mismatch は位置に差があります。寄りの検査で元の映像を合格に変更しません。</p>
{pictures}
{more}
<h2>全身の交差</h2><p>{r["components"]}部品・{r["triangles"]:,}三角形。休止時は自己交差を含め{r["rest"]:,}組。採用版の各コマで補正による新しい交差・交線の延長は{r["new_or_extended"]}組です。</p>
<p>下表は試作で休止時には交差していなかった別部品同士の面の組を、コマごとに数えた上位15組です。最多は{jump(r["peak_frame"])}の{r["peak_new_between"]:,}組。衣装の重なりや付け根も含み、見える貫通の件数とは異なります。下表には完全な内包、共面、コマ間を含めません。</p>
<table><tr><th>部品</th><td>相手</td><td>延べ組数</td></tr>{pairs}</table>
<p><a href="cross/cross.json">初回の全身検査</a>　<a href="selected/cross.json">試作の全身検査</a>　<a href="pairs.json">変更範囲の照合</a></p>
<script>const v=document.querySelector("video");if(v)document.querySelectorAll("button").forEach(b=>b.onclick=()=>{{
v.pause();const seek=()=>{{v.currentTime=(Number(b.dataset.frame)+.5)*v.duration/{r["frames"]}}};
if(v.readyState)seek();else v.addEventListener("loadedmetadata",seek,{{once:true}});v.scrollIntoView({{block:"center"}})}})</script></html>"""
    (out/"review.html").write_text(html,"utf8")


def run(folder,out,plan_only=False):
    folder = Path(folder).resolve()
    prior = json.loads((folder/"result.json").read_bytes())
    base = folder
    source = base/"studio/motion.glb"
    if prior.get("scope")=="actor.mesh":
        selected = prior.get("selected","motion.glb")
        if selected not in ("motion.glb","retained.glb") or not prior.get("checked") or not (folder/selected).is_file():
            raise ValueError("検査済みの人物のGLBが必要です")
        source = folder/selected
        base = Path(prior["actor_folder"]) if "actor_folder" in prior else Path(prior["source"]).parents[1]
    actor,_,_,record,_ = refine.load(base)
    config = folder/"contacts.json"
    declared = json.loads(config.read_bytes()) if config.exists() else []
    if not isinstance(declared,list) or not all(isinstance(p,list) and len(p)==2 and
            all(isinstance(k,str) and k for k in p) for p in declared):
        raise ValueError("contacts.json は部品名2個ずつの配列で指定してください")
    if record["glb"]["main"]["result"]!="合格" or not (base/"studio/preview.mp4").is_file():
        raise ValueError("検査済みのGLBと試写が必要です")
    repeat = prior.get("scope")=="actor.mesh" and "selected" in prior
    if plan_only:
        cycle = prior.get("engine_step")=="sweep"
        feedback = cycle and "arcs" in prior
        return dict(scope="actor.mesh.plan",ok=True,checked=False,executed=False,frames=record["frames"],
                    source=str(source),declared=declared,
                    steps=(["surface","adjacent_poses","swept_faces","rigid_wings",
                            *(["curve_feedback","repair_recheck"] if feedback else []),
                            *(["curved_interpart"] if cycle else []),
                            *(["curved_self","seam_contact"] if feedback else []),
                            *(["local_recheck"] if feedback and "self_pairs" in prior["arcs"] and (source.parent/"hair-all.json").is_file() else []),"attachments","occlusion","views"]
                           if repeat else ["surface","motion","glb","all_triangle_pairs","midpoints","wings","shoulder","face","views"]))
    if not out:
        raise ValueError("別の出力先を指定してください")
    dest = Path(out).resolve()
    if dest.is_relative_to(base) or dest.is_relative_to(folder):
        raise ValueError("元の試験フォルダの外を指定してください")
    mesh = Replay(source)
    if any(k not in mesh.parts for pair in declared for k in pair):
        raise ValueError("指定した部品をGLBで確認できません")
    if repeat:
        from .sweep import run
        return run(source,dest,base,mesh,record,declared,prior)
    if base!=folder:
        relief.verify(Path(prior["source"]),source,record)
    dest.mkdir(parents=True,exist_ok=False)
    if declared:
        save(dest/"contacts.json",declared)
    changes,rows = relief.propose(mesh,record,lambda row:None)
    relief.steady(mesh,changes,record["cuts"])
    save(dest/"rows.json",rows)
    trial = dest/"candidate.glb"
    relief.export(source,trial,mesh,changes)
    del mesh,changes
    save(dest/"verified.json",relief.verify(source,trial,record))
    save(dest/"regions.json",relief.regional(Replay(source),Replay(trial)))
    comparison = relief.recheck(source,trial)
    save(dest/"pairs.json",comparison)
    if any(x["worse"] for x in comparison):
        raise ValueError("変更した面で交差が悪化したため保留しました")
    mid = relief.recheck(source,trial,intervals=record["cuts"])
    save(dest/"mid-check.json",mid)
    if any(x["worse"] for x in mid):
        relief.retained(source,trial,dest,record,mid)
    trial.rename(dest/"motion.glb")
    full_cross.scan(source,dest/"cross")
    contact.scan(dest/"motion.glb",dest,record,declared)
    wings = wing_clearance.trial(source,dest,record)
    if wings:
        full_cross.scan(wings,dest/"wing-scan")
        rotated = wing_clearance.pivot(dest/"motion.glb",dest)
        wing_clearance.wing_scan(rotated,dest)
        wing_clearance.views(dest,record)
    from .. import spec
    from ..motion_studio.design import read
    height = spec.normalize(read(actor/"project.json"))["character"]["body"]["height"]
    camera_checks(base,dest,record,height)
    from .detail_views import render,orbit_check
    chosen = dest/"retained.glb" if (dest/"retained.glb").exists() else dest/"motion.glb"
    render(base,dest,source=chosen)
    orbit_check(chosen,dest,record.get("view_frame",record["frames"]//2))
    result = summarize(dest)
    result["actor_folder"] = str(base)
    save(dest/"result.json",result)
    publish(dest,result)
    return result
