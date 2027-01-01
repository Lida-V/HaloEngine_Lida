"""連続検査の範囲、選択と保留を明示して比較できるようにする。"""
import hashlib
from html import escape
import json
from . import feathers
from .execute import save
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar


def publish(out,source,base,record):
    from .detail import face_counts
    def read(path):
        return json.loads((out/path).read_bytes())
    chosen = out/"motion.glb"
    with chosen.open("rb") as file:
        digest = hashlib.file_digest(file,"sha256").hexdigest()
    a,b,parts,warnings = face_counts(read("verified.json"),read("regions.json"))
    rows = read("intervals.json")
    expected = [start+i*.25 for start,n in record["cuts"] for i in range(4*n-3)]
    if [x["frame"] for x in rows]!=expected or any(x["worse"] for x in rows):
        raise ValueError("時刻の不足または変更面で交差が悪化")
    def crossings(items):
        spans = [x for x in items if "tested" in x]
        return dict(segments=len(spans),**{key:sum(x[key] for x in spans)
                    for key in ("new","extended","transient","uncertain","tested")})
    continuous = crossings(rows)
    first = crossings(read("intervals-0.json"))
    projections = read("angles.json")
    side = [q for q in projections if abs(q["yaw"]) in (70,90)]
    controls = read("occlusion.json")
    profile = dict(wide=sum(x["pose"]["status"]=="one_eye" for x in side),
                   paired=sum(x["paired"]["eyes"]==["L" if x["yaw"]>0 else "R"] for x in side),
                   samples=len(side),controls=len(controls),correct=sum(x["correct"] for x in controls))
    wing = read("combined.json")
    passage = "今回は羽の追加回転を行っていません。"
    if (out/"feathers.json").exists():
        report = read("feathers.json")
        wing.update(feathers.totals(report))
        wing["error_mm"] = max(x["error_mm"] for x in report["frames"])
        hair = wing["frames"]["hair"]
        mid = wing["midpoints"]["hair"]
        body = wing["frames"]["body"]
        state = "採用" if wing["accepted"] else "保留"
        rotation = f"左右それぞれ{report['angle']:g}度回し、" if report['angle'] else "角度を保って"
        if report.get("tilt") or report.get("spread_mm"):
            rotation = f"左右とも局所X軸に{report['tilt']:g}度傾け、外へ{report['spread_mm']:g} mm、"
        passage = f"""羽の骨を{rotation}後ろへ{report['back_mm']:g} mm、下へ{report.get('down_mm',0):g} mm移した案を{state}。
        元の羽を剛体として動かした場合との最大頂点差は {wing['error_mm']:.6f} mmです。
        髪との交差は各コマ合計で {hair['before']:,} → {hair['after']:,} 組、
        中点で {mid['before']:,} → {mid['after']:,} 組。肌とは各コマで {body['before']:,} → {body['after']:,} 組です。
        羽の集計は各コマと中点で左右を合計しています。羽の採否に使った姿勢は離散的です。
        <a href="feathers.json">羽の照合</a>"""
    attached = read("attachments.json")
    inferred = [x for x in attached if x["status"]=="likely_attachment"]
    counts = dict(groups=len(inferred),pairs=sum(x["count"] for x in inferred))
    counts["review"] = sum(x["count"] for x in attached if x["status"]=="review")
    extra = {}
    if (out/"loop.json").exists():
        loop = read("loop.json")
        history = loop["history"]
        extra["loop"] = dict(times=loop["times"],trials=len(history),selected=loop.get("selected"),
                             audit=loop.get("audit"))
        passage += f"""<p>前回の曲線検査から選んだ時刻 {', '.join(map(str,loop['times']))} コマで
        {len(history)}案を比較しました。全身の交差を検査したのは{sum('whole' in x for x in history)}案です。
        <a href="loop.json">反復と棄却の記録</a></p>"""
        if loop.get("local"):
            passage = passage.replace("後ろへ0 mm、下へ0 mm移した案","一部のコマだけ前後に動かした案")
            passage = passage.replace("羽の採否に使った姿勢は離散的です。","移動したコマの前後の曲線も検査しました。")
        decisions = []
        for trial in history:
            x,y,z,tilt = trial["step"]
            whole = trial.get("whole",{})
            conflicts = sorted({name for group in whole.values() for name,score in group.items()
                                if score["worse"] or score["detached"]})
            if conflicts:
                why = "全身の検査で悪化、または接触が消失（"+escape("、".join(conflicts))+"）"
            elif "skin" in trial:
                why = "肌との区間交差が増加" if trial["skin"] else "肌との区間検査を通過"
            elif "passed" in trial:
                why = f"前後の区間で {len(trial['keys'])} 候補のうち {len(trial['passed'])} 候補が通過"
            elif trial["step"]==loop.get("selected") and trial.get("accepted"):
                why = "採用"
            elif "audit" in trial and not trial["audit"]["improved"]:
                why = "曲線区間での改善が不足"
            else:
                why = "重点時刻での改善が不足" if not trial["accepted"] else "保留"
            if "pulse" in trial:
                why += "（"+ "、".join(f"{i}コマで後方移動を{delta*1000:+.2f} mm" for i,delta in enumerate(trial["pulse"]) if delta)+"）"
            decisions.append(f"<tr><td>{tilt:g}°</td><td>{x:g} / {y:g} / {z:g}</td><td>{why}</td></tr>")
        passage += '<table><tr><th>傾き</th><th>外・後・下（mm）</th><th>判断</th></tr>'+"".join(decisions)+"</table>"
        if "audit" in loop:
            a0,a1 = (loop["audit"][k] for k in ("before","after"))
            passage += f"""<p>同じ{len(loop["audit"]["frames"])}区間を16分割して再検査。
            髪と羽で交差を確認した面の組は延べ {a0['coarse']+a0['inner']:,} → {a1['coarse']+a1['inner']:,}、
            未確定は {a0['unresolved']:,} → {a1['unresolved']:,} です。
            <a href="curve-prior.json">入力</a>　<a href="curve-trial.json">候補</a></p>"""
    if (out/"hair-all.json").exists():
        whole = read("hair-all.json")
        extra["hair_curve"] = {k:whole[k] for k in ("before","after","worse")}
        h0,h1 = whole["before"],whole["after"]
        passage += f"""<p>髪と羽の全{len(whole['intervals'])}区間で交差を確認した面の組は延べ
        {h0['coarse']+h0['inner']:,} → {h1['coarse']+h1['inner']:,}、
        未確定は {h0['unresolved']:,} → {h1['unresolved']:,}。交差数が増えた区間は{len(whole['worse'])}件です。
        <a href="hair-all.json">各区間の増減</a></p>"""
    if (out/"wing-changes.json").exists():
        delta = read("wing-changes.json")
        extra["wing_changes"] = delta
        cells = "".join(f"<tr><th>{x['frame']} → {x['frame']+1}</th><td>{escape(' / '.join(x['parts']))}</td>"
                        f"<td>{x['delta']:+,}</td></tr>" for x in delta)
        passage += "<h3>左右と相手別に見た増減</h3><p>各区間内で交差した面の組を比較。増加が残った側は次の修正候補です。</p>"
        passage += "<table><tr><th>コマ</th><th>部品</th><th>増減</th></tr>"+cells+"</table>"
    counts["chains"] = sum(x.get("chains",0) for x in inferred)
    counts["closed"] = sum(x.get("closed",0) for x in inferred)
    unique = ""
    verified = read("verified.json")
    if all("faces_before" in x and "faces_after" in x for x in verified):
        old,new = [{(x["part"],i,x["frame"]) for x in verified for i in x[key]}
                   for key in ("faces_before","faces_after")]
        sizes = [len({(k,i) for k,i,f in items}) for items in (old,new)]
        extra.update(distinct_faces=sizes,new_face_frames=len(new-old))
        unique = f"同じ部品の同じ面をまとめると{sizes[0]}→{sizes[1]}面、新規の面とコマの組は{len(new-old)}件です。"
    arc_text = ""
    if (out/"arcs.json").exists():
        data = read("arcs.json")
        arcs = data["summary"]
        if [x["frame"] for x in data["intervals"]]!=[a+i for a,n in record["cuts"] for i in range(n-1)]:
            raise ValueError("全身の曲線検査の区間が不一致")
        extra["arcs"] = arcs
        own = arcs.get("self_pairs")
        self_text = "同一部品内の全身自己交差は対象外です。"
        if own:
            from collections import Counter
            frequent = Counter()
            for interval in data["intervals"]:
                for pair in interval["pairs"]:
                    if pair["parts"][0]==pair["parts"][1]:
                        frequent[pair["parts"][0]] += pair["inner"]
            extra["self_priorities"] = frequent.most_common(8)
            names = "、".join(f"{escape(k)} {v:,}組" for k,v in frequent.most_common(4) if v)
            seam = (f"重複頂点が同じ軌道を通り、共通の点や辺だけで接することを確認したのは {own['touch_only']:,}組です。"
                    if "touch_only" in own else "")
            self_text = f"""<h3>同じ部品内の自己交差</h3><p>頂点番号を共有する隣接面は除きました。{seam}
            両端または中点で交差 {own['coarse']:,}組、途中のみ {own['inner']:,}組、
            未確定 {own['unresolved']:,}組。途中のみの交差が多い部品は {names}。髪や装飾の元からの重なりも含みます。</p>"""
        arc_text = f"""<h2>採用版の全身の曲線軌道</h2>
<p>{arcs['parts']}部品、{arcs['triangles']:,}三角形の異なる部品間を{arcs['segments']}区間で検査。
関節の回転を球面補間し、区間を{arcs['divisions']}分割して曲線と弦のずれを加速度から上限評価しました。
移動範囲が重なった延べ{arcs['boxes']:,}組のうち、{arcs['separated']:,}組は区間を通じて分離。
両端または中点で交差したのは{arcs['coarse']:,}組、残りの標本で初めて見つかったのは{arcs['inner']:,}組、
交差も分離も確定できないのは{arcs['unresolved']:,}組です。</p>
<p>区間と面の組を数えています。元からある重なりも含み、画面に見える不具合の数や今回増えた数は未判定です。
内包、共面接触の確定は対象外です。
<a href="arcs.json">区間・部品別の内訳と代表例（両面の番号、コマ位置）</a></p>{self_text}"""
    result = dict(**extra,scope="actor.mesh",engine_step="sweep",ok=False,executed=True,checked=True,improved=b<a,
                  frames=record["frames"],before=a,after=b,parts=parts,warnings=warnings,continuous=continuous,
                  first=first,rollbacks=read("rollbacks.json"),profile=profile,wing=wing,attachments=counts,
                  selected=chosen.name,selected_sha256=digest,actor_folder=str(base.resolve()),source=str(source.resolve()),
                  glb_file=str(chosen.resolve()),review=str((out/"review.html").resolve()),
                  quality="変更面の連続検査。部品間の曲線判定には未確定が残る。共面、内包は未判定" if 'arcs' in extra else "変更面の検査。羽は離散姿勢で集計。共面、内包、曲線運動の全時刻は未判定")
    result["improved"] = b<a or wing["accepted"]
    save(out/"result.json",result)
    table = "".join(f"<tr><th>{escape(k)}</th><td>{v['before']}</td><td>{v['after']}</td></tr>" for k,v in parts.items())
    panels = "".join(f'<h3>{name}</h3><a href="{file}.png"><img src="{file}.png" loading="lazy" alt="{name}"></a>'
                     for file,name in (("angles","撮影画角"),("detail","同じ位置からの拡大"),("occlusion","遮蔽物を置いた対照試験"),
                                       ("orbit","歩行中の全身を15度ずつ確認"),("views","4方向の表情と無地")))
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>リダの歩行と羽の再検査 ｜ LidaHaloEngine</title><style>{HALO_REVIEW_CSS}
body{{max-width:1040px;margin:0 auto;padding:24px 4vw 48px}}
video{{max-height:55vh}}
</style>{halo_brand_bar("歩行の再検査", f"{record['frames']} コマ")}
<h1>面の縮みと伸び　{a} → {b}</h1>
<p>同じ面が別のコマでも検出された場合を含む延べ件数。{unique}部品・現象・コマでまとめると {warnings[0]} → {warnings[1]}件です。残件があります。</p>
<video controls muted playsinline src="preview.mp4"></video><p><a href="motion.glb">採用GLB</a>　<a href="result.json">判定記録</a>　<a href="verified.json">各コマの変形</a></p>
<table><tr><th>部位</th><th>入力</th><th>採用版</th></tr>{table}</table>
<h2>背中の羽と髪</h2><p>{passage}</p>
<p>上段が入力、下段が採用版です。</p><a href="comparison.png"><img src="comparison.png" alt="羽の変化"></a>
<h2>コマの途中で起きる交差</h2>
<p>表面補正で動く面と全身との組を対象に、GLBの中間姿勢を境に頂点が直線移動するモデルで交差時間を計算しました。
初案で新規 {first['new']} 組、時間延長 {first['extended']} 組。悪化した点を戻した後、
{continuous['segments']}半区間の候補延べ {continuous['tested']:,} 組で新規 {continuous['new']}、時間延長 {continuous['extended']}、
境界などで未確定 {continuous['uncertain']}。既存の短い交差 {continuous['transient']} 組を含みます。
全身の全組や、骨による曲線軌道を連続的に保証するものではありません。
<a href="intervals.json">交差時間の記録</a></p>
{arc_text}<h2>意図的な接合の候補</h2><p>休止時に交差し、双方が同じ骨に固定され、モーフによる変形がない面を抽出しました。
{counts['groups']}組の部品と骨で {counts['pairs']:,} 組の候補。深さ0.5 mm超、片方の部品の25%超の面に及ぶ場合、または交差が3組未満の場合は保留します。保留は{counts['review']:,}組です。交線が途切れた短い断片も保留します。候補の交線は{counts['chains']}本で、うち{counts['closed']}本が閉じています。作者の意図は未確認で、検査から除外しません。
<a href="attachments.json">部品・骨・面番号</a></p>
<h2>横顔と遮蔽</h2><p>横顔{profile['samples']}条件で片目を読めたのは撮影画角で{profile['wide']}条件。
拡大画像も照合すると見える側が一致したのは{profile['paired']}条件です。元の画角の判定は保持しました。
遮蔽物を配置した対照試験では{profile['controls']}条件中{profile['correct']}条件で見える側が一致しました。
<a href="angles.json">撮影別</a>　<a href="occlusion.json">遮蔽試験</a></p>{panels}</html>"""
    (out/"review.html").write_text(html,"utf8")
    return result
