"""AP08。初回と採用案の全身動画、部品画像、手足と重心の軌跡を同じ時刻で比較する。"""
from html import escape
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

from .body_view import BANDS,TRACKS
from .critique import LABELS
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar

NAMES = {"outline":"背景と区別しにくい輪郭","leg":"股関節から足首まで","arm":"肩から手首まで","shoulder":"肩の外幅（肌）","hair":"髪が虹彩に重なる割合",
         "hem":"スカートの幅","gap":"接地の高低差（mm）","step":"支持足の移動（mm/コマ）",
         "balance":"両足支持範囲からのずれ","Hand.L":"左手","Hand.R":"右手",
         "Foot.L":"左足","Foot.R":"右足","com_m":"重心"}
METHODS = dict(NAMES,**LABELS,stride_balance="接地と両足・重心の同時補正",ease_tracks="両足と重心の軌道",support_step="支持足の滑り",surface="表面の局所補正",fringe="前髪の変更量を再調整",keep_hair="髪型を保って再試行",combined="複数箇所を同時補正",edits="動作のつなぎ",settle="足裏の接地",hair="前髪",body="体型",
               outfit="裾と袖",Pelvis="腰の位置")


def deformation(events):
    """同じ部品・種別で警告コマと延べ面数を別々に残す。"""
    groups = {}
    for e in events:
        if e["kind"] in ("stretch","collapse"):
            groups.setdefault((e["part"],e["kind"]),[]).append(e)
    rows = []
    for (part,kind),group in sorted(groups.items()):
        peak = (max if kind=="stretch" else min)(group,key=lambda e:e["ratio"])
        rows.append(dict(part=part,kind=kind,frames=len({e["frame"] for e in group}),
                         count=sum(e["count"] for e in group),frame=peak["frame"],ratio=peak["ratio"]))
    return rows


def damage_table(first,last):
    if not all("deformation" in v for v in (first,last)):
        return ""
    a,b = [{(x["part"],x["kind"]):x for x in v["deformation"]} for v in (first,last)]
    if not a and not b:
        return ""
    def cell(d):
        if not d:
            return "<td>0</td>"
        return f'<td>{d["frames"]}コマ ／ {d["count"]}面</td>'
    lines = []
    for key in sorted(a.keys()|b.keys(),key=lambda k:(-b.get(k,{}).get("count",0),k)):
        part,kind = key
        label = "面積の縮小" if kind=="collapse" else "辺の伸び"
        x = b.get(key)
        jump = (f'<button data-f="{x["frame"]}">{x["frame"]}コマ　{x["ratio"]:.3f}倍</button>'
                if x else "解消")
        lines.append(f"<tr><th>{escape(part)}　{label}</th>{cell(a.get(key))}{cell(x)}<td>{jump}</td></tr>")
    return ("<h2>部品ごとの変形候補</h2><p>警告が出たコマ数と延べ面数です。同じ面が続くとコマごとに数えます。"
            "ボタンで選択後の面積が最小、または辺が最長になったコマを再生位置にします。倍率は休止時との比です。</p>"
            '<div style="overflow-x:auto"><table><tr><th>部品と現象</th><td>初回</td><td>選択後</td>'
            '<td>選択後の最大変形</td></tr>'+"".join(lines)+"</table></div>")


def graph(first,last):
    if not all("curves" in d for d in (first,last)):
        return ""
    charts = []
    for k in TRACKS:
        limit = BANDS[k][1]
        lines = [d["curves"][k] for d in (first,last)]
        high = max([limit]+[v for line in lines for v in line if v is not None])
        def y(v):
            return 70-62*v/high
        paths = []
        for line,color in zip(lines,("#E59A54","#8FB8F8")):
            points = []
            for i,v in enumerate(line):
                if v is None:
                    continue
                x = 600*i/max(1,len(line)-1)
                op = "M" if not i or line[i-1] is None else "L"
                points.append(f"{op}{x:.2f},{y(v):.2f}")
                if op=="M" and (i+1==len(line) or line[i+1] is None):
                    points.append("l0.1,0")
            paths.append(f'<path d="{" ".join(points)}" stroke="{color}" fill="none" stroke-linecap="round" stroke-width="2"/>')
        charts.append(f'<div class="track"><strong>{NAMES[k]}</strong><svg viewBox="0 0 600 76" role="img" aria-label="{NAMES[k]}の加速度"><path d="M0,{y(limit)}H600" stroke="#5E6B80" stroke-dasharray="5 6"/>{"".join(paths)}<path class="cursor" d="M0 0V76" stroke="#E2B86B"/></svg></div>')
    return '<h2>動きの急な変化</h2><p><b style="color:#E59A54">初回</b> と <b style="color:#8FB8F8">選択後</b> の加速度を部位ごとに比較。横軸は時間、破線は表の上限です。カットの両端は測定から外しています。</p>'+"".join(charts)


def acting(r,url):
    intent = r.get("goal",{}).get("direction")
    if not intent:
        return ""
    html = "<h2>表情と仕草</h2><p><strong>"+escape(intent)+"</strong></p>"
    html += "<p>各カットから同じ時刻を抜き出し、役の気持ちが伝わる魅力と、演技の自然さを各5段階で推定しました。4以上が目安です。上段は画面内の人物、下段は顔です。画像を押すと拡大できます。</p>"
    for a,b in zip(r["initial"]["acting"],r["final"]["acting"],strict=True):
        html += f'<h3>カット {a["cut"]+1}</h3><section>'
        for title,row in (("初回",a),("選択した案",b)):
            pic = url(row["sheet"])
            html += f'<div>{title}　魅力 {row["appeal"]} ／ 自然さ {row["natural"]}<a href="{pic}"><img alt="{title}の全身と表情" src="{pic}"></a>{escape(row["reason"])}<br>提案　{LABELS[row["action"]]}</div>'
        html += "</section>"
    return html


def attempt(step,url):
    title = "採用" if step["improved"] else "見送り"
    method = step["method"]
    html = f'<li>{title}　{escape(METHODS.get(method,method))}　{escape(step["reason"])}'
    preview = Path(step["output"])/"studio/preview.mp4"
    if not step["improved"] and preview.is_file():
        html += f' <button data-trial="{url(preview)}">この見送り案を比較</button>'
    for row in step.get("acting",[]):
        html += f'<details><summary>カット {row["cut"]+1} の試写　魅力 {row["appeal"]} ／ 自然さ {row["natural"]}</summary>'
        html += f'<a href="{url(row["sheet"])}">候補の全身と表情</a>　{escape(row["reason"])}'
        for pair in step.get("votes",[]):
            if pair["cut"]==row["cut"]:
                for pick,v in zip(("B","A"),pair["comparisons"]):
                    verdict = "同点" if v["winner"]=="tie" else "候補" if v["winner"]==pick else "変更前"
                    html += f'<p>候補を {pick} に配置 → {verdict}　{escape(v["reason"])}</p>'
        html += "</details>"
    if step.get("stride_balance"):
        data = step["stride_balance"]
        tilt = max((x["angle_deg"] for x in data["turns"]),default=0.)
        held = data.get("previous_settle",{}).get("blocked",[])
        html += f'<p>全身の位置を調整したコマ数 {len(data["shifts"])}　足首の最大回転 {tilt:.3f}°</p>'
        if held:
            html += f'<p>従来の接地案では変形の悪化候補が{len(held)}件ありました。この案では股関節の曲げを保ち、全身を再検査しました。</p>'
    if step.get("easing"):
        data = step["easing"]
        html += f'<p>補正したコマ数 {len(data["applied"])}　見送り {escape(str(data["skipped"]))}</p>'
    layer = step.get("surface",{})
    if layer.get("applied") and layer.get("attempts"):
        info = layer["attempts"][-1]
        if "length_before_mm" not in info and "before" in info:
            html += f'<p>{escape(layer["part"])}　面 {info["face"]}　{len(info["frames"])}コマ　変位 {info["peak_mm"]:.3f} mm　対象コマの延べ異常面 {info["before"]} → {info["after"]}　変更範囲の交差 {info["cross_before"]} → {info["cross_after"]} 組</p>'
        if "length_before_mm" in info:
            start,end = [sum(info[k].values()) for k in ("length_before_mm","length_after_mm")]
            html += f'<p>{escape(layer["part"])}　{info["frames"][0]} コマ　変位 {info["peak_mm"]:.3f} mm　異常面 {info["before"]} → {info["after"]}　変更範囲の交差 {info["cross_before"]} → {info["cross_after"]} 組　交線の合計 {start:.3f} → {end:.3f} mm</p>'
    return html+"</li>"


def publish(folder,r):
    def url(path):
        try:
            return quote(Path(relpath(path,folder)).as_posix())
        except ValueError:
            return Path(path).as_uri()
    src,best = Path(r["original"]),Path(r["selected"])
    first,last = r["initial"],r["final"]
    films,panels = "", ""
    for title,p,data in [("初回",src,first),("選択した案" if src!=best else "初回を維持",best,last)]:
        films += f'<div><span>{title}</span><video muted playsinline preload="auto" src="{url(p/"studio/preview.mp4")}"></video></div>'
        pic = url(data["sheet"])
        panels += f'<div>{title}<a href="{pic}"><img alt="{title}の部品画像" src="{pic}"></a></div>'
    def fmt(k,v):
        if v is None:
            return "未測定"
        return f"{v:.1%}" if k in ("outline","leg","arm","shoulder","hair","hem","balance") else f"{v:.2f}"
    rows = ""
    for k,(lo,hi) in BANDS.items():
        a,b = [fmt(k,d["values"].get(k)) for d in (first,last)]
        target = f"{fmt(k,lo)}〜{fmt(k,hi)}" if lo else f"≤ {fmt(k,hi)}"
        label = NAMES[k]+("の急変" if k in TRACKS else "")
        f = first["frames"].get(k)
        if f is not None:
            label = f'<button data-f="{f}">{label}　{f} コマ</button>'
        cl = ' class="warn"' if k in last["unmet"] else ""
        rows += f"<tr><th>{label}</th><td>{target}</td><td>{a}</td><td{cl}>{b}</td></tr>"
    notes = "".join(attempt(x,url) for x in r["attempts"])
    links = [("人物の設計",r["model"]),("動作の設計",best/"plan.json"),("動作付きGLB",r["glb_file"]),
             ("4方向と無地",best/"studio/views.png"),("立ち姿・T字の一周",folder/"spin.mp4"),("全記録",folder/"result.json")]
    footer = "　".join(f'<a href="{url(p)}">{name}</a>' for name,p in links if Path(p).is_file())
    outline = ""
    if "outline" in first and "outline" in last:
        outline = "<h2>試写で背景に溶け込む輪郭</h2><p>人物と背景の色を見分けにくく、境界の明暗や色の変化も小さい場所を赤で示します。</p><section>"
        for label,d in [("初回",first),("選択した案",last)]:
            pic = url(d["outline"]["sheet"])
            outline += f'<div>{label}<a href="{pic}"><img alt="{label}の輪郭" src="{pic}"></a></div>'
        outline += "</section>"
    proof = "".join(f'<li>{escape(k)}　{v["after"]["faces"]:,}面　設計と出力の最大差 {v["rest_mm"]:.6f} mm</li>'
                    for k,v in r.get("rebuilt_verified",{}).items())
    if proof:
        proof = "<h2>再生成した部品の照合</h2><p>採用案を再組立して出力と照合しました。旧版の面番号は引き継げません。</p><ul>"+proof+"</ul>"
    issues = r["issues"] + ["目安の範囲外　"+NAMES[k] for k in last["unmet"]]
    if any(min(row["appeal"],row["natural"])<4 for row in last.get("acting",[])):
        issues.append("魅力または自然さが4未満のカットあり")
    if r.get("blocked"):
        from collections import Counter
        counts = Counter(x.get("part","部位未特定") if isinstance(x,dict) else "部位未特定" for x in r["blocked"])
        issues.append("保留した補正　"+"、".join(f"{k} {v}件" for k,v in counts.items()))
    if last.get("shoulder",{}).get("samples")==0:
        issues.append("腕を下ろした姿勢で肩の肌を確認できず、肩幅は未測定")
    poses = [s["pose"]["status"] for s in last["face"].get("samples",[]) if "pose" in s]
    if poses:
        issues.append(f'画像と投影の整合 {poses.count("consistent")}/{len(poses)}コマ（まばたき {poses.count("blink")}コマ）')
    if last["face"].get("error"):
        issues.append("顔の推定は未測定　"+last["face"]["error"])
    elif last["face"].get("failed"):
        issues.append(f'正面寄りの構図の目安を外れた試写が{last["face"]["failed"]}コマあります')
    warning = "<aside>"+" ／ ".join(map(escape,issues))+"</aside>" if issues else ""
    status = dict(met="計測した目標を達成",budget="指定の試行数に到達",stalled="改善できた箇所まで保持",
                  unavailable="現在の設定で使える補正なし")[r["stop_code"]]
    adopted = sum(bool(step["improved"]) for step in r["attempts"])
    if adopted:
        status = f"{adopted}案を採用　／　"+status
    elif r["attempts"]:
        status = "元の状態を維持　／　"+status
    preview_button = ""
    compare_to = best
    if src==best:
        for step in reversed(r["attempts"]):
            trial = Path(step["output"])/"studio/preview.mp4"
            if trial.is_file():
                compare_to = Path(step["output"])
                preview_button = f'<button data-trial="{url(trial)}">見送り案と比較</button>'
                break
    n=r["frames"]
    from .take_diff import panel
    changes = panel(folder,src,compare_to,n,r["fps"],trial=src==best)
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>全身の比較 · LidaHaloEngine</title>
<style>{HALO_REVIEW_CSS}
body{{margin:auto;max-width:1200px;padding:24px 3vw 44px}}
section{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
video,input,img{{display:block;width:100%;margin-block:7px}}
.track{{display:grid;grid-template-columns:4.5em 1fr;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--halo-border)}}
.track strong{{color:var(--halo-ink-dim);font-size:13px}}
svg:not(.halo-mark){{width:100%;background:var(--halo-void);border:1px solid var(--halo-border)}}
#play{{background:linear-gradient(180deg,#EBC67D 0%,#C89B4D 100%);border-color:var(--halo-gold-bright);color:var(--halo-ink-on-gold);font-weight:700}}
@media(max-width:600px){{body{{font-size:13px}}th,td,button{{padding:3px}}section{{grid-template-columns:1fr}}video{{max-height:28vh}}}}
</style>{halo_brand_bar("見本なしの全身評価", f"{n} コマ · {r['fps']} fps")}
<h1>{status}</h1><section id="pair">{films}</section>
<button id="play">再生 ／ 停止</button> <output></output>
{preview_button}<button id="restore" hidden>選択結果の表示に戻る</button>
<input aria-label="コマ" type="range" min="0" max="{n-1}" value="0">
{changes}{warning}{acting(r,url)}<h2>全身の変化</h2>
<p>部位を押すと初回の値が最大のコマへ移動します。体の寸法と服の幅、支持範囲からのずれは身長比。急変は正面と横の最大加速度（身長/秒²）です。</p>
<table><tr><th>計測項目</th><td>目安</td><td>初回</td><td>選択後</td></tr>{rows}</table>
{graph(first,last)}{damage_table(first,last)}
<h2>正面と側面の輪郭</h2>
<p>赤い点は重心、橙は髪と虹彩の重なり。画像を押すと原寸で確認できます。この図は形状と位置の確認用です。</p>
<section>{panels}</section>
{outline}{proof}<h2>補正の記録</h2><ol>{notes}</ol><footer>{footer}</footer>
<script>
const vs=[...document.querySelectorAll("video")],slider=document.querySelector("input"),fps={r['fps']},n={n};
function show(f){{slider.value=f;document.querySelector("output").value=f+" コマ";document.querySelectorAll(".cursor").forEach(c=>c.setAttribute("transform","translate("+600*f/Math.max(1,n-1)+" 0)"));document.dispatchEvent(new Event("haloFrame"))}}
function seek(f){{vs.forEach(v=>{{v.pause();v.currentTime=(f+.5)/fps}});show(f)}}
slider.oninput=()=>seek(+slider.value);
document.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{{
  if(!restore.hidden)restore.click();
  seek(+b.dataset.f);vs[0].scrollIntoView({{block:"center"}});
}});
document.querySelector("#play").onclick=()=>{{if(!vs[0].paused)vs.forEach(v=>v.pause());else{{if(+slider.value==n-1)seek(0);vs.forEach(v=>v.play())}}}};
const title=vs[1].previousElementSibling, restore=document.querySelector("#restore"), original=vs[1].getAttribute("src"), label=title.textContent;
function compare(src,trial){{
  vs.forEach(v=>v.pause());vs[1].src=src;title.textContent=trial?"見送り案（下の数値は選択結果）":label;
  restore.hidden=!trial;seek(0);
  document.dispatchEvent(new CustomEvent("haloTrial",{{detail:trial}}));
  if(trial){{vs[0].scrollIntoView({{block:"center"}});vs.forEach(v=>v.play().catch(()=>v.pause()))}}
}}
document.querySelectorAll("[data-trial]").forEach(b=>b.onclick=()=>compare(b.dataset.trial,true));
restore.onclick=()=>compare(original,false);
function tick(){{if(!vs[0].paused){{show(Math.min(n-1,Math.floor(vs[0].currentTime*fps)));if(Math.abs(vs[1].currentTime-vs[0].currentTime)>1/fps)vs[1].currentTime=vs[0].currentTime}}requestAnimationFrame(tick)}}
show(0);tick();
</script></html>"""
    (folder/"review.html").write_text(html,"utf8")
