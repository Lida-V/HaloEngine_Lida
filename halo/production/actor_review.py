"""AP08. 成果物を同じ時刻で確認する、通信のないHTML。"""
from html import escape
import os
from pathlib import Path
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar


def alert_text(row):
    labels = {"collapse":"面のつぶれ", "stretch":"面の伸び", "rotation":"回転",
              "position":"位置", "vertex":"頂点の移動"}
    names = {"Sleeves":"袖","Top_Kimono":"上衣","Skirt_Inner":"スカートの裏地"}
    alerts = []
    for value in row["alerts"]:
        kind,_,part = str(value).partition(" ")
        text = labels.get(kind,kind)+" "+names.get(part.removeprefix("Body_"),part)
        if text not in alerts:
            alerts.append(text)
    return escape(" ／ ".join(alerts))


def cross_panel(report,url):
    cross = report.get("full_cross")
    if not cross:
        return ""
    if not cross.get("checked"):
        return "<h2>整数コマの交差検査</h2><p>未確認です。</p>"
    skipped = "、".join(" × ".join(pair) for pair in cross["ignored"])
    limits = "、".join(cross["limits"])
    link = escape(url(Path(cross["file"])))
    return f"""<h2>整数コマの交差検査</h2>
<p>全{cross["frames"]}コマで交差候補は延べ{cross["total"]}組です。
部品間が{cross["between"]}組、同じ部品内が{cross["self_pairs"]}組です。
このうち休止姿勢で交差しない三角形の組は延べ{cross["new"]}組です。</p>
<p>検査範囲外　{escape(limits)}</p>
{f'<p>除外した組　{escape(skipped)}</p>' if skipped else ''}
<p><a href="{link}">コマごとの交差候補を見る（JSON） ↗</a></p>"""


def _save(folder, html):
    from .execute import _new
    _new({folder/"review.html": html.replace("\n", os.linesep).encode("utf8")})


def publish(folder, report, record):
    files = [("元の設計","original/project.json"),("編集した設計",Path(report["model"]).relative_to(folder).as_posix()),
             ("工程表","plan.json"),("Motion Studio","studio/plan.json"),("人物GLB","studio/motion.glb"),
             ("全コマの検査","studio/result.json")]
    links = "　".join(f'<a href="{path}">{name} ↗</a>' for name,path in files if (folder/path).is_file())
    status = "技術検査済み" if report["ok"] else "要確認"
    issues = "".join(f"<li>{escape(str(i))}</li>" for i in report["issues"])
    sections = []
    shape = report.get("shape")
    if shape:
        rows = []
        for k,name in [("height_mm","設定身長"),("shoulder_mm","肩関節の間隔"),("arm_span_left_mm","左肩から手首")]:
            a,b = (shape[x][k] for x in ("before","after"))
            rows.append(f"<tr><th>{name}</th><td>{a:.2f}</td><td>{b:.2f}</td><td>{b-a:+.2f}</td></tr>")
        sections.append("<h2>体型の変化 (mm)</h2><table><tr><th>休止姿勢</th><td>元の設計</td><td>編集後</td><td>差</td></tr>"+"".join(rows)+"</table>")
    if "views" in report:
        sections.append(f'<h2>4方向と無地　{record["view_frame"]} コマ</h2><a href="studio/views.png"><img src="studio/views.png" alt="正面、斜め、横、後ろ"></a>')
    if "spin" in report:
        sections.append('<h2>立ち姿とT字</h2><video controls loop muted playsinline preload="metadata" src="spin.mp4"></video><p><a href="spin.png">15度ごとの一覧 ↗</a></p>')
    video = ""
    if "video" in report:
        video = '<video id="clip" controls loop muted playsinline preload="auto" src="studio/preview.mp4"></video>'
        marks = [row for row in record["timeline"] if row["alerts"]]
        if marks:
            video += '<h2>指摘のあるコマへ移動</h2><div class="marks">'+ "".join(
                f'<button data-frame="{r["frame"]}">{r["frame"]}　{alert_text(r)}</button>'
                for r in marks)+'</div>'
    def metric(k):
        x=report["metrics"].get(k)
        return "未計測" if x is None else f"{x:.3f} mm"
    pierce = ""
    if report["pierce_remaining"] is not None:
        pierce = f'　／　貫通補正後の残件　{report["pierce_remaining"]}件'
    elif not report.get("full_cross"):
        pierce = "　／　貫通検査　未測定"
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>人物と動作の確認 · LidaHaloEngine</title>
<style>{HALO_REVIEW_CSS}
main{{margin:auto;max-width:990px;padding:24px 3vw 44px}}
video{{max-height:64vh}}
ul{{background:var(--halo-warn-bg);color:var(--halo-warn-ink);border:1px solid rgba(229,154,84,.35);border-left:3px solid var(--halo-warn);padding:12px 16px 12px 30px}}
.marks{{display:flex;gap:6px;overflow:auto;padding:4px 0 10px}}
.marks button{{white-space:nowrap;padding:6px 10px}}
</style><main>{halo_brand_bar("人物と動作", f"{status} · 見た目は未判定")}
<h1>{report["frames"]}コマの{"試写" if video else "検査"}　{report["fps"]} fps</h1>
{video}<p>支持中の床との最大差　{metric("sole_gap_mm")}　／　最大水平移動　{metric("sole_step_mm")}（1コマ）</p>
{('<ul>'+issues+'</ul>') if issues else ''}
<p>人物GLB　{escape(str((report["glb"] or dict()).get("result","未確認")))}{pierce}</p>
{cross_panel(report,lambda path:path.relative_to(folder).as_posix())}
{''.join(sections)}<footer>{links}</footer></main>
<script>
const clip=document.getElementById('clip');
for(const button of document.querySelectorAll('button[data-frame]')) button.onclick=()=>{{
 clip.pause();clip.currentTime=(Number(button.dataset.frame)+.5)/{report["fps"]};
}};
</script></html>"""
    _save(folder, html)

def goal_table(report):
    if not report.get("goal"):
        return ""
    names = dict(collapse="面のつぶれ（延べ面数）",stretch="面の伸び（延べ面数）",
                 sole_gap_mm="床との差（mm）",sole_step_mm="支持足の移動（mm/コマ）",
                 framing="全身の構図",visual="表情の見え方（抽出コマ）",technical="全体の技術検査")
    def fmt(value):
        if value is None:
            return "未測定"
        if isinstance(value,bool):
            return "達成" if value else "未達"
        return str(value)
    table = []
    for key,limit in report["goal"].items():
        first,last = [x["values"][key] for x in (report["initial"],report["final"])]
        desired = "達成" if limit is True else f"≤ {limit}"
        table.append(f"<tr><th>{names[key]}</th><td>{desired}</td><td>{fmt(first)}</td><td>{fmt(last)}</td></tr>")
    scope = escape(report.get("goal_part") or "全身")
    n = sum(a["improved"] for a in report["attempts"])
    return f"""<h2>目標と結果　{scope}</h2>
<p>{report['rounds']} 巡　{len(report['attempts'])} 案を検査　{n} 案を採用</p>
<table><thead><tr><th>検査項目</th><td>目標</td><td>初回</td><td>選択した案</td></tr></thead>
<tbody>{''.join(table)}</tbody></table>"""


def face_panel(report,url):
    initial = (report.get("initial_view") or {}).get("visual")
    chosen = (report.get("framing") or {}).get("visual")
    if not initial or not chosen or chosen.get("error"):
        return ""
    samples = chosen["samples"]
    def image(x):
        src = url(Path(x["crop"]))
        return f'<img src="{src}" alt="{x["frame"]} コマの顔">'
    def label(x):
        return escape("、".join(x["flags"]) or "基準内")
    def gap(x):
        return f'{x["gap_px"]:.1f} px' if x["offset"] is not None else "不明"
    cards = []
    for a,b in zip(initial["samples"],samples,strict=True):
        cards.append(f"""<button class="pair" data-f="{a['frame']}">
<b>カット {a['cut']+1}　{a['frame']} コマ</b>
<span>{image(a)}{image(b)}</span>
{label(a)} → {label(b)}<br>目の間隔　{gap(a)} → {gap(b)}</button>""")
    return f"""<h2>表情の見え方</h2>
<p>抽出した {len(samples)} コマ中、要確認は初回 {initial['failed']} → 選択後 {chosen['failed']} コマ。
両目と鼻の検出、目の間隔、鼻の偏りを検査。各組の左が初回、右が選択後。押すと動画が同じコマに移動します。</p>
<div class="faces">{''.join(cards)}</div>"""


def comparison(folder, report):
    """2案を同一コマで開く。映像なしでも採否と保留は読める。"""
    from os.path import relpath
    from urllib.parse import quote
    folder = Path(folder).resolve()
    src,chosen = Path(report["original"]),Path(report["selected"])
    def url(path):
        try:
            return quote(Path(relpath(path,folder)).as_posix())
        except ValueError:
            return path.as_uri()
    methods = dict(face_angle="顔を正面寄りに撮る",face_size="顔を大きく写す",camera="全身の構図",weights="骨の影響度",surface="局所の表面",repair="手首",joints="関節と接地")
    rows = []
    for a in report["attempts"]:
        note = "採用" if a["improved"] else "保留　"+" ／ ".join(a["reasons"])
        label = methods[a["method"]]+" "+str(a.get("part") or "")
        prefix = f'{a["round"]}巡目　' if "round" in a else ""
        delta = f'　{a["before"]} → {a["after"]} 面' if a.get("part") and "before" in a else ""
        if "cut" in a:
            cam = a["camera"]
            delta = f'　カット {a["cut"]+1}　角度 {cam["yaw"]:g}°　レンズ {cam["lens"]:.1f} mm'
            if "failed" in a["visual"]:
                delta += f'　要確認 {a["visual"]["failed"]} コマ'
        rows.append(f'<li>{prefix}<b>{escape(label)}</b>{delta}　{escape(note)}　{a["seconds"]:.1f} 秒</li>')
    for skip in report.get("skipped",[]):
        text = methods[skip["method"]]+" "+str(skip["part"] or "")+"　"+skip["reason"]
        rows.append(f"<li>{escape(text)}</li>")
    issues = "".join(f"<li>{escape(str(x))}</li>" for x in report["issues"])
    films = ""
    if (chosen/"preview.mp4").is_file():
        for title,path in [("初回",src/"studio"),("選択した案" if report["improved"] else "初回を維持",chosen)]:
            films += f'<div><b>{title}</b><video muted playsinline preload="auto" src="{url(path/"preview.mp4")}"></video></div>'
    marks = []
    view = report.get("framing") or {}
    for i,cut in enumerate(view.get("cuts",[])):
        f = cut["frame"]
        old = report["initial_view"]["cuts"][i]["peak"]
        marks.append(f'<button data-f="{f}">カット {i+1}　{f} コマ　{old:.1%} → {cut["peak"]:.1%}</button>')
    if films and report.get("goal"):
        from ..motion_studio import results
        baseline = results.load(src/"studio")
        events = baseline["audit"]["after"]
        if events:
            from collections import Counter
            counts = Counter()
            for e in events:
                counts[e["frame"]] += e.get("count",1)
            for f,_ in counts.most_common(4):
                marks.append(f'<button data-f="{f}">初回の指摘　{f} コマ</button>')
    sliders = f"""<button id="play">再生 ／ 停止</button> <output></output>
<input aria-label="表示コマ" type="range" min="0" max="{report['frames']-1}" value="0">
{''.join(marks)}""" if films else ""
    why = "<p>各カットで人物の端が画面の縁に最も近づくコマ。中央から縁までを100%として測定。</p>" if view.get("cuts") else ""
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>人物の別案比較 · LidaHaloEngine</title>
<style>{HALO_REVIEW_CSS}
body{{margin:auto;padding:24px 3vw 44px;max-width:1180px}}
section{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}section div{{min-width:0}}
video,input{{display:block;width:100%;margin:9px 0}}
button{{margin:5px 4px 5px 0}}
.faces{{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px}}
.pair{{flex:none;width:240px;text-align:left;font-size:14px;background:var(--halo-surface);border:1px solid var(--halo-border);padding:8px}}
.pair span{{display:flex;gap:4px;margin-block:6px}}.pair img{{width:49%;object-fit:contain}}
button#play{{background:linear-gradient(180deg,#EBC67D 0%,#C89B4D 100%);border-color:var(--halo-gold-bright);color:var(--halo-ink-on-gold);font-weight:700}}
ul{{background:var(--halo-warn-bg);color:var(--halo-warn-ink);border:1px solid rgba(229,154,84,.35);border-left:3px solid var(--halo-warn);padding:12px 16px 12px 30px}}
@media(max-width:600px){{section{{grid-template-columns:1fr}}video{{max-height:28vh}}}}
</style>
{halo_brand_bar("比較", f"{report['frames']} コマ · {report['fps']} fps · " + ("表情の見え方を検査 造形と演技は未判定" if view.get("visual",{}).get("samples") else "見た目は未判定"))}
<h1>{"改善した案を保持" if report["improved"] else "初回の案を保持"}</h1>
<section>{films}</section>{sliders}{why}{face_panel(report,url)}{goal_table(report)}{cross_panel(report,url)}
<h2>補正の記録</h2><ol>{''.join(rows)}</ol>
<p>{escape(report["stop"])}</p>{'<h2>要確認</h2><ul>'+issues+'</ul>' if issues else ''}
<footer><a href="{url(src/'review.html')}">初回の検査と一周</a>　<a href="{url(chosen/'motion.glb')}">人物GLB</a>　
<a href="{url(chosen/'result.json')}">選択した案の全コマ</a>　<a href="result.json">比較結果</a></footer>
<script>
const v=[...document.querySelectorAll('video')], fps={report["fps"]};
if(v.length){{
const slider=document.querySelector('input'), out=document.querySelector('output');
function seek(f){{v.forEach(x=>{{x.pause();x.currentTime=(+f+.5)/fps}});slider.value=f;out.value=f+' コマ'}}
slider.oninput=()=>seek(slider.value);
document.querySelectorAll('button[data-f]').forEach(b=>b.onclick=()=>seek(b.dataset.f));
document.querySelector('#play').onclick=()=>{{if(!v[0].paused) v.forEach(x=>x.pause());else v.forEach(x=>x.play())}};
v[0].ontimeupdate=()=>{{if(!v[0].paused){{
slider.value=Math.floor(v[0].currentTime*fps);out.value=slider.value+' コマ';
if(Math.abs(v[1].currentTime-v[0].currentTime)>1/fps)v[1].currentTime=v[0].currentTime;
}}}};
}}
</script></html>"""
    _save(folder, html)

