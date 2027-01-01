"""AP08。見本、初回、選択後の比較画面。"""
from html import escape
from os.path import relpath
from pathlib import Path
from urllib.parse import quote
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar


def publish(folder,r):
    def url(path):
        try:
            return quote(Path(relpath(path,folder)).as_posix())
        except ValueError:
            return Path(path).as_uri()
    movies = [("見本",r["reference"]),("初回",Path(r["original"])/"studio/preview.mp4"),
              ("選択した案",r["video"])]
    films = "".join(f'<div>{name}<video muted preload="auto" playsinline src="{url(p)}"></video></div>'
                    for name,p in movies)
    first,last = r["initial"],r["final"]
    rows = ""
    for key,label,goal in [("mesh","両目の横幅の誤差（中央値）",.03),("peak","両目の中心の横ずれ（最大）",.05),
                           ("speed","1コマの横移動量の差（最大）",.05),("facing","鼻の偏りの差（最大）",.05)]:
        rows += f'<tr><th>{label}</th><td>{first[key]:.1%}</td><td>{last[key]:.1%}</td><td>≤ {goal:.0%}</td></tr>'
    notes = []
    for a in r["attempts"]:
        change = a["change"]
        if a["method"]=="mesh":
            text = f'目の大きさを基準の {change:.4f} 倍に変更'
        else:
            prefix = ""
            if a["method"]=="pair":
                prefix = f'目を {change["mesh"]:.4f} 倍にして同時に '
                change = change["motion"]
            lo,hi = change["range"]
            text = prefix+f'{lo}〜{hi} コマで頭を回転　{change["frame"]} コマで {change["turn"][2]}°'
        note = "採用" if a["improved"] else "見送り"
        reason = a["reason"].replace("width_error","（目の横幅）").replace(" dx","（両目の中心の横ずれ）")
        notes.append(f'<li><b>{note}</b>　{text}　{escape(reason)}</li>')
    n = r["frames"]
    chart = ""
    for label,values,color in [("初回",first["dx"],"#E59A54"),("採用後",last["dx"],"#8FB8F8")]:
        points = " ".join(f"{12+i*576/max(n-1,1):.2f},{68-100*x:.2f}" for i,x in enumerate(values))
        chart += f'<polyline stroke="{color}" fill="none" stroke-width="2.3" points="{points}"><title>{label}</title></polyline>'
    stop = dict(met="見本合わせの目標を達成",budget="試行数の上限に到達",unavailable="適用できる補正なし",
                stalled="改善案が見つからず、直前の採用案を保持")[r["stop_code"]]
    issues = " ／ ".join(map(str,r["issues"])) or "今回の検査範囲で残件なし"
    links = [("採用した設計",r["model"]),("動作の設計",Path(r["selected"])/"plan.json"),
             ("人物GLB",r["glb_file"]),("全コマの記録",folder/"result.json"),
             ("4方向と無地",Path(r["selected"])/"studio/views.png"),("一周",folder/"spin.mp4")]
    links = "　".join(f'<a href="{url(p)}">{label}</a>' for label,p in links if Path(p).is_file())
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>見本と照合 · LidaHaloEngine</title>
<style>{HALO_REVIEW_CSS}
body{{margin:auto;max-width:1200px;padding:24px 3vw 44px}}
section{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}}video,input{{display:block;width:100%;margin:7px 0}}
#play{{background:linear-gradient(180deg,#EBC67D 0%,#C89B4D 100%);border-color:var(--halo-gold-bright);color:var(--halo-ink-on-gold);font-weight:700}}
svg:not(.halo-mark){{width:100%;max-height:185px;background:var(--halo-void);border:1px solid var(--halo-border)}}
@media(max-width:640px){{body{{font-size:14px}}section{{grid-template-columns:1fr 1fr}}section div:first-child{{grid-column:span 2}}section div:first-child video{{max-height:24vh}}}}
</style>
{halo_brand_bar("見本合わせ", f"{n} コマ · {r['fps']} fps · カメラ固定")}
<h1>{stop}</h1><section>{films}</section>
<button id="play">再生 ／ 停止</button> <button id="peak">初回の最大差　{first['frame']} コマ</button> <output></output>
<input type="range" min="0" max="{n-1}" value="0" aria-label="コマ">
<h2>見本に対する両目の中心の横ずれ</h2>
<span style="color:#E59A54">● 初回</span>　<span style="color:#8FB8F8">● 選択した案</span>　<span style="color:#969EAD">中央の帯は左右5%以内</span>
<svg viewBox="0 0 600 136"><rect x="12" y="63" width="576" height="10" fill="#1B2C26"/>{chart}<path id="here" d="M0 0V136" stroke="#E2B86B"/></svg>
<table><tr><th>計測項目</th><td>初回</td><td>選択後</td><td>目標</td></tr>{rows}</table>
<p>横幅は見本の目の横幅、ほかは両目の中心間の距離を基準に換算。造形の魅力や演技の自然さは未判定。</p>
<h2>修正の記録</h2><ol>{''.join(notes)}</ol><aside>全身の検査　{escape(issues)}</aside><footer>{links}</footer>
<script>
const videos=[...document.querySelectorAll("video")],slider=document.querySelector("input"),fps={r["fps"]},n={n};
function show(f){{slider.value=f;document.querySelector("output").value=f+" コマ";document.querySelector("#here").setAttribute("transform","translate("+(12+f*576/Math.max(1,n-1))+" 0)")}}
function seek(f){{for(const v of videos){{v.pause();v.currentTime=(f+.5)/fps}}show(f)}}
slider.oninput=()=>seek(+slider.value);
document.querySelector("#peak").onclick=()=>seek({first["frame"]});
document.querySelector("#play").onclick=()=>{{if(!videos[0].paused)videos.forEach(v=>v.pause());else{{if(+slider.value==n-1)seek(0);videos.forEach(v=>v.play())}}}};
function tick(){{const v=videos[0];if(!v.paused){{show(Math.min(n-1,Math.floor(v.currentTime*fps)));for(const u of videos.slice(1))if(Math.abs(u.currentTime-v.currentTime)>1/fps)u.currentTime=v.currentTime}}requestAnimationFrame(tick)}}
show(0);tick();
</script></html>"""
    (folder/"review.html").write_text(html,"utf8")
