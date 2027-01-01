"""AIが使う検査記録から、人が見比べるローカルHTMLを作る。"""
from html import escape
from .intent import AXES, LABELS, VIEWS
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar


def publish(folder, job, best, attempts):
    sub = best["path"]
    request = job["request"]
    title = request if isinstance(request,str) else "、".join(
        f"{label}を{request['target_mm'][axis]:g} mmに"
        for axis,label in zip(AXES,LABELS) if axis in request["target_mm"])
    def dimension(k,label):
        changed = k in job["intent"]["target_mm"]
        tag = "指定" if changed else "維持"
        return f'<tr><th>{label}</th><td>{best["before_mm"][k]:.3f}</td><td><b>{best["actual_mm"][k]:.3f}</b></td><td>{tag}</td></tr>'
    rows = "".join(dimension(k,label) for k,label in zip(AXES,LABELS))
    links = "".join(f'<a href="{sub}/{v}.png">{v} ↗</a>' for v in job["intent"]["views"])
    buttons = "".join(f'<button aria-pressed="{str(i==0).lower()}" data-angle="{i}">{v}</button>' for i,v in enumerate(VIEWS))
    figures = "".join(f'<figure><figcaption>{label}</figcaption><div><img alt="{label}" src="{sub}/{file}.png"></div></figure>'
                      for label,file in [("変更前","before"),("変更後","after")])
    method = "設計寸法を編集" if best["method"]=="design" else "頂点を指定軸に沿って移動"
    html = f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>寸法の比較 · LidaHaloEngine</title>
<style>{HALO_REVIEW_CSS}
main{{max-width:1100px;margin:auto;padding:24px 4vw 40px}}
nav{{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:10px 0}}
section{{display:grid;grid-template-columns:1fr 1fr;gap:2%;margin:16px 0}}
figure{{margin:0;position:relative}}
figure div{{overflow:hidden;aspect-ratio:1;background:var(--halo-void);border:1px solid var(--halo-border)}}
img{{width:400%;display:block;border:none;transform:translate(var(--x,0%),var(--y,0%))}}
figcaption{{position:absolute;top:10px;left:12px;z-index:1;color:var(--halo-ink);font-size:12.5px;padding:2px 9px;background:rgba(9,10,13,.8);border:1px solid var(--halo-border-hi)}}
td:last-child,b{{color:var(--halo-gold-bright)}}
footer a{{border-bottom:none}}
@media(max-width:600px){{body{{font-size:14px}}button,a{{padding:5px 8px}}figcaption{{font-size:11px;top:4px;left:6px}}}}
</style>
<main>{halo_brand_bar("小物の比較", "技術検査済み · 見た目は未判定")}
<h1>{escape(title)}</h1>
<nav>{buttons}<button id="clay" aria-pressed="false" style="margin-left:auto">無地</button></nav>
<section>{figures}</section>
<table><thead><tr><th>寸法 (mm)</th><th>変更前</th><th>変更後</th><th>条件</th></tr></thead>{rows}</table>
<p>{method}　·　試作 {len(attempts)} 件　·　材質を維持</p>
<small>同じ倍率で比較しています。GLBを読み戻し、寸法・中心・面の向き・材質を照合しました。寸法の許容差は0.1 mmです。</small>
<footer>{links}<a href="{sub}/model.glb" download>GLB ↓</a><a href="{sub}/model.json" download>編集用データ ↓</a><a href="original.json" download>元の設計 ↓</a><a href="result.json">検査記録 ↗</a></footer></main>
<script>
const angles=document.querySelectorAll('[data-angle]'), clay=document.getElementById('clay');
for(const btn of angles)btn.onclick=()=>{{
 for(const b of angles)b.setAttribute('aria-pressed',String(b===btn));
 document.body.style.setProperty('--x',(-25*Number(btn.dataset.angle))+'%');
}};
clay.onclick=()=>{{
 const on=clay.getAttribute('aria-pressed')!=='true';
 clay.setAttribute('aria-pressed',String(on));document.body.style.setProperty('--y',on?'-50%':'0%');
}};
</script></html>"""
    from ..portable import save_documents
    from .box_restore import review_inputs
    dest = folder/"review.html"
    keep, child = review_inputs(folder, job, best)
    save_documents({dest: html.encode("utf8")}, {dest: None, **keep}, {}, keep=keep, child=child)
