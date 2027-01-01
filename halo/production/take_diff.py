"""AP08。同じ画角の試写を復号して比較候補を記録。見た目の採否には使わない。"""
import json
from pathlib import Path
import numpy as np


def difference(a,b,threshold=16):
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3:
        raise ValueError("比較画像の寸法が違います")
    m = np.abs(a.astype(np.int16)-b).max(2)
    y,x = np.nonzero(m>threshold)
    if not len(x):
        return dict(count=0,rect=None,peak=None,maximum=int(m.max()))
    # 1画素だけの跳ねを避け、変化が集中する小区画を拡大位置にする。
    h,w = m.shape
    side = max(1,min(w,h)//10)
    stride = (w+side-1)//side
    row,col = divmod(int(np.bincount((y//side)*stride+x//side).argmax()),stride)
    return dict(count=len(x),rect=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)],
                peak=[min(w-1,col*side+side//2),min(h-1,row*side+side//2)],maximum=int(m.max()))


def analyse(src,best,frames,fps):
    import cv2
    dirs = [Path(p)/"studio" for p in (src,best)]
    a,b = [json.loads((p/"result.json").read_text("utf8")) for p in dirs]
    if any(a.get(k)!=b.get(k) or a.get(k) is None for k in ("frames","fps","cuts","camera")):
        return dict(reason="カット・時刻または画角が異なるため、構図のみ比較")
    if a["frames"]!=frames or a["fps"]!=fps or len(a["camera"].get("views",[]))!=frames:
        return dict(reason="カメラ記録とコマ数が一致しません")
    videos = []
    rows = []
    try:
        for p in dirs:
            v = cv2.VideoCapture(str(p/"preview.mp4"))
            videos.append(v)
            if not v.isOpened() or abs(v.get(cv2.CAP_PROP_FPS)-fps)>.001:
                return dict(reason="同じ速度の動画を読み込めません")
        for f in range(frames):
            pair = [v.read()[1] for v in videos]
            if any(im is None for im in pair):
                return dict(reason="動画に欠落があります")
            h,w = pair[0].shape[:2]
            if [w,h]!=a["camera"]["size"]:
                return dict(reason="試写とカメラの寸法が異なります")
            rows.append(dict(frame=f,**difference(*pair)))
        if any(v.read()[0] for v in videos):
            return dict(reason="動画のコマ数が異なります")
    finally:
        for v in videos:
            v.release()
    return dict(size=[w,h],threshold=16,frames=rows,source="preview.mp4",quality="未判定")


def panel(folder,src,best,n,fps,*,trial=False):
    if src==best:
        return ""
    try:
        data=analyse(src,best,n,fps)
    except (ImportError,OSError,KeyError,ValueError,TypeError):
        data=dict(reason="比較用の試写または記録を読み込めません")
    data["trial"]=trial
    (folder/"changes.json").write_text(json.dumps(data,ensure_ascii=False,indent=1),"utf8")
    if "reason" in data:
        return "<p>"+data["reason"]+"</p>"
    markup=PANEL.replace("/*MEASURE*/",json.dumps(data,separators=(",",":")))
    return markup.replace('<div id="diff">','<div id="diff" hidden>').replace("採用","見送り") if trial else markup


PANEL = """
<style>
#pair.wipe{display:grid;grid-template-columns:1fr;overflow:hidden;position:relative;isolation:isolate;margin:auto;max-width:min(100%,calc(58vh * var(--aspect,1.333)))}
#pair.wipe>div{grid-area:1/1;overflow:hidden}
#pair.wipe span{display:none}
#pair.wipe video{margin:0;max-height:none;transform-origin:var(--origin,50% 50%);transform:scale(var(--scale,1))}
#pair.wipe>div+div{clip-path:inset(0 0 0 var(--edge,50%))}
#pair.wipe:after{content:"";position:absolute;inset:0 auto 0 var(--edge,50%);border-left:1.5px solid #E2B86B}
#diff{background:var(--halo-surface,#161920);border:1px solid var(--halo-border,#2A2F3B);border-top-color:var(--halo-border-hi,#3D4454);padding:14px 16px;margin:14px 0}
#diff nav{display:flex;gap:.45em;flex-wrap:wrap}#diff button[aria-pressed=true]{background:linear-gradient(180deg,#EBC67D 0%,#C89B4D 100%);border-color:#F2CE88;color:#0D0E12;font-weight:700}
#diff small{display:block;color:var(--halo-ink-dim,#969EAD);margin-top:6px}#near button{font-size:.85em}
</style>
<div id="diff">
<nav><button id="wipe" aria-pressed="false">境界で比較</button>
<button id="flip">初回／採用を切替</button><button id="zoom" aria-pressed="false">変化の中心を3倍</button>
<button id="largest">変化が最大のコマ</button></nav>
<label id="split" hidden>左が初回 ／ 右が採用案　画像を押して拡大位置を指定
<input id="border" type="range" min="0" max="100" value="50" aria-label="比較境界"></label>
<p id="change"></p><nav id="near"></nav>
<small>差が16階調を超える画素。動画の圧縮差を含むため、確認する場所の目安です。面の検査は下表で確認できます。</small>
</div>
<script>
document.addEventListener("DOMContentLoaded",()=>{
 const data=/*MEASURE*/,rows=data.frames,[w,h]=data.size,el=id=>document.getElementById(id);
 const pair=el("pair"),border=el("border");
 pair.style.setProperty("--aspect",w/h);
 let zoom=false,fixed=null,last=-1;
 function focus(x,y){pair.style.setProperty("--origin",x+"% "+y+"%")}
 function refresh(f){
   const r=rows[f]; if(!r)return;
   if(!fixed){const [x,y]=r.peak||[w/2,h/2];focus(100*x/w,100*y/h)}
   el("change").textContent=f+" コマ　"+r.count.toLocaleString()+" 画素（"+(100*r.count/w/h).toFixed(3)+"%）　最大差 "+r.maximum+(r.rect?"　範囲 "+r.rect.join(" / "):"");
   if(last===f)return;last=f;
   const box=el("near");box.replaceChildren();
   for(let i=Math.max(0,f-3);i<=Math.min(f+3,n-1);i++){
     const b=document.createElement("button");b.textContent=i+" · "+rows[i].count;
     b.setAttribute("aria-pressed",String(i===f));b.onclick=()=>seek(i);box.append(b)
   }
 }
 function wipe(on){
   pair.classList.toggle("wipe",on);el("split").hidden=!on;
   el("wipe").setAttribute("aria-pressed",String(on));
   if(!on){fixed=null;zoom=false;pair.style.setProperty("--scale",1);el("zoom").setAttribute("aria-pressed","false")}
   border.oninput()
 }
 border.oninput=()=>pair.style.setProperty("--edge",border.value+"%");
 el("wipe").onclick=()=>{border.value=50;wipe(!pair.classList.contains("wipe"))};
 el("flip").onclick=()=>{border.value=+border.value===100?0:100;wipe(true)};
 el("zoom").onclick=()=>{zoom=!zoom;fixed=null;wipe(true);pair.style.setProperty("--scale",zoom?3:1);
   el("zoom").setAttribute("aria-pressed",String(zoom));refresh(+slider.value)};
 pair.addEventListener("click",e=>{
   if(!pair.classList.contains("wipe"))return;
   const b=pair.getBoundingClientRect();
   if(zoom){el("zoom").click();return}
   fixed=true;zoom=true;focus(100*(e.clientX-b.left)/b.width,100*(e.clientY-b.top)/b.height);
   el("zoom").setAttribute("aria-pressed","true");pair.style.setProperty("--scale",3)
 });
 el("largest").onclick=()=>seek(rows.reduce((a,b)=>a.count>=b.count?a:b).frame);
 document.addEventListener("haloTrial",event=>{
   wipe(false);el("diff").hidden=event.detail!==data.trial;
 });
 document.addEventListener("haloFrame",()=>refresh(+slider.value));refresh(0)
});
</script>"""
