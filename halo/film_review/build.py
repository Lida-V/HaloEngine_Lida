"""試写・数値・選択肢を一つの確認ページにまとめる。"""
from collections import Counter
from pathlib import Path
from html import escape
import shutil
from ..production.execute import save
from ..reconsider.history import digest, read
from .decision import collect, classify
from .footage import compare, mark, closeups
from .screen import measure

REASONS = dict(uncertain="測定が不安定。再検査",design="演出を確認",retry="継続して見える。再試行",
               inspect="寄りと本編を比較",defer="技術記録に残す",protected="保護済み")


def prepare(folder,out):
    folder,out = Path(folder).resolve(),Path(out).resolve()
    binding,job,studio = collect(folder)
    out.mkdir(parents=True,exist_ok=False)
    screen = measure(folder,out)
    close = closeups(folder/"motion.glb",studio,screen,out)
    return assemble(folder,out,binding,job,screen,close)


def assemble(folder,out,binding,job,screen,close):
    if screen["input"]!=binding["input"] or screen["studio"]!=binding["studio"]:
        raise ValueError("別の版の投影結果です")
    result = read(folder/"result.json")
    changed = read(folder/"frames.json")
    base = Path(result["source"]).parent
    shots = list(dict.fromkeys(changed+[0,screen["frames"]//2,screen["frames"]-1]))[:3]
    while len(shots)<3:
        shots.append(shots[-1])
    shots.sort()
    for path,file in ((base,"before.mp4"),(folder,"after.mp4")):
        shutil.copyfile(path/"preview.mp4",out/file)
    video = compare(out/"before.mp4",out/"after.mp4",screen,out,shots)
    images = ["walk.png"]
    shown = [r for r in screen["rows"] if r["status"] in ("visible","small")]
    top = max(shown,key=lambda r:r["px"],default=None)
    if top:
        mark(video[top["frame"]],top["xy"],out/"mark.png")
        images.append("mark.png")
    for file in ("comparison.png","eye.png","views.png","orbit.png"):
        if (folder/file).is_file():
            shutil.copyfile(folder/file,out/file)
            images.append(file)
    images += [c["file"] for c in close]
    wings = read(folder/"loop.json")["selected"]
    groups = classify(screen,close,job,[wings["wing"]] if wings and not job.get("ignored") else [])
    evidence = {k:digest(out/k) for k in images+["before.mp4","after.mp4","screen.json","close.json"]}
    if (collect(folder)[0]!=binding or binding["before"]!=evidence["before.mp4"] or
            binding["after"]!=evidence["after.mp4"]):
        raise ValueError("制作中に試写が変更されました")
    arcs = result["arcs"]
    old = read(base/"result.json")["arcs"]
    if job.get("ignored"):
        from ..reconsider.history import pending_count
        arcs = dict(arcs,unresolved=pending_count(read(folder/"arcs.json"),job["ignored"]))
        old = dict(old,unresolved=pending_count(read(base/"arcs.json"),job["ignored"]))
    metrics = dict(before=result["before"],remaining=result["after"],frames=result["frames"],
                   pairs=arcs["unresolved"],self_pairs=arcs["self_pairs"]["unresolved"],
                   change=arcs["unresolved"]-old["unresolved"],
                   self_change=arcs["self_pairs"]["unresolved"]-old["self_pairs"]["unresolved"])
    sheet = dict(binding=binding,groups=groups,evidence=evidence,technical_ok=bool(result["ok"]),
                 metrics=metrics,counts=dict(Counter(x["status"] for x in screen["rows"])),
                 recommendation="iterate" if any(g["reason"]=="retry" for g in groups) else "review",
                 human="pending")
    save(out/"review.json",sheet)
    page(out,sheet,top,close,screen)
    return sheet


def page(out,sheet,top,close,screen):
    template = Path(__file__).with_name("page.html").read_text("utf8")
    m = sheet["metrics"]
    counts = Counter(sheet["counts"])
    panels = []
    for item in close:
        w,d = item["wide"],item["detail"]
        label = f'{escape(w["part"])}　{w["frame"]}コマ　面 {w["face"]}'
        zoom = str(d.get("px","未測定")) if d["status"]!="unseen" else "標本で見えず"
        panels.append(f'<h3>{label}</h3><p>本編 {w["px"]} px²　／　寄り {zoom} px²</p>'
                      f'<img loading="lazy" alt="拡大と無地" src="{item["file"]}">')
    if top:
        panels.insert(0,f'<p>{top["frame"]}コマ。丸印と右の切り出しが本編で最も大きい安定例です。</p><img alt="該当位置" src="mark.png">')
    for file,label in (("comparison.png","羽の比較　上が入力、下が候補"),("eye.png","右目の比較　上が入力、下が候補"),
                       ("views.png","顔・無地の四方向"),("orbit.png","全身を15度ずつ確認")):
        if file in sheet["evidence"]:
            panels.append(f'<details><summary>{label}</summary><img loading="lazy" src="{file}" alt="{label}"></details>')
    rows = []
    for g in sheet["groups"]:
        k = escape(g["part"])
        action = '<option value="try">再探索を許可</option>' if g["available"] else ""
        rows.append(f'<tr><th>{k}</th><td>{g["total"]}</td><td>{REASONS[g["reason"]]}</td>'
                    f'<td><select aria-label="{k}" data-part="{k}"><option value="auto">推奨に従う</option>'
                    f'<option value="protect">保護する</option>{action}</select></td></tr>')
    fields = dict(version=digest(out/"review.json"),rows="".join(rows),panels="".join(panels),
                  dimensions=" × ".join(map(str,screen["size"])),fps=screen["fps"],**m,
                  seen=counts["visible"],small=counts["small"],unseen=counts["unseen"]+counts["outside"],
                  unclear=counts["unstable"]+counts["unknown"],change_text=f'{m["change"]:+,}',
                  self_text=f'{m["self_change"]:+,}',tech="合格" if sheet["technical_ok"] else "未達",
                  advice="画面で続けて見える箇所を再試行できます。" if sheet["recommendation"]=="iterate"
                  else "自動修正を優先する箇所はありません。寄りと本編で印象を確認してください。")
    for k,v in fields.items():
        template = template.replace("@@"+k+"@@",str(v))
    (out/"index.html").write_text(template,"utf8")
