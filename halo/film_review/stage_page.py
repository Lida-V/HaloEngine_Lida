"""演出の候補と保留理由を並べる。人の回答は表示した版に限って別保存。"""
from pathlib import Path
from html import escape
from hashlib import sha256
import json
import os
import stat
from tempfile import mkdtemp
from ..reconsider.history import digest
from ..ui.web import HALO_REVIEW_CSS, halo_brand_bar

STATES = dict(unmeasured="画像評価の不足",contacts_missing="接触の対象が未設定",review="演出確認待ち",
              scope="制作元またはカットの確認が必要",protected="保護した設定を維持",
              cue_review="既存の表情を確認",goal_review="演出目標の確認待ち",
              human="演技の判断を保留",hold="候補を保留して初稿を維持",candidate="改善候補を選択")


def gesture(record,cut):
    """笑顔が最も強いコマの位置と同じカットの先頭を比較する。"""
    face = cut["face"].get("mouthSmile")
    if not face or face["span"]<=.02:
        return ""
    start,peak = cut["start"],face["frame"]
    a,b = record["timeline"][start],record["timeline"][peak]
    if not all(k in r for r in (a,b) for k in ("Hand.R","Hand.L","com_m")):
        return ""
    def shift(k,i):
        return (b[k][i]-a[k][i])*1000
    return (f'<p>笑顔が最も強い {peak} コマ目　開始時からの手首の高さの変化　'
            f'右 {shift("Hand.R",2):+.1f} mm ／ 左 {shift("Hand.L",2):+.1f} mm<br>'
            f'重心の位置の変化　X {shift("com_m",0):+.1f} mm ／ Y {shift("com_m",1):+.1f} mm'
            '（世界座標）</p>')


def publish(out,result):
    from .direct import checked_source,copy_checked
    from ..portable import save_documents
    parts = []
    media = {}
    copies = {}
    originals = {}
    def asset(path,name,expected):
        path = Path(path)
        originals.setdefault(path,_stamp(path))
        copies[out/name] = copy_checked(path,out/name,expected)
        media[name] = expected
        return name
    def panel(item,index,step=None):
        folder = Path(item["folder"])
        studio,record,_,arcs = checked_source(item)
        perf = item["performance"]
        name = "初稿" if not index else f"別案 {index}"
        if result["selected"]==str(folder):
            name += "　／　確認対象"
        movie = asset(studio/"preview.mp4",f"preview-{index}.mp4",perf["video"])
        blocks = [f'<section><h2>{name}</h2><video controls muted playsinline loop src="{movie}"></video>']
        for i,(score,cut) in enumerate(zip(perf["scores"],perf["cuts"],strict=True)):
            if "error" in score:
                blocks.append(f'<p>画像評価を保留　{escape(score["error"])}</p>')
            else:
                blocks.append(f'<h3>魅力 {score["appeal"]} / 5　演技の自然さ {score["natural"]} / 5</h3>'
                              f'<p>{escape(score["reason"])}</p>')
            if "sheet" in score:
                file = asset(score["sheet"],f"cut-{index}-{i}.png",score.get("sheet_sha256"))
                blocks.append(f'<a href="{file}"><img src="{file}" alt="全身と同じ時刻の顔"></a>')
            blocks.append(gesture(record,cut))
            if "opening" in perf and i==0:
                onset = perf["opening"]
                tracks = {"笑顔":onset["mouthSmile"],"頭":onset["motion"]["Head"],
                          "左手":onset["motion"]["Hand.L"],"右手":onset["motion"]["Hand.R"],
                          "腰":onset["motion"]["Pelvis"]}
                values = "　".join(f"{label} {int(f)}" if f is not None else f"{label} 未検出"
                                  for label,f in tracks.items())
                blocks.append(f'<p><b>動き出すコマ（先頭は0）</b>　{values}</p>'
                              '<p>笑顔は口角キーの変化が0.005、頭・手・腰は移動が0.1 mmを超えた最初のコマです。</p>')
            rows = "".join(f'<tr><td>{escape(k)}</td><td>{v["frame"]}</td><td>{v["peak_m_s2"]:.3f}</td></tr>'
                           for k,v in cut["tracks"].items())
            face = "　".join(f'{escape(k)}　変化幅 {v["span"]:.3f}' for k,v in cut["face"].items())
            blocks.append(f'<details><summary>全コマの動きと表情キー</summary><p>{face}</p><table>'
                          f'<tr><th>追跡点</th><th>最大時のコマ</th><th>最大加速度 m/s²</th></tr>{rows}</table></details>')
        if step:
            for votes in step["votes"]:
                for j,v in enumerate(votes):
                    winner = {"A":"別案" if j else "初稿","B":"初稿" if j else "別案","tie":"同等・判断保留"}[v["winner"]]
                    blocks.append(f'<p><b>比較 {j+1}　{winner}</b>　{escape(v["reason"])}</p>')
            for warning in step["reasons"]:
                blocks.append(f'<p class="warn">{escape(warning)}</p>')
            for issue in step.get("contacts",[]):
                if "parts" in issue:
                    pair = escape(" × ".join(issue["parts"]))
                    when = issue["example"]["frame"]
                    blocks.append(f'<p class="warn">{pair}　新規・悪化・発生時刻の変化 {issue["count"]:,} 組'
                                  f'（代表例の最大時刻 {when} コマ）</p>')
        if arcs is None:
            metric = record["metrics"]
            gap,slide = (metric.get(k) for k in ("sole_gap_mm","sole_step_mm"))
            if gap is not None and slide is not None:
                blocks.append(f'<p>支持足と床の最大差 {gap:.3f} mm　水平移動 {slide:.3f} mm</p>')
            counts = {}
            for event in record["audit"]["after"]:
                if event["kind"] in ("collapse","stretch"):
                    key = event["part"]
                    counts[key] = counts.get(key,0)+event["count"]
            changes = "　".join(f"{escape(k)} {n:,}" for k,n in counts.items())
            blocks.append(f'<p>面の伸び・つぶれ　延べ {sum(counts.values()):,} 件　{changes}</p>')
        badges = []
        evidence = []
        for r in item["contacts"]:
            c = r["counts"]
            labels = ("declared_contact","likely_attachment","penetration_risk","review")
            values = "".join(f'<td>{c[k]:,}</td>' for k in labels)
            title = escape(" × ".join(r["parts"]))
            if r.get("reasons") and "Halo_Hair" in r["parts"]:
                sub = r["reasons"]
                evidence.append(f'<li>{title}　新しい面 {sub.get("new_region",0):,}　'
                                f'同じ組で深くなったもの {sub.get("growth",0):,}　'
                                f'接触相手の移り変わりの可能性 {sub.get("possible_slide",0):,}　'
                                f'その他の新しい組 {sub.get("new_pair",0):,}</li>')
            extras = "未測定" if r["inner"] is None else f'{r["inner"]:,} ／ {r["unresolved"]:,}'
            badges.append(f'<tr><td>{title}</td>{values}<td>{extras}</td></tr>')
        blocks.append('<h3>接触の内訳</h3><div class="scroll"><table><tr><th>部品</th><th>指定接触</th>'
                      '<th>接合候補</th><th>貫通候補</th><th>要確認</th><th>途中のみ ／ 未確定</th></tr>'
                      +''.join(badges)+'</table></div>')
        if item.get("ignored"):
            blocks.append('<p>リダの髪と左右の羽の干渉は検査・採否の対象外です。</p>')
        if evidence:
            blocks.append('<h3>髪と羽の貫通候補の内訳</h3><ul>'+"".join(evidence)+'</ul>'
                          '<p>「新しい面」は片方以上の面が休止時に相手部品と交差していない組です。'
                          '接触相手が移った可能性のある組も検査に残しています。</p>')
        text = "、".join(item["issues"])
        if item.get("remaining") is not None:
            text += f'変形異常 {item["remaining"]} 件'
        if item.get("blocked"):
            text += f'　補正保留 {len(item["blocked"])} 件'
        blocks.append(f'<p class="warn">{escape(text)}</p></section>')
        parts.append("".join(blocks))
    panel(result["initial"],0)
    for i,step in enumerate(result["trials"],1):
        panel(step["item"],i,step)
    # 回答に付ける版は今回の記録から決める。途中で置き換わったファイルを採用しない。
    def encode(data):
        return json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False).replace("\n",os.linesep).encode()
    record,listing = encode(result),encode(media)
    token = sha256(record).hexdigest()+sha256(listing).hexdigest()
    intent = escape(result["initial"]["performance"]["intent"])
    state = STATES[result["state"]]
    options = ['<option value="">確認対象を使う</option>']
    items = [result["initial"]]+[s["item"] for s in result["trials"]]
    for i,item in enumerate(items):
        label = f"別案 {i}" if i else "初稿"
        options.append(f'<option value="{i}">{label}を修正する</option>')
    compare = ""
    if len(items)>1:
        compare = '<section><h2>同じ時刻で比較</h2><div class="pair">'
        for i in (0,len(items)-1):
            label = f"別案 {i}" if i else "初稿"
            compare += f'<div>{label}<video muted playsinline preload="auto" src="preview-{i}.mp4"></video></div>'
        compare += ('</div><label>位置　<input id="scrub" type="range" min="0" max="1000" value="0">'
                    '　<output id="at">0.000 秒</output></label></section>')
    page = f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>演出の確認 ｜ LidaHaloEngine</title>
<style>{HALO_REVIEW_CSS}
body{{margin:0 auto;padding:24px 3vw 48px;width:min(96vw,1080px)}}
section{{padding:20px 22px;background:var(--halo-surface);border:1px solid var(--halo-border);border-top-color:var(--halo-border-hi);box-shadow:inset 0 1px 0 rgba(198,220,255,.1);margin:18px 0}}
section h2{{margin-top:0;padding-top:0;border-top:none}}
video,img{{max-height:54vh;object-fit:contain;margin:12px auto}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.pair>div{{color:var(--halo-gold-bright);font-family:var(--halo-mono);font-size:12.5px}}
#scrub{{width:60%;vertical-align:middle}}
.scroll{{overflow:auto}}
summary{{cursor:pointer;color:var(--halo-crystal-bright);font-weight:600}}
.warn{{background:var(--halo-warn-bg);color:var(--halo-warn-ink);border:1px solid rgba(229,154,84,.35);border-left:3px solid var(--halo-warn);padding:8px 12px;margin:8px 0}}
textarea{{display:block;width:100%;min-height:78px;margin:12px 0}}
button#save{{background:linear-gradient(180deg,#EBC67D 0%,#C89B4D 100%);border-color:var(--halo-gold-bright);color:var(--halo-ink-on-gold);font-weight:700;padding:8px 18px}}
button#save:hover{{background:linear-gradient(180deg,#F6D89B 0%,#D9AC5B 100%);color:#090A0D}}
.status-chip{{display:inline-block;padding:2px 10px;background:var(--halo-void);border:1px solid var(--halo-gold-deep);color:var(--halo-gold-bright);font-family:var(--halo-mono);font-size:12.5px;margin-right:8px}}
</style>
{halo_brand_bar("演出確認", state)}
<h1>{intent}</h1><p><span class="status-chip">{state}</span>見た目は未承認</p>
<p>魅力は役の気持ちが伝わるかを評価した推定値です。上段は本編、下段は同時刻の顔です。加速度の最大値は動きの確認位置を示します。</p>
{compare}{''.join(parts)}
<p>接触は指定部品間で交差した三角形の組を一度ずつ数えます。途中のみ・未確定は区間ごとの延べ数です。貫通候補には意図した重なりも含まれます。接合候補も検査に残します。</p>
<section><h2>確認対象への回答</h2><p>演出の採否と技術判定は別々に記録します。</p>
<select id="status"><option value="wait">保留</option><option value="revise">演出を再調整</option><option value="accept">見た目を承認</option></select>
<select id="target" disabled aria-label="再調整する版">{''.join(options)}</select>
<textarea id="memo" aria-label="演出メモ" placeholder="例　笑顔に合わせて会釈し、右手を振って。重心を少し左へ。"></textarea><button id="save">回答を保存</button>
　<a href="result.json">計測記録</a><p>再調整の回答は produce の --feedback で読み込めます。回答はこの端末に保存されます。制作工程へ読み込むまで元の記録は変わりません。</p></section>
<script>
const scrub=document.getElementById("scrub"), target=document.getElementById("target");
document.getElementById("status").onchange=e=>{{target.disabled=e.target.value!=="revise"}};
if(scrub){{
 const videos=Array.from(document.querySelectorAll(".pair video"));
 scrub.oninput=()=>{{
  const duration=Math.min(...videos.map(v=>v.duration));
  if(!Number.isFinite(duration))return;
  const t=Math.min(duration-.001,duration*scrub.value/1000);
  videos.forEach(v=>{{v.currentTime=t}});
  document.getElementById("at").textContent=t.toFixed(3)+" 秒";
 }};
 videos.forEach(v=>v.onloadedmetadata=scrub.oninput);
}}
document.getElementById("save").onclick=()=>{{
const a=document.createElement("a"),r={{version:"{token}",visual:document.getElementById("status").value,note:document.getElementById("memo").value}};
if(r.visual==="revise"&&target.value!=="")r.target=Number(target.value);
a.href=URL.createObjectURL(new Blob([JSON.stringify(r,null,2)],{{type:"application/json"}}));
a.download="performance.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}}
</script></html>"""
    if any(_stamp(path)!=version for path,version in originals.items()):
        raise ValueError("試写ページの作成中に元の動画または比較画像が変わりました")
    files = {out/"media.json":listing,out/"index.html":page.encode("utf8")}
    save_documents(files,dict.fromkeys(files)|copies,{out/"result.json":record},keep=copies)


def read(path):
    from ..graphics import read_saved_json
    return read_saved_json(path,label="試写の記録")


def candidates(plan,*,resume=False):
    """finish と同じ選択を復元する。再開元の旧記録には選択欄がないことがある。"""
    trials = plan.get("trials")
    if (plan.get("scope")!="actor.direction" or not isinstance(trials,list)
            or any(not isinstance(t,dict) or type(t.get("preferred")) is not bool for t in trials)):
        raise ValueError("試写の初稿と別案を確認できません")
    items = [plan.get("initial")]+[t.get("item") for t in trials]
    folders = set()
    for item in items:
        if (not isinstance(item,dict) or type(item.get("technical_ok")) is not bool
                or not isinstance(item.get("folder"),str) or not item["folder"].strip()
                or item["folder"] in folders):
            raise ValueError("試写の候補と制作元を一意に確認できません")
        folders.add(item["folder"])
    selected = items[-1] if trials and trials[-1]["preferred"] else items[0]
    if (((not resume or "selected" in plan) and plan.get("selected")!=selected["folder"])
            or plan.get("technical_ok",selected["technical_ok"]) is not selected["technical_ok"]):
        raise ValueError("試写の選択と判定記録が一致しません")
    return items,selected


def _stamp(path):
    """大きな動画を再読込せず、照合後の移動・書き換えを検出する。"""
    try:
        info = path.stat()
    except OSError as error:
        raise ValueError(f"試写のファイルを確認できません: {path}") from error
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"試写のファイルを確認できません: {path}")
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns


def _check_media(folder,items,media,checked):
    """表示した初稿と別案を、採点時の記録から組み立てた一覧で照合する。"""
    expected = {}
    for index,item in enumerate(items):
        perf = item["performance"]
        expected[f"preview-{index}.mp4"] = perf["video"]
        for i,score in enumerate(perf["scores"]):
            if "sheet" not in score:
                continue
            name = f"cut-{index}-{i}.png"
            source = Path(score["sheet"])
            if source not in checked:
                checked[source] = _stamp(source)
            current = digest(source)
            # 旧版には採点時の記録がない。再採点と同じく原本と写しを照合する。
            if current!=score.get("sheet_sha256",current):
                raise ValueError(f"採点した画像が変わりました: {name}")
            expected[name] = current
    if expected!=media:
        raise ValueError("試写の素材一覧が採点した版と一致しません")
    for name,value in expected.items():
        path = folder/name
        if path not in checked:
            checked[path] = _stamp(path)
        if digest(path)!=value:
            raise ValueError(f"試写の素材が変わりました: {name}")


def _write_reply(path,decision):
    """専用の作業先でも先着の回答を上書きしない。読み戻した自分の版だけを返す。"""
    from ..portable import _write_new
    raw = json.dumps(decision,ensure_ascii=False,indent=2,allow_nan=False).replace("\n",os.linesep).encode()
    def emit(stream):
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return _write_new(path,emit,len(raw),compare=raw)


def respond(folder,answer,out):
    from ..portable import _move_new,_clean_staging,_check_folder,child_directory,_output_state
    from ..file_move import parent_guard
    from .direct import checked_source
    check_parent = parent_guard(out,"試写の回答",ValueError)
    checked = {p:_stamp(p) for p in (folder/"result.json",folder/"media.json")}
    version = digest(folder/"result.json")+digest(folder/"media.json")
    if not isinstance(answer,dict) or answer.get("version")!=version:
        raise ValueError("別の版への回答です")
    plan = read(folder/"result.json")
    media = read(folder/"media.json")
    items,item = candidates(plan)
    if answer.get("visual") not in ("wait","revise","accept") or not isinstance(answer.get("note",""),str):
        raise ValueError("回答を確認してください")
    if "target" in answer:
        target = answer["target"]
        if answer["visual"]!="revise" or type(target)!=int or not 0<=target<len(items):
            raise ValueError("別案の指定は再調整のときだけ有効です")
        item = items[target]
    source = checked_source(item)
    studio,_,report,_ = source
    if item["technical_ok"]!=bool(report.get("ok")):
        raise ValueError("試写の技術判定が制作元と一致しません")
    contacts = Path(item["directory"])/"contacts.json"
    records = [Path(item["folder"])/"result.json"]
    if report.get("scope")=="actor":
        records.append(studio/"result.json")
    else:
        records.extend((Path(report["actor_folder"])/"studio/result.json",studio/"arcs.json"))
        if (studio/"history.json").is_file():
            records.append(studio/"history.json")
    for path in (studio/"motion.glb",studio/"preview.mp4",contacts,*records):
        checked[path] = _stamp(path)
    decision = dict(selected=item["folder"],visual=answer["visual"],technical_ok=item["technical_ok"],
                    note=answer.get("note",""),version=answer["version"],ok=False)
    # 回答を同じボリュームで準備し、確認が済んだフォルダだけを空いている名前へ移す。
    out.parent.mkdir(parents=True,exist_ok=True)
    check_parent()
    check_parent = parent_guard(out,"試写の回答",ValueError)
    staged = Path(mkdtemp(prefix=".halo-answer-",dir=out.parent))
    identity = child_directory(staged)
    reply = staged/"decision.json"
    generated = {}
    moved = False
    try:
        generated[reply] = _write_reply(reply,decision)
        _check_media(folder,items,media,checked)
        if (digest(studio/"motion.glb")!=item["performance"]["glb"]
                or digest(studio/"preview.mp4")!=item["performance"]["video"]
                or digest(contacts)!=item["contacts_sha256"]
                or checked_source(item)!=source):  # 旧版も今回の照合中に変わったら止める。
            raise ValueError("制作元が変わりました")
        if version!=digest(folder/"result.json")+digest(folder/"media.json"):
            raise ValueError("回答の確認中に試写の記録が変わりました")
        if read(reply)!=decision:
            raise ValueError("保存中に回答が変わりました")
        for path,before in checked.items():
            if _stamp(path)!=before:
                raise ValueError(f"回答の確認中にファイルが変わりました: {path}")
        def verify(directory):
            check_parent()
            _check_folder((directory,*identity[1:]))
            path = directory/reply.name
            if list(directory.iterdir())!=[path] or _output_state(path)!=generated[reply]:
                raise ValueError(f"保存中に回答またはフォルダの内容が変わりました（{directory}）")
        verify(staged)
        _move_new(staged,out)
        moved = True
        verify(out)
    except BaseException as error:
        # 改名直後に移動処理が例外を返すこともある。移動先には手を加えない。
        if moved or (not os.path.lexists(staged) and os.path.lexists(out)):
            error.add_note(f"移動後の回答を確認してください（{out}）")
        elif not _clean_staging(staged,generated,identity):
            error.add_note(f"回答の作業先を確認してください（{staged}）")
        raise
    return decision
