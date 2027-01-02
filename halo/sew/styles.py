# Copyright (c) 2026 Lida
"""服の見本。

見本は assets/sew/styles/<名前>.json。{"name", "tags": […], "row": 手本の絵の段, "files": {"10_…": {"parts": […]}, …}, "sway": […]}
files の中身は、作品の models/*.json と同じ書き方。寸法は 体.json（手本の体の目印）の上の値で、着せるときに、着る人の体へ写す（fit.py）。
部品の read は、手本の絵から絵や輪郭を取り出すときの指定で、着せるときには使わない。
  shell・cape  {"colors": [色分けの色], "mirror": true}            服の絵を焼く
  flat         {"trace": [色], "view": 0, "z": [下, 上], "x": [左, 右], "near": ["#2c3048", 90]}   輪郭と絵を切り出す。near は、絵の色がこの色から離れた画素を除く"""
import copy, json
from pathlib import Path
import numpy as np
DIR = Path(__file__).resolve().parents[2] / "assets" / "sew" / "styles"
SHEET = DIR / "手本.png"


def files():
    out = {}
    for f in sorted(DIR.glob("*.json")):
        d = json.loads(f.read_text("utf8"))
        if "files" in d: out[d["name"]] = d
    return dict(sorted(out.items(), key=lambda x: x[1].get("row", 99)))


STYLE_ALIASES = {
    "casual": "普段着",
    "travel": "旅装",
    "blouse": "ブラウス",
    "kimono": "着物",
    # Simplified Chinese aliases
    "休闲装": "普段着",
    "便装": "普段着",
    "日常服": "普段着",
    "旅装": "旅装",
    "旅行装": "旅装",
    "衬衫": "ブラウス",
    "学院衬衫": "ブラウス",
    "和服": "着物",
}


def find(name):
    S = files()
    if isinstance(name, str):
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        name = STYLE_ALIASES.get(key, STYLE_ALIASES.get(name.strip(), name))
    if name in S: return S[name]
    hit = [d for n, d in S.items() if name in n or name in d.get("tags", ())]
    if len(hit) == 1: return hit[0]
    choices = "、".join(d["name"] for d in hit) if hit else "、".join(S)
    if hit:
        raise ValueError(
            f"服の見本「{name}」がいくつもあります / Ambiguous outfit template {name!r} / 服装模板「{name}」存在多个匹配。候補: {choices}"
        )
    raise ValueError(
        f"服の見本「{name}」がありません / Unknown outfit template {name!r} / 未找到服装模板「{name}」。使えるのは: {choices}"
    )


def _documents(t):
    """旧版を動かす前に、型・各部品・揺れの全てを保存できる形にする。"""
    import unicodedata
    marks = json.loads((DIR / "体.json").read_text("utf8"))
    docs = {"00_型": {"parts": [], "fit": {"marks": marks}}}
    used = {"00_型", "90_揺れ", "edits"}
    for name, q in t["files"].items():
        key = unicodedata.normalize("NFC", name).casefold()
        if not name or name in (".", "..") or any(c in name for c in "/\\:\0") or key in used:
            raise ValueError(f"服のファイル名を確認してください（{name}）")
        used.add(key)
        docs[name] = {"parts": [{k: v for k, v in p.items() if k != "read"} for p in q["parts"]]}
    if t.get("sway"):
        docs["90_揺れ"] = {"parts": [], "sway": t["sway"]}
    return {f"{name}.json": json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8")
            for name, data in docs.items()}


def write(t, folder):
    """見本を、作品の models/ と同じファイルに書く"""
    m = Path(folder)
    m.mkdir(parents=True, exist_ok=True)
    for name, data in _documents(t).items():
        (m / name).write_bytes(data)


def cut(p, sheet, out, name):
    """flat の部品の輪郭と絵を、手本から切り出す"""
    import cv2
    from PIL import Image
    from . import flat
    r = p["read"]; i = r.get("view", 0); m = sheet.mask(i, r["trace"]); c = sheet.cams[i]; k = sheet.n / c["h"] / 100; g = np.arange(sheet.n); X, Z = (g - sheet.n / 2 + .5) / k + c["o"] @ c["r"] * 100, (sheet.n / 2 - .5 - g) / k + c["o"] @ c["u"] * 100
    if "near" in r: m = m & (np.abs(sheet.art[i] - np.array([int(r["near"][0][j:j + 2], 16) for j in (1, 3, 5)])).max(2) < r["near"][1])
    for key, a in (("z", Z[:, None]), ("x", X[None])):
        if key in r: m = m & (a >= r[key][0]) & (a <= r[key][1])
    L = flat.trace(m, sheet, i, r.get("least", 60), r.get("grow", 1))
    if not L: raise ValueError(f"{p['name']}: 色分けの絵に、trace の色の塊がありません")
    A = np.concatenate([np.array(l) for l in L]); lo, hi = A.min(0) - .3, A.max(0) + .3; ix = np.flatnonzero((X >= lo[0]) & (X <= hi[0])); iz = np.flatnonzero((Z >= lo[1]) & (Z <= hi[1])); im = sheet.art[i][iz[0]:iz[-1] + 1, ix[0]:ix[-1] + 1]; ok = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)[iz[0]:iz[-1] + 1, ix[0]:ix[-1] + 1] > 0
    from .readart import spread
    im = cv2.resize(spread(im, ok), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC); f = out / f"{p['name']}.png"; Image.fromarray(np.clip(im + .5, 0, 255).astype(np.uint8)).save(f); h = .5 / k; p["flat"].update(outline=L, picture=f"{name}/{p['name']}.png", frame=[round(float(v), 3) for v in (X[ix[0]] - h, Z[iz[-1]] - h, X[ix[-1]] + h, Z[iz[0]] + h)])


def source(name): return next(p for p in DIR.glob("*.json") if json.loads(p.read_text("utf8")).get("name") == name)


def save(f, t): f.write_text(json.dumps(t, ensure_ascii=False, indent=1), "utf8")


def outlines(name, sheet=SHEET):
    """小物（flat）の輪郭と絵を、手本から取り出して見本へ書き込む。人物は要らないので、着せる前に行う"""
    from . import readart
    f = source(name); t = json.loads(f.read_text("utf8")); sh = readart.Sheet(sheet, t["row"]); out = DIR / name; out.mkdir(exist_ok=True); L = [p for q in t["files"].values() for p in q["parts"] if "flat" in p and "read" in p]; [cut(p, sh, out, name) for p in L]; save(f, t); return {p["name"]: len(p["flat"]["outline"]) for p in L}


def learn(desk, name, sheet=SHEET, only=None, stood=None):
    """手本の絵から、布の絵を焼いて見本へ書き込む。desk は、その見本を着せた作業台（人物はリダ）。stood(desk, {部品: 戻る力}) は、袖を垂らした立ち姿の点 {部品: 点} を返す関数"""
    from PIL import Image
    from . import readart
    f = source(name); t = json.loads(f.read_text("utf8")); sh = readart.Sheet(sheet, t["row"]); out = DIR / name; out.mkdir(exist_ok=True); told = {}
    X = stood(desk, {p["name"]: p["read"]["back"] for q in t["files"].values() for p in q["parts"] if "back" in p.get("read", {})}) if stood else None; b = desk.shot.b; V, T, at, o = [], [], {}, 0
    for n, p in desk.parts:
        v = X[n] if X else desk.shot.V[o:o + len(p.V)]; at[n] = (o, o + len(p.V)); V.append(v); T.append(np.asarray(p.T) + o); o += len(p.V)
    V, T = np.concatenate(V), np.concatenate(T)
    for q in t["files"].values():
        for p in q["parts"]:
            if "read" not in p or "flat" in p or only and p["name"] not in only: continue
            r = {k: v for k, v in p["read"].items() if k not in ("lining", "back")}; part = b.parts[p["name"]]; a, e = at[p["name"]]
            if "cape" in p: part = readart.grid_part(part)
            Vq, d_ = V, (getattr(part, "shell", None) or {}).get("draw")
            if d_ is not None: Vq = V.copy(); Vq[a:e] += d_[part.node]      # 手本の靴の底は、足の裏より浅く描かれている。読むときだけ合わせる
            im, got = readart.bake(part, Vq[a:e], (Vq, T), sh, **r); Image.fromarray(im).save(out / f"{p['name']}.png"); p["shell" if "shell" in p else "cape"]["picture"] = f"{name}/{p['name']}.png"
            if "shell" in p: p["shell"]["layout"] = dict(aspect=[round(float(v), 5) for v in part.aspect], rect={k: [round(float(v), 5) for v in x[:4]] for k, x in part.rect.items()})
            told[p["name"]] = got
            if "lining" in p["read"]: im, got = readart.bake(readart.grid_part(b.parts[p["name"]], back=True), V[a:e], (V, T), sh, colors=p["read"]["lining"], mirror=True, px=r.get("px", .001), least=.15); Image.fromarray(im).save(out / f"{p['name']}_裏.png"); p["cape"]["lining_picture"] = f"{name}/{p['name']}_裏.png"; told[p["name"] + "（裏）"] = got
    save(f, t); return told


def report(names=()):
    """命令 halo sew --styles の答え"""
    S = files(); L = [find(n)["name"] for n in names or ()]
    return {"服の見本": {n: dict(検索語="・".join(t.get("tags", ())), 部品="・".join(p["name"] for q in t["files"].values() for p in q["parts"]), 図=f"docs/参考/服ツール/見本_{n}.jpg") for n, t in S.items() if not L or n in L}, "使い方": "python -m halo sew projects/<名前> --style <見本の名前>"}


def put(project, name, keep=True):
    """見本の服を、作品に着せる：models/ の服を入れ替える。前の models/ は work/控え/ へ写してから → 付けた部品の名前"""
    import shutil, tempfile, time
    from .. import portable
    t = find(name); root = Path(project); root = root if root.is_dir() else Path(__file__).resolve().parents[2] / "projects" / str(project)
    if not (root / "project.json").is_file(): raise ValueError(f"作品 {project} がありません")
    parts = [p["name"] for q in t["files"].values() for p in q["parts"]]
    if not parts:
        raise ValueError("服の見本に部品がありません")
    m, edits = root / "models", root / "edits.json"
    if m.is_symlink() or getattr(m, "is_junction", lambda: False)():
        raise ValueError("服の保存先にリンクは使えません")
    if edits.is_symlink() or (edits.exists() and not edits.is_file()):
        raise ValueError("edits.json は通常ファイルを指定してください")
    sources = {root / "project.json": (root / "project.json").read_bytes()}
    if edits.exists():
        sources[edits] = edits.read_bytes()
    old = {p: portable._output_state(p) for p in m.glob("*.json")}
    docs = {m / n: data for n, data in _documents(t).items()}
    if edits not in sources:
        docs[edits] = b"[]"  # models/ の服は直しの記録がある作品にだけ付く。
    # macOSの大文字小文字・濁点の表記差で、同じ服を置換と取り下げに二重登録しない。
    outputs = {dest: None if dest == edits else portable._output_state(dest) for dest in docs}
    replaced = {before[:2] for before in outputs.values() if before is not None}
    retire = {p for p, before in old.items() if before is not None and before[:2] not in replaced}
    outputs.update({p: old[p] for p in retire})
    staging = Path(tempfile.mkdtemp(dir=root, prefix=".sew-"))
    generated = {}
    try:
        for dest, data in docs.items():
            path = staging / dest.name
            generated[path] = portable._write_new(path, lambda f: f.write(data), len(data), compare=data)
        if keep and m.is_dir() and any(m.iterdir()):
            parent = Path(__file__).resolve().parents[2] / "work" / "控え"
            parent.mkdir(parents=True, exist_ok=True)
            to = Path(tempfile.mkdtemp(dir=parent, prefix=f"{time.strftime('%Y%m%d_%H%M%S')}_{root.name}_服_"))
            shutil.copytree(m, to / "models", symlinks=True)
            print(f"前の服の控え：{to}")
        m.mkdir(exist_ok=True)
        if (m.is_symlink() or getattr(m, "is_junction", lambda: False)()
                or {p: portable._output_state(p) for p in m.glob("*.json")} != old):
            raise ValueError("着せ替え中に元の服が変更されました")
        portable._publish(staging, outputs, sources, generated, retire=retire)
    except BaseException as error:
        if not portable._clean_staging(staging, generated):
            error.add_note(f"作業先に残ったファイルを確認してください（{staging}）")
        raise
    if not portable._clean_staging(staging, generated):
        raise OSError(f"着せ替え後に作業先にファイルが残っています（{staging}）")
    return parts
