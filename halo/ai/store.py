# Copyright (c) 2026 Lida
"""AIモデルの一覧・取得・照合。登録の正本は models.json（配布元・版・大きさ・SHA-256・利用条件）。

    python -m halo models                          一覧（用途・容量・GPU・利用条件・入っているか）
    python -m halo models get motionbricks         利用条件を出して止まる。本人が読んで同意したら --accept を付けてもう一度
    python -m halo models get motionbricks --accept [--from フォルダ]     取得（途中からの再開可）→ 照合 → 試し生成
    python -m halo models link kimodo フォルダ     もう作ってある専用の環境（.venv・source・models・hf-cache/hub）へつなぐ。写しは作らない
    python -m halo models link motionbricks フォルダ   もう入っているモデルを、写さずに使う（フォルダの中から探して照合する）
    python -m halo models check motionbricks       中身を照合し直す
    python -m halo models remove motionbricks      消す

置き場所はエンジンの models/（環境変数 HALO_MODELS で変えられる）。照合が済むまで、使える名前では置かない。"""
import hashlib, importlib.util, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
from ..core.geom import ROOT
from . import env
LIST = json.loads(Path(__file__).with_name("models.json").read_text("utf8")); MARK, LINK, BLOCK = "ready.json", "link.json", 1 << 20


class Missing(RuntimeError):
    """モデルがまだ無い。文に、取得の命令が入る"""


def home(): return Path(os.environ.get("HALO_MODELS") or ROOT / "models")
def size(n): return f"{n / 1e9:.2f}GB" if n >= 1e9 else f"{n / 1e6:.0f}MB"
def total(m): return sum(f["bytes"] for f in m["files"])


def item(key):
    if key not in LIST: raise ValueError(f"モデル {key} は登録にありません。使えるのは {', '.join(LIST)}")
    return LIST[key]


def find(key):
    """使えるフォルダ。取得済み（照合の印つき）が先、無ければ以前からの置き場所。無ければ None"""
    m = item(key); d = home() / m["folder"]; full = lambda d: all((d / f["name"]).is_file() and (d / f["name"]).stat().st_size == f["bytes"] for f in m["files"]) and ("env" not in m or env.python(d).is_file() and (d / "source/kimodo/model/load_model.py").is_file())
    if (k := linked(key)): return k if full(k) else None
    if (d / MARK).is_file() and full(d): return d
    return next((p for q in m.get("elsewhere", []) if full(p := Path(q).expanduser())), None)


def linked(key):
    """link でつないだ先。無ければ None"""
    p = home() / item(key)["folder"] / LINK; return Path(json.loads(p.read_text("utf8"))["folder"]) if p.is_file() else None


def python(root): return env.python(root)


def lacking(m): return [k for k in m["needs"] if importlib.util.find_spec(k) is None]


def need(key):
    d, m = find(key), item(key)
    if d is None: raise Missing(f"{m['name']} がまだありません（{size(total(m))}）。python -m halo models get {key} で取得できます")
    if lacking(m): raise Missing(f"{m['name']} を動かすのに {'・'.join(lacking(m))} が要ります。python -m pip install {' '.join(m['needs'][k] or k for k in lacking(m))}")
    return d


def rows():
    return [dict(id=k, name=m["name"], use=m["use"], size=size(total(m)), gpu=m["gpu"], license=m["license"]["name"], commercial=m["license"]["commercial"], ready=bool(d := find(k)) and not lacking(m), folder=str(d) if d else None, lacking=lacking(m), get=f"python -m halo models get {k}") for k, m in LIST.items()]


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(BLOCK): h.update(b)
    return h.hexdigest()


def fetch(f, dst, say, tries=4):
    """1ファイルを <名前>.part へ取り、照合してから名前を変える。途中で切れたら、続きから取り直す"""
    dst.parent.mkdir(parents=True, exist_ok=True); show = f["name"].split("/")[-1]; part = dst.with_name(dst.name + ".part"); at = lambda: part.stat().st_size if part.is_file() else 0
    if at() > f["bytes"]: part.unlink()
    for k in range(tries):
        if at() == f["bytes"]: break
        try:
            r = urllib.request.Request(f["url"], headers={"User-Agent": "Mozilla/5.0", **({"Range": f"bytes={at()}-"} if at() else {}), **({"Authorization": f"Bearer {t}"} if f.get("gated") and (t := env.token()) else {})})
            with urllib.request.build_opener(env.Guard).open(r, timeout=60) as q, open(part, "ab" if q.status == 206 else "wb") as o:      # 続きを返さない配布元なら、最初から書き直す
                t = 0.
                while b := q.read(BLOCK):
                    o.write(b)
                    if time.monotonic() - t > 3: t = time.monotonic(); say(f"  {show} {o.tell() / f['bytes']:.0%}（{size(f['bytes'])}）")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and f.get("gated"): raise RuntimeError(env.ask(f["gated"]))
            if e.code in (401, 403, 404, 410): raise RuntimeError(f"配布元が {e.code} を返しました：{f['url']}")
            if k == tries - 1: raise RuntimeError(f"取得できませんでした（{e}）。同じ命令で続きから取れます")
        except OSError as e:
            if k == tries - 1: raise RuntimeError(f"取得できませんでした（{e}）。同じ命令で続きから取れます")
        if at() < f["bytes"]: time.sleep(2 ** k)
    settle(f, part, dst, say)


def settle(f, part, dst, say):
    say(f"  {f['name'].split('/')[-1]} を照合しています"); n = part.stat().st_size
    if n != f["bytes"] or digest(part) != f["sha256"]: part.unlink(); raise RuntimeError(f"{f['name']} の中身が登録と違うので捨てました（{n} バイト）。もう一度取得してください")
    part.replace(dst)


def refs(m, d):
    """公式の読み込みは「最新」を探すので、決めた版を最新として教える"""
    for f in m["files"]:
        if len(q := f["name"].split("/snapshots/")) == 2: p = d / q[0] / "refs/main"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(q[1].split("/")[0], "utf8")


def link(key, folder):
    """もう作ってある専用の環境を使う。中身は写さず、変えない"""
    m, d = item(key), Path(folder).expanduser().resolve()
    if "env" not in m: d = seek(m, d)
    lack = [f["name"] for f in m["files"] if not ((d / f["name"]).is_file() and (d / f["name"]).stat().st_size == f["bytes"])] + [n for n, p in ((".venv", env.python(d)), ("source", d / "source/kimodo/model/load_model.py")) if "env" in m and not p.is_file()]
    if lack: raise ValueError(f"{d} には足りない物があります：{'、'.join(lack[:5])}{f' ほか{len(lack) - 5}つ' if len(lack) > 5 else ''}")
    p = home() / m["folder"] / LINK; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(dict(folder=str(d)), ensure_ascii=False), "utf8"); return dict(ok=True, id=key, folder=str(d), next=f"python -m halo models check {key} で、照合と試し生成ができます")


def seek(m, d):
    """専用の環境が要らないモデルを、フォルダの中から名前・大きさ・照合値で探す → モデルのあるフォルダ"""
    if not d.is_dir(): raise ValueError(f"{d} というフォルダがありません")
    for p in d.rglob(m["files"][0]["name"]):
        q = p.parents[len(Path(m["files"][0]["name"]).parts) - 1]
        if all((x := q / f["name"]).is_file() and x.stat().st_size == f["bytes"] and digest(x) == f["sha256"] for f in m["files"]): return q
    raise ValueError(f"{d} の中に、登録と同じ {m['files'][0]['name']} がありません")


def terms(key):
    m = item(key); return dict(id=key, name=m["name"], use=m["use"], size=size(total(m)), gpu=m["gpu"], license=m["license"], home=m["home"], source=sorted({f["url"].split("/resolve/")[0] for f in m["files"]} | ({m["env"]["source"]["url"]} if "env" in m else set())), folder=str(home() / m["folder"]), also=([f"専用の Python 環境（約{size(m['env']['size'])}。作る途中は約{size(m['env']['room'])}）を、エンジンとは別に作ります"] if "env" in m else []) + [f"python の {m['needs'][k]} を pip で入れます" if m["needs"][k] else f"python の {k} は自分で入れてください" for k in lacking(m)])


def get(key, accept=False, src=None, say=lambda s: print(s, file=sys.stderr, flush=True)):
    m = item(key); d = home() / m["folder"]
    if not accept: return dict(ok=False, accepted=False, terms=terms(key), next=f"本人が利用条件（{'、'.join([m['license']['url'], *m['license'].get('more', [])])}）を読み、同意したら python -m halo models get {key} --accept")
    if "env" in m and src: raise ValueError(f"{key} は専用の環境ごと使います。もう作ってあるなら python -m halo models link {key} <フォルダ>")
    if linked(key): raise ValueError(f"{key} は {linked(key)} へつないであります。取得し直すなら、先に python -m halo models remove {key}（つながりだけ外します）")
    d.mkdir(parents=True, exist_ok=True); todo = [f for f in m["files"] if not ((d / f["name"]).is_file() and (d / f["name"]).stat().st_size == f["bytes"] and digest(d / f["name"]) == f["sha256"])]; room = sum(f["bytes"] for f in todo) + (200 << 20) + (m["env"]["room"] if "env" in m and not env.has(d, m["env"]["packages"]) else 0)
    if todo and shutil.disk_usage(d).free < room: raise RuntimeError(f"{d} の空きが足りません（{size(room)} 必要）。環境変数 HALO_MODELS で置き場所を変えられます")
    if "env" in m: todo.sort(key=lambda f: (not f.get("gated"), f["bytes"]))      # 本人の承認が要る小さい物を最初に。足りなければ、大きい物を取る前に案内する
    for f in todo[:1]: fetch(f, d / f["name"], say) if src is None else None
    if "env" in m: env.source(m["env"]["source"], d, say); env.build(m["env"], d, say); refs(m, d)
    for f in todo[1:] if src is None else todo:
        if src is None: fetch(f, d / f["name"], say); continue
        a = Path(src) / f["name"]
        if not a.is_file(): raise ValueError(f"{a} がありません")
        shutil.copyfile(a, p := d / (f["name"] + ".part")); settle(f, p, d / f["name"], say)
    for k in lacking(m):
        if m["needs"][k]: say(f"  {m['needs'][k]} を入れています"); subprocess.run([sys.executable, "-m", "pip", "install", m["needs"][k]], check=False, stdout=sys.stderr); importlib.invalidate_caches()
    (d / "NOTICE.txt").write_text(f"{m['name']}\n{m['license']['notice']}\n{m['license']['url']}\n{m['home']}\n", "utf8")
    (d / MARK).write_text(json.dumps(dict(id=key, accepted=time.strftime("%Y-%m-%d"), license=m["license"]["name"], files={f["name"]: f["sha256"] for f in m["files"]}), ensure_ascii=False, indent=1), "utf8")
    return dict(ok=not lacking(m), ready=not lacking(m), id=key, folder=str(d), lacking=lacking(m), test=trial(key) if not lacking(m) else None)


def trial(key):
    """入れた物が、このPCで本当に動くか"""
    t = time.perf_counter()
    if key == "motionbricks":
        from . import bricks, join
        bricks.load.cache_clear(); r = join.trial(); return dict(r, seconds=round(time.perf_counter() - t, 1))
    if key == "kimodo":
        from . import act
        r = act.trial(); return dict(r, seconds=round(time.perf_counter() - t, 1))
    if key == "animeface":
        import numpy as np
        from ..face import net
        q = net.landmarks28(np.full((256, 256, 3), 255, np.uint8), [(0, 0, 255, 255)]); return dict(ok=q is not None and q.shape == (1, 28, 3), seconds=round(time.perf_counter() - t, 1))


def check(key):
    m, d = item(key), find(key)
    if d is None: need(key)
    bad = [f["name"] for f in m["files"] if digest(d / f["name"]) != f["sha256"]] + (["source"] if "env" in m and not linked(key) and not env.source_ok(m["env"]["source"], d) else []); return dict(ok=not bad and not lacking(m), id=key, folder=str(d), broken=bad, lacking=lacking(m), test=None if bad or lacking(m) else trial(key))


def remove(key):
    """このエンジンが置いた物だけを消す（以前からの置き場所と、link でつないだ先は触らない）"""
    m = item(key); d = home() / m["folder"]; gone, made = [], (d / MARK).is_file() or (d / "source").is_dir()
    for n in [f["name"] for f in m["files"]] + [f["name"] + ".part" for f in m["files"]] + [MARK, LINK, "NOTICE.txt"]:
        if (d / n).is_file(): (d / n).unlink(); gone.append(n)
    if "env" in m and made:
        for n in (".venv", "source"):
            if (d / n).is_dir(): shutil.rmtree(d / n); gone.append(n)
        for p in {d / f["name"].split("/snapshots/")[0] / "refs/main" for f in m["files"] if "/snapshots/" in f["name"]}: p.unlink(missing_ok=True)
    for p in sorted((x for x in d.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)) + [d]:
        if p.is_dir() and not any(p.iterdir()): p.rmdir()
    return dict(ok=True, id=key, removed=gone, folder=str(d))
