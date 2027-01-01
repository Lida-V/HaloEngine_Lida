# Copyright (c) 2026 Lida
"""部品の版がエンジンと合わないモデルを、専用の環境（別の Python）で動かすための用意。登録は models.json の "env"。

環境のフォルダの中：.venv（専用の Python）・source（公式のコード）・models と hf-cache/hub（重み）。同じ並びのフォルダなら、前からある物へつなぐだけでも使える（store.link）。"""
import hashlib, io, os, re, shutil, subprocess, sys, urllib.request, zipfile
from pathlib import Path


def python(root): return Path(root) / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
def gpu(): return shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


def token():
    """Hugging Face の、このPCの本人のログイン（公式の置き場所）。無ければ None。値は表示も記録もしない"""
    if t := os.environ.get("HF_TOKEN"): return t.strip()
    p = Path(os.environ.get("HF_TOKEN_PATH") or Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser() / "token"); return p.read_text("utf8").strip() or None if p.is_file() else None


class Guard(urllib.request.HTTPRedirectHandler):
    """別のサーバーへ回されるとき、ログインの情報を渡さない"""
    def redirect_request(s, req, *a):
        q = super().redirect_request(req, *a)
        if q is not None and q.host != req.host:
            for h in ("Authorization", "authorization"): q.headers.pop(h, None); q.unredirected_hdrs.pop(h, None)
        return q


def ask(repo):
    """本人の承認が要る物が取れないときの案内"""
    return f"""{repo} は、本人が配布元で利用の承認を受けてから取得します。
 1. https://huggingface.co/{repo} を開き、ログインして利用条件に同意する（承認まで時間がかかることがあります）
 2. python -m pip install -U huggingface_hub のあと、hf auth login で本人がログインする（読み取り用の鍵で足ります）
 3. 同じ命令をもう一度回す（取れている分は取り直しません）"""


def tree(names, read):
    """コードのまとまりの照合値"""
    h = hashlib.sha256()
    for n in sorted(names): h.update(f"{n}\n{hashlib.sha256(read(n)).hexdigest()}\n".encode())
    return h.hexdigest()


def wanted(q, n): return n.startswith("kimodo/") and not n.endswith("/") and not re.search(q["skip"], n) or n in ("LICENSE", "ATTRIBUTIONS.MD")


def source_ok(q, root):
    d = Path(root) / "source"; L = [p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts] if d.is_dir() else []; return len(L) == q["keep"] and tree(L, lambda n: (d / n).read_bytes()) == q["sha256"]


def source(q, root, say):
    """公式のコードを、決めた版のまま置く。要る所だけを取り出し、照合してから置く"""
    if source_ok(q, root): return
    say("  公式のコードを取っています")
    with urllib.request.urlopen(urllib.request.Request(q["url"], headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r: z = zipfile.ZipFile(io.BytesIO(r.read()))
    top = q["top"] + "/"; L = {n[len(top):]: n for n in z.namelist() if n.startswith(top) and wanted(q, n[len(top):])}
    if len(L) != q["keep"] or tree(L, lambda n: z.read(L[n])) != q["sha256"]: raise RuntimeError("公式のコードの中身が登録と違うので、置きませんでした")
    d = Path(root) / "source"; t = Path(root) / "source.tmp"
    for x in (t, d):
        if x.is_dir(): shutil.rmtree(x)
    for n, m in L.items(): f = t / n; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(z.read(m))
    t.replace(d)


def has(root, packages):
    """専用の Python に、決めた版の部品がそろっているか"""
    p = python(root)
    if not p.is_file(): return False
    c = "import importlib.metadata as m,sys\nfor a in sys.argv[1:]:\n n,_,v=a.partition('==')\n g=m.version(n)\n assert not v or g.split('+')[0]==v,(n,g)"; return subprocess.run([str(p), "-I", "-c", c, *packages], capture_output=True).returncode == 0


def commands(q, root, uv, cuda):
    """環境を作る命令の並び"""
    p = str(python(root)); torch = [x for x in q["packages"] if x.startswith("torch==")]; rest = [x for x in q["packages"] if x not in torch]; a, b = q["python"][:2], q["python"][2:]; here = a <= list(sys.version_info[:2]) <= b
    if not uv and not here: raise RuntimeError(f"専用の環境には Python {a[0]}.{a[1]}〜{b[0]}.{b[1]} が要ります。その版の Python か uv（https://docs.astral.sh/uv/）を入れてください")
    pip = [uv, "pip", "install", "--python", p] if uv else [p, "-m", "pip", "install", "--disable-pip-version-check"]; make = [uv, "venv", "--python", "3.12", str(Path(root) / ".venv")] if uv else [sys.executable, "-m", "venv", str(Path(root) / ".venv")]
    return make, [pip + torch + (["--index-url", q["cuda"]] if cuda else []), pip + rest]


def build(q, root, say):
    """専用の Python を作り、部品を入れる"""
    if has(root, q["packages"]): return
    make, puts = commands(q, root, shutil.which("uv"), gpu())
    for c, t in ([] if python(root).is_file() else [(make, "専用の Python を作っています")]) + list(zip(puts, ("PyTorch を入れています（約3GB）", "ほかの部品を入れています"))):
        say("  " + t)
        if subprocess.run(c, stdout=sys.stderr).returncode: raise RuntimeError(f"{t.split('を')[0]}を用意できませんでした。上の記録を見て、同じ命令をもう一度回してください")
    if not has(root, q["packages"]): raise RuntimeError("入れた部品の版が、決めた版と合いません")
