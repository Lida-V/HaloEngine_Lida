# Copyright (c) 2026 Lida
"""確認図と、保存すると変わる確認画面。
python -m halo.strand.view 髪.json              画面を開く（http://127.0.0.1:8791）
python -m halo.strand.view 髪.json --out 図.png  1 枚だけ描く"""
import argparse, io, json, threading, time, traceback
from pathlib import Path
import numpy as np
from ..core.base import Base
from ..core.geom import *
from ..core.render import Renderer, orbit, perspective
from .. import spec
from . import check
from .build import build, to_part
from .head import Head
from .wire import curve, load, normalize
VIEWS = {"正面": (0, 0), "斜め45": (45, 0), "真横": (90, 0), "俯瞰": (20, 45)}


def tubes(name, A, B, r, color):
    """線分を細い三角柱にする（網目・ワイヤーを見せるだけの物）"""
    d = unit(B - A); u = unit(np.cross(d, np.where(np.abs(d[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]))); w = np.cross(d, u); k = len(A); V = np.concatenate([p + r * (np.cos(a) * u + np.sin(a) * w) for p in (A, B) for a in (0, 2.0944, 4.1888)]).reshape(6, k, 3).transpose(1, 0, 2).reshape(-1, 3); f = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]); return Part(name, V, (f[None] + 6 * np.arange(k)[:, None, None]).reshape(-1, 3), [Material(name, color, "flat", ink=0, shadow=False)], W={"Head": np.ones(len(V))})


class Viewer:
    def __init__(s, base=None, size=(520, 520)):
        s.b = base or Base(); s.head = Head.of(s.b); s.R = None; s.size = size; s.parts = []
        for p in s.b.parts.values():                                # 見るだけの仮の材質
            if not p.name.startswith(("Face", "Brow", "L1", "L2", "L3", "L4", "Lash", "Orbit", "Tongue")): continue
            for m in p.mats:
                n = m.name; flat = {"Iris": (1, 1, 1), "Sclera": (.93, .90, .93), "Glint": (1, 1, 1), "Lash": (.03, .015, .02), "Brow": (.15, .07, .07)}; k = next((x for x in flat if n.startswith(x)), None)
                if k: m.role, m.color, m.vcol, m.ink, m.shadow = "flat", flat[k], False, 0., False
                if k == "Iris": m.iris = (lin("#4a78c8"), lin("#a9dcf5"))
                if n.startswith("Cornea") or n == "LidShade": m.role, m.color, m.alpha, m.ink, m.shadow = "flat", (1, 1, 1) if n[0] == "C" else (.1, .06, .16), .02 if n[0] == "C" else .3, 0., False
                if not k and m.role == "skin": m.sphere = .88
                if n.startswith(("Teeth", "Oral", "Socket", "Orbit", "LidShade", "Face.Orbit")): m.ink = 0.
            s.parts.append(p)
        s.cap = s._cap()
    def _cap(s):
        """前髪だけを見るための仮の下地（後ろ髪の代わり）。房には含めない"""
        az = np.linspace(-np.pi, np.pi, 72, endpoint=False); a = np.abs(np.degrees(az)); hl = np.radians(np.interp(a, [0, 40, 62, 78, 100, 130, 180], [42, 38, 24, 0, -6, -34, -42])); E = [s.head.on(az, np.radians(89.5) * (1 - f) + hl * f, .003 - .006 * (f > .99)) for f in np.linspace(0, 1, 20)]; V = np.r_[np.concatenate(E), s.head.on(0., np.pi / 2, .003)[None]]; j = np.arange(72); F = np.r_[tris(grid_faces(20, 72))[0], np.stack([0 * j + 1440, (j + 1) % 72, j], 1)]; return Part("仮の下地", V, F, [Material("仮の下地", tuple(lin("#66516a")), "hair", sphere=.6, ink=.5)], W={"Head": np.ones(len(V))})
    def frame(s, parts, mode="toon", views=VIEWS, dist=.86, cap=True, size=None, down=.0, fov=22, sky=None):
        if s.R is None: s.R = Renderer()
        R = s.R; R.clear(); size = size or s.size; root = np.eye(4); k = 1.58 / s.b.height; root[:3, :3] = k * np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]]); L = spec.normalize({"look": {"preset": "toon" if mode == "toon" else "clay"}, "world": {"sky": {"clouds": 0}}}); air = {**L["world"]["sky"], **(sky or {})}
        for p in s.parts + ([s.cap] if cap else []) + parts: R.add(p, s.b.rig.i)
        D, P = s.b.rig.fk({}, np.zeros((1, 3))); R.bones(s.b.rig.matrices(D, P, 0, root)); hc = root[:3, :3] @ s.b.landmarks["head_center"]; out = []
        for y, p in views.values(): _, v = orbit(hc + [0, 0, .03 - down], y, p, dist); out.append(R.frame(v, perspective(fov, size[0] / size[1]), air, L["look"], size, head=hc))
        return np.concatenate(out, 1)
    def mesh(s, st):
        A, B = [], []
        for q in st.locks: e = np.unique(np.sort(np.r_[q.F[:, [0, 1]], q.F[:, [1, 2]], q.F[:, [2, 3]], q.F[:, [3, 0]]], 1), axis=0); A.append(q.V[e[:, 0]]); B.append(q.V[e[:, 1]])
        return tubes("網目", np.concatenate(A), np.concatenate(B), .00012, (.02, .03, .10))
    def wires(s, st):
        A, B = [], []
        for w in st.doc["wires"]: p = curve(w["points"], w["radius"], 40)[0]; A.append(p[:-1]); B.append(p[1:]); c = w["points"]; A.append(c - [0, 0, .0012]); B.append(c + [0, 0, .0012])
        return tubes("ワイヤー", np.concatenate(A), np.concatenate(B), .0006, (.9, .12, .05))
    def sheet(s, st, **k): p = to_part(st); return np.concatenate([s.frame([p], "toon", **k), s.frame([p], "clay", **k), s.frame([p, s.mesh(st)], "clay", **k)], 0)


PAGE = """<!doctype html><html lang="ja"><meta charset="utf-8"><title>髪の房の確認 ｜ LidaHaloEngine</title><style>*{box-sizing:border-box}body{margin:0;background:#0F1115;color:#EDF0F5;font:13.5px/1.55 "Yu Gothic UI","Hiragino Sans",system-ui,sans-serif}.bar{display:flex;align-items:center;gap:10px;padding:9px 14px;background:linear-gradient(180deg,#1B1F29 0%,#161920 100%);border-bottom:1px solid #2A2F3B;position:relative}.bar::after{content:"";position:absolute;left:0;bottom:-1px;width:180px;height:1px;background:linear-gradient(90deg,#E2B86B,#8FB8F8,transparent)}.brand{display:inline-flex;align-items:center;gap:7px;font-weight:700;letter-spacing:.12em;color:#E2B86B;font-size:12px;white-space:nowrap}#s{flex:1;padding:3px 10px;white-space:pre-wrap;font-family:"Cascadia Mono",Consolas,monospace;font-size:12.5px;color:#C6DCFF;border-left:2px solid #E2B86B;background:#090A0D}#s.bad{background:#5A1E24;color:#EDF0F5;border-left-color:#E06464}.frame{padding:12px}img{width:100%%;display:block;border:1px solid #2A2F3B;background:#090A0D}</style><div class="bar"><span class="brand"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="12" cy="12" r="9.5" stroke="#E2B86B" stroke-width="1.35"/><circle cx="12" cy="12" r="6.2" stroke="#8F7035" stroke-width="0.9" stroke-dasharray="2.2 1.8"/><path d="M12 7.2L13.1 10.9L16.8 12L13.1 13.1L12 16.8L10.9 13.1L7.2 12L10.9 10.9Z" fill="#B8D0F5"/><circle cx="12" cy="12" r="1.25" fill="#EDF0F5"/></svg>STRAND</span><div id=s>読み込み中</div></div><div class="frame"><img id=i></div><script>let v=-1;setInterval(async()=>{try{let r=await(await fetch('/state')).json();if(r.v!=v){v=r.v;i.src='/image?'+v;s.textContent=r.text;s.className=r.ok?'':'bad'}}catch(e){s.textContent='確認の道具が止まっています';s.className='bad'}},300)</script></html>"""


def serve(path, port, V):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from PIL import Image
    now = dict(v=0, text="作っています", ok=True, png=b""); lock = threading.Lock()
    class H(BaseHTTPRequestHandler):
        def log_message(s, *a): pass
        def do_GET(s):
            with lock: n = dict(now)
            kind, body = ("application/json", json.dumps({k: n[k] for k in ("v", "text", "ok")}).encode()) if s.path == "/state" else ("image/png", n["png"]) if s.path.startswith("/image") else ("text/html; charset=utf-8", PAGE.replace("%%", "%").encode()); s.send_response(200); s.send_header("Content-Type", kind); s.send_header("Cache-Control", "no-store"); s.send_header("Content-Length", str(len(body))); s.end_headers(); s.wfile.write(body)
    ThreadingHTTPServer.allow_reuse_address = False; sv = ThreadingHTTPServer(("127.0.0.1", port), H); threading.Thread(target=sv.serve_forever, daemon=True).start(); print(f"http://127.0.0.1:{port}  保存すると変わります。Ctrl+C で終わり", flush=True); last = None
    while True:                                                     # 描画はこの流れだけで行う
        try: m = path.stat().st_mtime_ns
        except OSError: time.sleep(.2); continue
        if m == last: time.sleep(.12); continue
        last = m
        try:
            t = time.perf_counter(); st = build(load(path), V.head); p = to_part(st); t1 = time.perf_counter() - t; r = check.report(st, V.head); a = np.concatenate([V.frame([p], "toon"), V.frame([p, V.wires(st)], "clay")], 0); f = io.BytesIO(); Image.fromarray(a).save(f, "PNG", compress_level=1); bad = [k for k, x in r.items() if not check.ok({k: x})]; text = f"{path.name}　房 {len(st.locks)}（大 {len(st.of('large'))}・中 {len(st.of('mid'))}・小 {len(st.of('small'))}）　作り直し {t1 * 1000:.0f} ms　表示まで {(time.perf_counter() - t) * 1000:.0f} ms　" + ("検査に合格" if not bad else "不合格：" + "、".join(bad))
            with lock: now.update(v=now["v"] + 1, text=text, ok=not bad, png=f.getvalue())
        except Exception as e:                                      # 書きかけでも前の図を残す
            if not isinstance(e, ValueError): traceback.print_exc()
            with lock: now.update(v=now["v"] + 1, text=f"読めません（前の図のまま）：{e}", ok=False)
        print(now["text"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("json", type=Path); a.add_argument("--out", type=Path); a.add_argument("--port", type=int, default=8791); a.add_argument("--no-cap", action="store_true"); q = a.parse_args(); V = Viewer()
    if q.out:
        from PIL import Image
        st = build(load(q.json), V.head); Image.fromarray(V.sheet(st, cap=not q.no_cap)).save(q.out); print(json.dumps(check.report(st, V.head), ensure_ascii=False, indent=0))
    else: serve(q.json, q.port, V)
