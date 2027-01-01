# Copyright (c) 2026 Lida
"""見た目の確認をユーザーに頼む：エージェントのアプリの中のブラウザで、3Dを回して印とひとことを付け、返事を送ってもらう。

    python -m halo notes projects/lida --ask "この形で確定してよいですか？" --choices これでOK 依頼を送る
    python -m halo notes projects/lida --ask 依頼.json
依頼.json：{"question": "…", "choices": ["これでOK", "依頼を送る"],
  "spots": [{"name": "後ろ", "yaw": 180, "pitch": 4, "high": 82, "wide": 40, "pose": "立ち", "look": "clay", "hide": ["スカート"]}],
  "toggles": {"スカート": ["段", "フリル"]}}
  spots：見てほしい所のボタン。yaw 0 が正面・180 が後ろ、high は中心の高さ cm（on に骨の名前でもよい）、wide は写す高さ cm。最初の 1 つで開く
  toggles：画面で隠せる部品の組。{組の名前: [部品の名前に含まれる言葉, …]}

画面では、気になる所を押すと番号つきの印が付き、その横の欄にひとことを書いて決定する。線・囲み・理想の線は、3Dの左から選んで1回描く。
1行目に画面の URL を書き出し、返事が来るまで待つ。裏で動かし、URL をアプリの中のブラウザで開く。返事が来ると、返事・ひとこと・付けた印を JSON で返して終わる。
描画は1つのスレッドだけで行う（GPU の決まり）。通信は 127.0.0.1 だけで、URL の合言葉が無い相手は断る"""
import base64, gc, hmac, io, json, os, queue, re, secrets, sys, threading, time
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import notes as N
from .core.geom import ROOT

DESK = ROOT / "work/notes_ask"
CHOICES = ["これでOK", "依頼を送る"]
REST = 600.      # 秒。触られなければ人物をメモリから降ろす（次に触ると読み直す）
KEYS = {"question", "choices", "spots", "toggles"}
SPOT = {"name", "yaw", "pitch", "high", "on", "wide", "pose", "face", "look", "hide"}
FREE = "画面の返事は、形についての返事としてだけ使う。コミット・公開・削除の許可は、会話で聞く"


def request(ask, choices=None):
    """命令の文字か JSON → 依頼"""
    p = Path(str(ask)); q = json.loads(p.read_text("utf8")) if str(ask).lower().endswith(".json") else {"question": str(ask)}
    if not isinstance(q, dict) or set(q) - KEYS: raise ValueError(f"依頼に使える項目は {'・'.join(sorted(KEYS))} です")
    if not str(q.get("question", "")).strip(): raise ValueError("question（聞きたいこと）を書いてください")
    q["choices"] = list(choices or q.get("choices") or CHOICES); q.setdefault("spots", []); q.setdefault("toggles", {})
    if not 1 <= len(q["choices"]) <= 4 or any(not isinstance(c, str) or not c.strip() for c in q["choices"]) or len(set(q["choices"])) < len(q["choices"]): raise ValueError("choices は、違う言葉を 1〜4 個書いてください")
    for s in q["spots"]:
        if not isinstance(s, dict) or not s.get("name") or set(s) - SPOT: raise ValueError(f"spots は name を付け、{'・'.join(sorted(SPOT))} だけで書いてください")
        if s.get("look", "toon") not in ("toon", "clay", "luster"): raise ValueError("spots.look は toon（色つき）・clay（無地）・luster（つや）です")
        if not 2 <= float(s.get("wide", 180)) <= 400: raise ValueError("spots.wide（写す高さ）は 2〜400 cm で書いてください")
    if any(not isinstance(v, list) or not v for v in q["toggles"].values()): raise ValueError('toggles は {"組の名前": ["部品の名前に含まれる言葉"]} で書いてください')
    return q


def near(marks, scale=1., sets={}):
    """印の場所を、短い言葉で → 「ひざ・本人の左・前」。骨や部品の細かい名前は、頼んだ側へ返す told にだけ入れる"""
    L = [a for m in marks for a in m.get("inside") or m.get("at", ())]
    if not L: return "描いた線"
    W = {}
    for a in L:
        for k, v in a["bones"].items():
            if k := N.BONES.get(k.split(".")[0].rstrip("0123456789").removesuffix("Twist")): W[k] = W.get(k, 0) + v
    if not W: C = [g for g, names in sets.items() for a in L if a["part"] in names]; W = {g: C.count(g) for g in C}      # スカートのように体の骨の名前が無い所は、部品の組の名前で
    side, face, tall = N.where(L, scale).split("｜")[0].split("・")[:3]; return "・".join([max(W, key=W.get) if W else tall, side] + [face] * (face in ("前", "後ろ")))


def revision(note):
    return sha256(json.dumps(note, ensure_ascii=False, sort_keys=True).encode("utf8")).hexdigest()


class Changed(ValueError):
    """ブラウザが表示した指摘が別の画面で変わった。"""


class Desk:
    """1回の確認。人物・視点・付けた印を持ち、画面からの頼みを1つずつこなす"""
    def __init__(s, folder, ask):
        s.listed = {}
        s.folder, s.ask, s.scene, s.mine, s.judged, s.answer, s.touched, s.spotted = N.folder_of(folder), ask, None, [], {}, None, time.time(), {}

    # 人物

    def open(s):
        if s.scene is None:
            s.scene = N.Scene(s.folder); s.scene.look_name = s.scene.usual
            for n, w in s.ask["toggles"].items(): s.scene.group(n, w)
            for q in s.ask["spots"]:
                if q.get("pose", "立ち") not in s.scene.poses: raise ValueError(f"姿勢 {q['pose']} がありません（{'・'.join(s.scene.poses)}）")
                if q.get("on") and q["on"] not in s.scene.base.rig.i: raise ValueError(f"骨 {q['on']} がありません")
                for h in q.get("hide", ()):
                    if h not in s.scene.sets: raise ValueError(f"hide の {h} がありません（{'・'.join(s.scene.sets)}）。toggles に組を書いてください")
            s.spot(dict(index=0)) if s.ask["spots"] else s.scene.warm()
        return s.scene

    def rest(s):
        """しばらく触られていない人物を降ろす。視点は覚えておく"""
        if s.scene is not None: s.view = s.scene.view(); s.scene.R and s.scene.R.clear(); s.scene = None; gc.collect()

    def wake(s):
        first = s.scene is None; q = s.open(); v = getattr(s, "view", None)
        if first and v: q.go(v); s.view = None
        return q

    # 画面からの頼み

    def begin(s, a):
        q = s.wake(); return dict(project=s.folder.name, question=s.ask["question"], choices=s.ask["choices"], spots=[x["name"] for x in s.ask["spots"]], poses=list(q.poses), faces=list(N.FACES), groups=[g for g, L in q.sets.items() if L], built=q.built, old=q.old()[:4], view=q.view(), notes=s.notes())

    def notes(s):
        rows = []
        for n in sorted(N.read(s.folder), key=lambda n: (n["number"] not in s.mine, n.get("source") == "auto", -n.get("score", 0), n["number"])):
            mine = n["number"] in s.mine
            if not mine and n["status"] in N.DONE:
                continue
            row = dict(number=n["number"], revision=revision(n), status=n["status"], text=n["text"],
                       want=n.get("want", ""), say=n.get("say", ""), auto=n.get("source") == "auto", mine=mine)
            if mine:
                row.update(marks=n["marks"], view=n["view"],
                           place=near(n["marks"], n.get("scale", 1.), s.scene.sets if s.scene else {}))
            rows.append(row)
        s.listed = {r["number"]: r["revision"] for r in rows}
        return rows

    def note(s, number):
        if type(number) is not int or number < 1:
            raise ValueError("指摘番号が正しくありません")
        n = next((n for n in N.read(s.folder) if n["number"] == number), None)
        if n is None: raise Changed(f"#{number} がありません")
        return n

    def displayed(s, a):
        n = s.note(a["number"])
        # 旧画面では最後に一覧へ返した版、新画面ではタブごとに開いた版と比較する。
        if a.get("revision", s.listed.get(n["number"])) != revision(n):
            raise Changed(f"#{n['number']} は別の画面で変更されました")
        return n

    def draw(s, a):
        """視点を動かして描く → 絵と、印の画面の上の場所"""
        from PIL import Image
        q = s.wake(); w, h = (int(np.clip(int(v), 40, 2400)) // 2 * 2 for v in a["size"]); q.size = (w, h); m = a.get("move") or {}
        if m.get("turn"): dx, dy = map(float, m["turn"]); q.yaw = (q.yaw - dx * .4 + 180) % 360 - 180; q.pitch = float(np.clip(q.pitch + dy * .3, -45, 85))
        if m.get("pan"): dx, dy = map(float, m["pan"]); q.target = q.target + q.matrices()[1][:2, :3].T @ np.array([-dx, dy]) * q.dist * 2 * np.tan(np.radians(N.FOV / 2)) / h
        if m.get("zoom"): at = tuple(map(float, m.get("at") or (w / 2, h / 2))); u = np.array(q.free(at)); q.dist = float(np.clip(q.dist * .88 ** float(np.clip(m["zoom"], -20, 20)), .2, 14)); q.target = q.target + u - np.array(q.free(at))
        fine, ready = bool(a.get("fine")), q.ready(); b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(q.draw((w, h), 2 if fine else 1)[..., :3])).save(b, "JPEG", quality=92 if fine else 80); return dict(image="data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode(), marks=[s.flat(q, k, fine and ready) for k in a.get("marks") or ()], later=bool(fine and not ready and a.get("marks")), view=q.view())

    def flat(s, q, m, fine):
        """1つの印の、画面の上の場所。hidden は体の向こう側か（回している間は調べず None）"""
        k = json.dumps(m, sort_keys=True), q.now_key(); W = s.spotted.get(k)
        if W is None:      # 印の場所は、回しても変わらない。点ごとの読み取りを毎コマくり返さない
            if len(s.spotted) > 300: s.spotted.clear()
            W = s.spotted[k] = q.points(m)
        if not len(W): return dict(kind=m["kind"], at=[], hidden=True)
        U, front = q.project(W); return dict(kind=m["kind"], at=[[round(float(x), 1), round(float(y), 1)] for (x, y), f in zip(U, front) if f], hidden=False if m["kind"] == "ideal" else not bool(q.seen(W).any()) if fine else None)

    def choose(s, a):
        q = s.wake()
        if a.get("pose") in q.poses: q.pose_name = a["pose"]
        if a.get("face") in N.FACES: q.face = a["face"]
        if a.get("look") in ("toon", "clay", "luster"): q.look_name = a["look"]
        if a.get("group") in q.sets: (q.hidden.discard if a.get("on") else q.hidden.add)(a["group"])
        if a.get("yaw") is not None: q.yaw, q.pitch = float(a["yaw"]), 4.
        q.warm(); return dict(view=q.view())

    def spot(s, a):
        """見てほしい所へ視点を合わせる"""
        q, x = s.scene, s.ask["spots"][int(a["index"])]; q.pose_name, q.face, q.look_name, q.hidden = x.get("pose", "立ち"), x.get("face", "なし"), x.get("look", q.usual), set(x.get("hide", ())); q.yaw, q.pitch, q.dist = float(x.get("yaw", 0)), float(x.get("pitch", 4)), float(x.get("wide", 180)) / 200 / np.tan(np.radians(N.FOV / 2)); r = q.base.rig
        if x.get("on"): i = r.i[x["on"]]; D, P = q.poses[q.pose_name]; c = P[i, 0] + D[i, 0] @ (r.T[i] - r.H[i]) / 2      # 今の姿勢の、骨の真ん中
        else: c = np.array([0., 0., float(x["high"]) / 100 / q.scale if "high" in x else .84])
        q.target = (q.root @ np.r_[c, 1.])[:3]; q.warm(); return dict(view=q.view())

    def mark(s, a):
        """画面の点・線 → 印"""
        q = s.wake(); path = [tuple(map(float, p)) for p in a["path"]][:4000]; tool = a["tool"]
        if tool not in N.KINDS or not path: raise ValueError("印の種類が違います")
        if tool == "pin": h = q.hit(path[0]); m = dict(kind="pin", at=[h]) if h else None
        elif len(path) < 3: m = None
        else: m = q.stroke(tool, path, next((h["world"] for h in map(q.hit, path[::max(1, len(path) // 12)]) if h), None) if tool == "ideal" else None)
        return dict(mark=m, place=near([m], q.scale, q.sets), view=q.view(), say="理想の線を付けました" if tool == "ideal" else N.where(m.get("inside") or m["at"], q.scale)) if m else dict(mark=None, say={"pin": "体や服の上を押すと、印が付きます", "area": "体や服に掛かるように囲んでください"}.get(tool, "線が短すぎるか、体や服に掛かっていません"))

    def save(s, a):
        q = s.wake(); t, w, M = str(a.get("text", "")).strip()[:4000], str(a.get("want", "")).strip()[:4000], a.get("marks") or []
        if not M and not t: raise ValueError("印を付けるか、ひとことを書いてください")
        if any(m.get("kind") not in N.KINDS for m in M): raise ValueError("印の種類が違います")
        number = a.get("number")
        original = s.displayed(a) if number is not None else None
        if original and original.get("source") == "auto": raise ValueError("自動の印は書き換えられません。新しい印を付けてください")
        was, v = q.view(), a.get("view")      # 残す絵と視点は、印を付けた時のもの。書いている間に回しても変わらない
        try:
            if isinstance(v, dict): q.go({k: v.get(k, was[k]) for k in was})
            n = N.keep(q, number, t, w, M, expected=original,
                       **({} if number is not None else {"ask": s.ask["question"]}))
        finally: q.go(was)
        if n["number"] not in s.mine: s.mine.append(n["number"])
        return dict(number=n["number"], revision=revision(n), notes=s.notes())

    def show(s, a):
        q, n = s.wake(), s.note(a["number"])
        q.go(n["view"]); q.warm()
        s.listed[n["number"]] = revision(n)
        note = {k: n.get(k, "") for k in ("number", "status", "text", "want", "say", "marks")}
        note.update(revision=s.listed[n["number"]], view=n["view"])
        return dict(note=note, view=q.view())

    def judge(s, a):
        """直したという印に、OK か まだ を付ける"""
        if a["status"] not in ("OK", "まだ"): raise ValueError("OK か まだ を選んでください")
        n = s.displayed(a)
        N.change(s.folder, n["number"], status=a["status"], expected=n)
        s.judged[n["number"]] = a["status"]
        return dict(notes=s.notes())

    def drop(s, a):
        if a["number"] not in s.mine: raise ValueError("この画面で付けた印だけを消せます")
        N.remove(s.folder, a["number"], expected=s.displayed(a))
        s.mine.remove(a["number"])
        return dict(notes=s.notes())

    def reply(s, a):
        if a["choice"] not in s.ask["choices"]: raise ValueError("返事を選んでください")
        # 保存が終わってから送信済みにする。失敗時は同じ画面で再試行できる。
        s.answer = s.record(s.report(a["choice"], str(a.get("text", "")).strip()[:4000]))
        return dict(done=True)

    def record(s, out):
        from .graphics import save_json
        DESK.mkdir(parents=True, exist_ok=True)
        path = DESK / f"返事_{s.folder.name}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{secrets.token_hex(4)}.json"
        save_json(path, out, None, indent=1)
        return dict(out, 記録=str(path))

    def report(s, choice, text, why=None):
        L = {n["number"]: n for n in N.read(s.folder)}; out = dict(作品=s.folder.name, 質問=s.ask["question"], 返事=choice, ひとこと=text, 今回の印=[dict(N.told(L[k]), 画面の番号=i) for i, k in enumerate((k for k in s.mine if k in L), 1)], 印の判定=[dict(番号=k, 状態=v) for k, v in s.judged.items()], 決まり=FREE)
        if why: out["終わった理由"] = why
        return out


OPS = {"begin": Desk.begin, "draw": Desk.draw, "choose": Desk.choose, "spot": lambda s, a: (s.wake(), s.spot(a))[1], "mark": Desk.mark, "save": Desk.save, "show": Desk.show, "judge": Desk.judge, "drop": Desk.drop, "reply": Desk.reply}


def page():
    here = Path(__file__).parent; C = re.findall(r'^([A-Z_]+) = "(#[0-9A-Fa-f]{6})"', (here / "ui/theme.py").read_text("utf8"), re.M); css = ";".join(f"--{n.lower().replace('_', '-')}:{c}" for n, c in C)      # 色は制作画面と同じ表から。窓の部品（Tk）は要らない
    return (here / "notes_ask.html").read_text("utf8").replace("/*THEME*/", f":root{{{css}}}").encode("utf8")


def serve(desk, key, jobs):
    """通信だけを受け持つ。頼みは jobs に積み、描画のスレッドの返事を待つ"""
    html = page()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass

        def hosts(self): return [f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")]

        def out(self, code, data, mime="application/json; charset=utf-8"):
            data = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode("utf8"); self.send_response(code)
            for k, v in {"Content-Type": mime, "Content-Length": str(len(data)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin", "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'"}.items(): self.send_header(k, v)
            self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            from urllib.parse import parse_qs, urlsplit
            u = urlsplit(self.path); k = (parse_qs(u.query).get("k") or [""])[0]
            if self.headers.get("Host") not in self.hosts() or u.path != "/" or not hmac.compare_digest(k.encode(), key.encode()): return self.out(403, "この画面は、エージェントが出した URL から開いてください".encode("utf8"), "text/plain; charset=utf-8")
            self.out(200, html, "text/html; charset=utf-8")

        def do_POST(self):
            if self.headers.get("Host") not in self.hosts() or self.headers.get("Origin", "http://" + self.headers["Host"]) not in ["http://" + h for h in self.hosts()] or not hmac.compare_digest(self.headers.get("X-Halo-Key", "").encode(), key.encode()): self.close_connection = True; return self.out(403, {"error": "この画面からは操作できません"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4_000_000: raise ValueError("送る量が大きすぎます")
                a = json.loads(self.rfile.read(size).decode("utf8")); op = a.get("op")
                if op == "close": jobs.put(None); return self.out(200, {"done": True})
                if op == "poll": return self.out(200, {"done": desk.answer is not None})
                if op not in OPS: raise ValueError("知らない操作です")
            except (ValueError, UnicodeDecodeError, RecursionError, AttributeError) as e: self.close_connection = True; return self.out(400, {"error": str(e)[:300]})
            job = dict(op=op, a=a, done=threading.Event()); jobs.put(job)
            if not job["done"].wait(300): return self.out(503, {"error": "人物の準備に時間がかかっています。少し待って、もう一度押してください"})
            self.out(job.get("code", 200), job["out"])

    q = ThreadingHTTPServer(("127.0.0.1", 0), Handler); q.daemon_threads = True; threading.Thread(target=q.serve_forever, daemon=True).start(); return q


def run(folder, ask, choices=None, hours=12., show=False, say=print):
    """画面を出して、返事を待つ → 返事。say には、最初に画面の場所が1行で渡る"""
    d = Desk(folder, request(ask, choices)); jobs, key = queue.Queue(), secrets.token_urlsafe(24)
    if not N.snapshot_path(d.folder).is_file(): raise FileNotFoundError(f"人物がまだ組まれていません。先に: python -m halo notes {d.folder.name} --build")
    os.environ.setdefault("HALO_DEBUG_SHADER", "1")      # 絵は同じで、シェーダーが変わった直後でも1分ほどで開く
    d.open()      # 依頼の書き間違いは、URL を出す前にここで止まる
    web = serve(d, key, jobs); url = f"http://127.0.0.1:{web.server_port}/?k={key}"; DESK.mkdir(parents=True, exist_ok=True); card = DESK / f"{d.folder.name}_{os.getpid()}.json"; card.write_text(json.dumps(dict(pid=os.getpid(), port=web.server_port, key=key, project=d.folder.name, question=d.ask["question"], since=N.now()), ensure_ascii=False), "utf8")
    say(json.dumps(dict(画面=url, 開き方="この URL を、エージェントのアプリの中のブラウザで開く（Claude Code は Browser の preview_start に url、Codex は内蔵ブラウザ）。中のブラウザが無ければ --open を付ける", 待ち="この処理は、返事が来るまで終わらない。裏で動かしておく", 人物を組んだ時刻=d.scene.built, **({"注意": "組んだ後に作品が変わっています。古い形を見せないよう、取り下げて --build で組み直してから頼む：" + "・".join(old[:4])} if (old := d.scene.old()) else {}), 取り下げ=f"python -m halo notes {folder} --ask-close {os.getpid()}"), ensure_ascii=False), flush=True)
    if show: import webbrowser; webbrowser.open(url)
    end = time.time() + hours * 3600; used = time.time(); why = None
    try:
        d.draw(dict(size=[640, 480]))      # 描画の準備を、画面が開く前に済ませる
        while d.answer is None:
            try: job = jobs.get(timeout=5.)
            except queue.Empty:
                if time.time() > end: why = f"{hours:g} 時間、返事がありませんでした"; break
                if d.scene is not None and time.time() - used > REST: d.rest()
                continue
            if job is None: why = "エージェントが取り下げました"; break
            used = time.time()
            try: job["out"] = OPS[job["op"]](d, job["a"])
            except Changed as e: job["out"], job["code"] = {"error": str(e)}, 409
            except (ValueError, KeyError, TypeError, IndexError) as e: job["out"], job["code"] = {"error": str(e)[:400] or "操作できませんでした"}, 400
            except Exception as e: job["out"], job["code"] = {"error": f"エンジンの中で止まりました：{type(e).__name__} {str(e)[:300]}"}, 500; print(f"{job['op']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            job["done"].set()
        time.sleep(.6)      # 「送りました」が画面に届くのを待つ
    finally: web.shutdown(); web.server_close(); card.unlink(missing_ok=True)
    return d.answer or d.record(d.report(None, "", why))


def close(folder, pid=0):
    """出したままの確認を取り下げる（会話で返事をもらったとき）。pid が無ければ、開いているのが1つのときだけ"""
    from urllib.request import Request, urlopen
    name = N.folder_of(folder).name; L = [(p, json.loads(p.read_text("utf8"))) for p in DESK.glob(f"{name}_*.json") if p.stem.rpartition("_")[2].isdigit()] if DESK.is_dir() else []; L = [(p, q) for p, q in L if q.get("project") == name and (not pid or q["pid"] == pid)]
    if not L: raise ValueError("開いている確認はありません" if not pid else f"{pid} の確認はありません")
    if len(L) > 1: raise ValueError("開いている確認が複数あります。--ask-close に番号を書いてください：" + "、".join(f"{q['pid']}（{q['question'][:24]}）" for _, q in L))
    p, q = L[0]
    try:
        with urlopen(Request(f"http://127.0.0.1:{q['port']}/", json.dumps(dict(op="close")).encode(), {"X-Halo-Key": q["key"], "Content-Type": "application/json"}), timeout=5): pass
    except OSError: p.unlink(missing_ok=True); return dict(取り下げ=q["question"], 注意="画面はもう動いていませんでした")
    return dict(取り下げ=q["question"])
