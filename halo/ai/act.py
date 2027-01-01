# Copyright (c) 2026 Lida
"""英語の文章から動きを作り、素材にする（Kimodo）。できた物は assets/motions/acted/<名前>.json で、"motion": "<名前>" と書いて使う。
作るときだけ Kimodo が要る。できた素材は、入っていないPCでも同じ動きになる。素材なので halo join でほかの動きとつなげられる。

    python -m halo act 手順.json              候補を作り、一覧の図を出し、数のいちばん良い1つを素材にする
    python -m halo act 手順.json --pick 3     図を見て、seed 3 の候補に替える（作り直さない）

手順（JSON）：
  {"name": "T_手を振る", "title": "歩いてきて手を振る",
   "text": ["A young woman walks forward.", "She stops and waves with her right hand."],
   "seconds": [3, 2.5],
   "seeds": 4,
   "path": [[0, 0, 0], [3, 2.4, 0]],
   "poses": [{"at": 5.4, "clip": "P001", "time": 1.0, "place": [2.4, 0], "turn": 0}],
   "hands": [{"right": "relax"}, {"from": 3.2, "right": "open"}]}
  text      英語の文。1つか、順に行う文の並び。1文に大きな動き1つ。左右は守られないことがある
  seconds   文ごとの長さ 2〜10秒（合計60秒まで）。数1つなら全部同じ
  seeds     候補の数 1〜16 か、使う seed の並び。省くと4
  path      通る場所 [秒, 前, 左] か [秒, 前, 左, 向き（左回りが正の度）]。m は標準の体の大きさ。向きは、書くなら全部に書く
  poses     その時刻に、ある素材のある時刻と同じ姿勢を通る。place・turn は最初の場所と向きから見た値
  hands     手の形（relax・open・fist・grip・cat・peace・soft）。指の動きは作られない。途中で替えるなら、from（秒）を付けて並べる
  touch     手を顔に当てる動き [{"hand": "right", "at": "chin", "from": 秒, "to": 秒}]。使う人物のあごの位置へ、腕を解き直す
  steps     計算の回数。省くと100

文と動きが合っているかは、数では分からない。必ず一覧の図（work/act/<名前>/候補.png）を見て選ぶ。"""
import hashlib, json, os, re, subprocess, sys, threading
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
from ..move import clips
from ..body.hands import MOTION
from ..move.tools import CURL, runs, smooth
from . import bricks as K, join as J, store
RATE, DIR = 30, clips.ACTED; KEYS = {"name", "title", "text", "seconds", "seeds", "path", "poses", "hands", "touch", "steps", "pick"}; HANDS = {*CURL, *MOTION}
BODY = K.Soma(list(json.loads(Path(__file__).with_name("kimodo.json").read_text("utf8")).values()))


def work(name): return ROOT / "work/act" / name


def ratio(R): return BODY.leg / K.leg(R)      # 標準の体の m → Kimodo の体の m


def tidy(spec):
    """手順の検査。足りない所を補って返す"""
    if not isinstance(spec, dict): raise ValueError("手順は {…} の形で書いてください")
    if bad := set(spec) - KEYS: raise ValueError(f"{'・'.join(sorted(bad))} は使えません。使えるのは {'・'.join(sorted(KEYS))}")
    name = str(spec.get("name", ""))
    if not re.fullmatch(r"[\w\-]{1,60}", name): raise ValueError('"name" は文字・数字・_・- だけで書いてください（例 T_手を振る）')
    if name in clips.names() or (clips.JOINED / f"{name}.json").is_file(): raise ValueError(f"{name} は、もうある素材の名前です")
    T = [spec["text"]] if isinstance(spec.get("text"), str) else spec.get("text"); num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)
    if not isinstance(T, list) or not T or not all(isinstance(t, str) and t.strip() for t in T): raise ValueError('"text" に英語の文を書いてください')
    T = [" ".join(t.split()) for t in T]; T = [t if t.endswith(".") else t + "." for t in T]
    if not all(t.isascii() for t in T): raise ValueError('"text" は英語で書いてください。Kimodo は英語の文で学習しています')
    S = spec.get("seconds", 4); S = S if isinstance(S, list) else [S] * len(T)
    if len(S) != len(T) or not all(num(s) and 2 <= s <= 10 for s in S) or sum(S) > 60: raise ValueError(f'"seconds" は文の数（{len(T)}）と同じだけ、2〜10秒、合計60秒までで書いてください')
    F = [int(round(s * RATE)) for s in S]; n, end = sum(F), sum(F) / RATE; Q = spec.get("seeds", 4); Q = list(range(1, Q + 1)) if isinstance(Q, int) and not isinstance(Q, bool) and 1 <= Q <= 16 else Q
    if not isinstance(Q, list) or not 1 <= len(Q) <= 16 or not all(isinstance(q, int) and not isinstance(q, bool) and 0 <= q < 2 ** 31 for q in Q) or len(set(Q)) < len(Q): raise ValueError('"seeds" は候補の数 1〜16 か、重なりのない整数の並びです')
    P = spec.get("path") or []
    if P and (not all(isinstance(p, list) and len(p) in (3, 4) and all(map(num, p)) for p in P) or len({len(p) for p in P}) > 1): raise ValueError('"path" は [秒, 前, 左] か [秒, 前, 左, 向き] の並びで、形をそろえてください')
    if any(not 0 <= p[0] <= end for p in P) or any(b[0] - a[0] < .1 for a, b in zip(P, P[1:])): raise ValueError(f'"path" の秒は 0〜{end:.1f} で、0.1秒以上あけて順に書いてください')
    far = [np.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(P, P[1:])]
    if far and max(far) > 7: raise ValueError(f'"path" に毎秒 {max(far):.1f} m の所があります。毎秒7 m までにしてください')
    O = []
    for i, p in enumerate(spec.get("poses") or []):
        w = f"poses[{i}]"
        if not isinstance(p, dict) or set(p) - {"at", "clip", "time", "place", "turn"} or not {"at", "clip"} <= set(p): raise ValueError(f"{w} は at・clip と、time・place・turn で書いてください")
        m = clips.load(p["clip"]); t = p.get("time", 0); a = p.get("place", [0, 0])
        if not num(p["at"]) or not 0 <= p["at"] <= end: raise ValueError(f"{w}.at は 0〜{end:.1f} 秒")
        if not num(t) or not 0 <= t < m["frames"] / m["fps"]: raise ValueError(f"{w}.time は {p['clip']} の長さ {m['frames'] / m['fps']:.2f} 秒より前にしてください")
        if not isinstance(a, list) or len(a) != 2 or not all(map(num, a)) or not num(p.get("turn", 0)): raise ValueError(f"{w}.place は [前, 左] m、turn は度の数です")
        O.append(dict(at=min(int(round(p["at"] * RATE)), n - 1), m=m, k=min(int(round(t * m["fps"])), m["frames"] - 1), place=a, turn=float(p.get("turn", 0)), id=p["clip"]))
    if len({o["at"] for o in O}) < len(O): raise ValueError('"poses" の at が重なっています')
    H = spec.get("hands") or {}; H = H if isinstance(H, list) else [H]
    if not H or not all(isinstance(h, dict) and not set(h) - {"left", "right", "from"} and not {h.get("left", "relax"), h.get("right", "relax")} - HANDS and num(h.get("from", 0)) and 0 <= h.get("from", 0) < end for h in H) or any(b.get("from", 0) <= a.get("from", 0) for a, b in zip(H, H[1:])): raise ValueError(f'"hands" は left・right に {"・".join(sorted(HANDS))} のどれかを書いてください。並べるときは from（秒、0〜{end:.1f}）を順に書きます')
    C = spec.get("touch") or []
    if not isinstance(C, list) or not all(isinstance(c, dict) and set(c) == {"hand", "at", "from", "to"} and c["hand"] in ("left", "right") and c["at"] == "chin" and num(c["from"]) and num(c["to"]) and 0 <= c["from"] < c["to"] <= end for c in C): raise ValueError(f'"touch" は [{{"hand": "right", "at": "chin", "from": 秒, "to": 秒}}] の形で、0〜{end:.1f} 秒の間に書いてください')
    st = spec.get("steps", 100)
    if not isinstance(st, int) or isinstance(st, bool) or not 10 <= st <= 500: raise ValueError('"steps" は 10〜500')
    return dict(name=name, title=spec.get("title") or name, texts=T, frames=F, seeds=Q, steps=st, path=P, poses=O, hands=H, touch=C, pick=spec.get("pick"))


def placed(o, R):
    """poses の1つ → 決めた場所と向きに置いた、1コマの Pose"""
    p = J.read(o["m"], R)[slice(o["k"], o["k"] + 1)]; return J.move(p, np.radians(o["turn"]) - J.facing(p, 0), J.points(p, R)["hips"][0] * [1, 0, 1], np.array([o["place"][1], 0, o["place"][0]], float), R)


def held(s, R):
    """通る場所と姿勢 → Kimodo の指定"""
    from scipy.spatial.transform import Rotation
    k, n, C = ratio(R), sum(s["frames"]), []
    if s["path"]:
        p = np.asarray(s["path"], float); c = dict(type="root2d", frame_indices=np.minimum(np.round(p[:, 0] * RATE).astype(int), n - 1).tolist(), smooth_root_2d=(p[:, [2, 1]] * k).tolist())
        if p.shape[1] == 4: a = np.radians(p[:, 3]); c["global_root_heading"] = np.c_[np.cos(a), np.sin(a)].tolist()
        C.append(c)
    for o in sorted(s["poses"], key=lambda o: o["at"]):
        P, G = BODY.to(placed(o, R), R); L = np.stack([np.swapaxes(G[:, q], -1, -2) @ G[:, i] if q >= 0 else G[:, i] for i, q in enumerate(K.PARENT)], 1)
        C.append(dict(type="fullbody", frame_indices=[o["at"]], local_joints_rot=Rotation.from_matrix(L[0]).as_rotvec()[None].tolist(), root_positions=P[:, 0].tolist(), smooth_root_2d=P[:, 0, [0, 2]].tolist()))
    return C


def generate(s, R, say):
    """候補を作る。同じ指定で作った物があれば使う。戻り値 ({seed: npz}, 時間など)"""
    d = work(s["name"]); d.mkdir(parents=True, exist_ok=True); job = dict(texts=s["texts"], frames=s["frames"], steps=s["steps"], constraints=held(s, R)); tag = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]; mark = d / "指定.txt"
    if not mark.is_file() or mark.read_text("utf8") != tag:
        for f in (d / "候補").glob("*.npz"): f.unlink()
        mark.write_text(tag, "utf8")
    out = d / "候補"; todo = [q for q in s["seeds"] if not (out / f"{q}.npz").is_file()]; info = {}
    if todo: info = run_job(job | dict(seeds=todo, out=str(out)), d / "仕事.json", say)
    return {q: out / f"{q}.npz" for q in s["seeds"]}, info


def run_job(job, file, say):
    """Kimodo の専用環境で仕事を1つ回す"""
    root = store.need("kimodo"); file.write_text(json.dumps(job | dict(root=str(root), memo=str(store.home() / "kimodo_texts"), **({"device": q} if (q := os.environ.get("HALO_KIMODO_DEVICE")) else {})), ensure_ascii=False), "utf8"); p = subprocess.Popen([str(store.python(root)), "-I", str(Path(__file__).with_name("act_run.py")), str(file)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(file.parent), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)); err = []; t = threading.Thread(target=lambda: err.extend(p.stderr.read().decode("utf8", "replace").splitlines()), daemon=True); t.start(); done = None
    try:
        for b in p.stdout:
            try: r = json.loads(b.decode("utf8"))
            except ValueError: continue
            if "step" in r: say("  " + r["step"])
            done = r.get("done", done)
        p.wait()
    finally:
        if p.poll() is None: p.kill()
    t.join(5); file.with_name("記録.txt").write_text("\n".join(err), "utf8")
    if p.returncode or done is None:
        w = "\n".join(err[-3:]); raise RuntimeError(f"Kimodo が止まりました（{'GPU のメモリが足りません。ほかの重い処理を終えるか、環境変数 HALO_KIMODO_DEVICE=cpu で動かせます' if 'out of memory' in w.lower() else '記録 ' + str(file.with_name('記録.txt'))}）：{w[-400:]}")
    return done


def read(file, R):
    """候補のファイル → (Pose, かかと・つま先が着いているか (n,2,2))"""
    d = np.load(file); G = d["rot"].astype(float); t = d["touch"].reshape(-1, 2, 2)
    if list(d["names"]) != K.NAMES or not (np.isfinite(G).all() and np.isfinite(d["at"]).all()): raise RuntimeError(f"{file} の中身が壊れています")
    U, _, V = np.linalg.svd(G); G = U @ V; return BODY.back(d["at"][:, 0].astype(float), G, R, t.any(2)), t


def settle(p, t, R):
    """着いている足を床に止める。つま先が着いていればつま先、かかとだけならかかとを支えにして、足の転がりは残す。戻り値 (動き, 報告)"""
    P = J.points(p, R); W = dict(p.W); T = np.zeros_like(p.touch); slid = lift = short = 0.
    for k, s in enumerate(("left", "right")):
        A, B = P[f"{s}Foot"], P[f"{s}Toes"]; on = J.clean(p.touch[:, k]); toe = t[:, k, 1]; n = len(A); d = np.zeros((n, 2)); L = runs(on); X = lambda a, b: np.where(((toe[a:b - 1] | toe[a + 1:b]) | ~t[a + 1:b, k, 0])[:, None], np.diff(B[a:b, :][:, [0, 2]], axis=0), np.diff(A[a:b, :][:, [0, 2]], axis=0))
        for a, b in L: x = np.r_[np.zeros((1, 2)), -np.cumsum(X(a, b), 0)] if b - a > 1 else np.zeros((1, 2)); slid += float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()); d[a:b] = x - x[(b - a) // 2]
        for a, b in runs(~on):      # 浮いている間は、両側の直しをなめらかにつなぐ
            u = J.ss5(a - 1, b, np.arange(a, b))[:, None]; d[a:b] = (d[a - 1] if a else d[b] if b < n else 0) * (1 - u) + (d[b] if b < n else d[a - 1] if a else 0) * u
        low = np.maximum(np.maximum(R[f"{s}Toes"][1] - B[:, 1], R[f"{s}Foot"][1] * .55 - A[:, 1]), 0); up = np.maximum(smooth(low, 1.5), low); lift = max(lift, float(up.max())); q = A + np.c_[d[:, 0], up, d[:, 1]]; far = J.reach(W, P, q, s, R); T[:, k] = on; short = max(short, far)
    return K.Pose(W, p.hip, T), dict(引きずり_cm=round(slid * 100, 1), 床へ沈んでいた_cm=round(lift * 100, 1), 脚の届かなさ_cm=round(short * 100, 1))


def fingers(H, n):
    """手の形の並び → 素材の書き方。0.3秒かけて次へ移る。書かなかった手は、前の形のまま"""
    t = np.arange(n) / RATE; out, was = [], dict(left="relax", right="relax"); on = [np.ones(n)] + [J.ss5(h["from"], h["from"] + .3, t) for h in H[1:]] + [np.zeros(n)]
    for k, h in enumerate(H): was = was | {a: h[a] for a in was if a in h}; w = np.round(on[k] * (1 - on[k + 1]), 3).tolist(); out.append(was | dict(weight=dict(left=w, right=w)))
    return dict(mix=out)


def measure(p, s, R):
    """候補の数。指定とのずれ・急な動き・止まっている割合"""
    P = J.points(p, R); n = len(p); hot = max(float(np.percentile(np.linalg.norm(np.diff(P[h], 2, axis=0), axis=1), 99)) for h in ("leftHand", "rightHand", "leftFoot", "rightFoot", "head")) * RATE ** 2; go = np.mean([np.linalg.norm(np.diff(P[h], axis=0), axis=1) for h in ("leftHand", "rightHand", "leftFoot", "rightFoot", "head")], 0) * RATE; r = dict(急な動き=round(hot, 1), 止まっている割合=round(float((go < .05).mean()), 2), 進んだ_m=[round(float(P["hips"][-1, i] - P["hips"][0, i]), 2) for i in (2, 0)])
    f = np.unwrap([J.facing(p, k) for k in range(n)]); r["向きの変化_度"] = round(float(np.degrees(f[-1] - f[0])))
    lean = np.degrees([np.arctan2((M := K.yaw(-y) @ p.W["hips"][k])[2, 1], M[1, 1]) for k, y in enumerate(f)]); r["腰の傾き_度"] = round(float(np.median(lean)), 1)      # 正が前へ、負が後ろへ（反って見える）
    if s["path"]:
        q = np.asarray(s["path"], float); i = np.minimum(np.round(q[:, 0] * RATE).astype(int), n - 1); r["道からのずれ_cm"] = round(float(np.linalg.norm(P["hips"][i][:, [2, 0]] - q[:, 1:3], axis=1).max()) * 100, 1)
        if q.shape[1] == 4: a = f[i] - np.radians(q[:, 3]); r["向きのずれ_度"] = round(float(np.degrees(np.abs(np.arctan2(np.sin(a), np.cos(a))).max())))
    if s["poses"]:
        far = []      # 指定した姿勢の、手・ひじ・ひざ・足・頭の場所との差（Kimodo が守るのは向きでなく位置）
        for o in s["poses"]: g = J.points(placed(o, R), R); far += [np.linalg.norm(P[h][o["at"]] - g[h][0]) for h in ("head", *(f"{a}{b}" for a in ("left", "right") for b in ("Hand", "LowerArm", "LowerLeg", "Foot")))]
        r["姿勢のずれ_cm"] = round(float(np.mean(far)) * 100, 1)
    return r


def cost(q): return q["引きずり_cm"] / 40 + q["床へ沈んでいた_cm"] / 4 + q["脚の届かなさ_cm"] + q["急な動き"] / 120 + q["止まっている割合"] + q.get("道からのずれ_cm", 0) / 10 + q.get("向きのずれ_度", 0) / 15 + q.get("姿勢のずれ_cm", 0) / 5


def sheet(made, s, R, file, pick):
    """候補の一覧。1行が1つの候補、左から右へ時刻の順。青が本人の右、赤が左。いちばん左は、上から見た道"""
    from PIL import Image, ImageDraw
    from ..film.video import font
    n = sum(s["frames"]); N = int(np.clip(round(n / RATE * 1.6), 6, 14)); C, Hh = 150, 210; im = Image.new("RGB", (C * (N + 1) + 20, 70 + Hh * len(made)), "#ffffff"); d = ImageDraw.Draw(im); at = np.linspace(0, n - 1, N).round().astype(int); d.text((10, 8), f"{s['name']}　" + " / ".join(s["texts"]), font=font(16), fill="#222233"); a, b = np.radians(-32), np.radians(8); right = np.array([np.cos(a), 0, np.sin(a)]); fwd = np.array([-np.sin(a), 0, np.cos(a)]); edge = np.cumsum(s["frames"])
    for i, k in enumerate(at): d.text((C * (i + 1) + 46, 40), f"{k / RATE:.1f}秒", font=font(15), fill="#666677")
    for r, (q, (p, m)) in enumerate(made.items()):
        y0 = 70 + Hh * r; P = J.points(p, R); h = P["hips"][:, [0, 2]]; c = (h.max(0) + h.min(0)) / 2; z = 90 / max(float(np.ptp(h, axis=0).max()), 1.); X = np.c_[C / 2 + (h[:, 0] - c[0]) * z, y0 + 110 + (h[:, 1] - c[1]) * z]
        if q == pick: d.rectangle((2, y0, im.width - 3, y0 + Hh - 4), outline="#2f9e6e", width=3)
        d.line([tuple(x) for x in X], fill="#8888aa", width=2); d.ellipse((*(X[0] - 4), *(X[0] + 4)), fill="#2f9e6e"); d.text((10, y0 + 6), f"seed {q}", font=font(17), fill="#222233"); d.text((10, y0 + Hh - 30), f"点数 {cost(m):.2f}", font=font(13), fill="#666677")
        for i, k in enumerate(at):
            o = P["hips"][k] * [1, 0, 1]; v = lambda n_: (lambda w: (C * (i + 1.5) + w @ right * 96, y0 + Hh - 24 - (w[1] * np.cos(b) - w @ fwd * np.sin(b)) * 96))(P[n_][k] - o); d.line((C * (i + 1) + 8, y0 + Hh - 24, C * (i + 2) - 8, y0 + Hh - 24), fill="#ccccd8")
            for col, L in (("#444455", ("hips", "spine", "chest", "upperChest", "neck", "head")), *((c_, tuple(x if x in ("chest", "hips") else f"{e}{x}" for x in X_)) for e, c_ in (("right", "#2a6fd6"), ("left", "#d6453d")) for X_ in (("chest", "Shoulder", "UpperArm", "LowerArm", "Hand"), ("hips", "UpperLeg", "LowerLeg", "Foot", "Toes")))): d.line([v(x) for x in L], fill=col, width=4, joint="curve")
            x, y = v("head"); w = P["head"][k] - o + p.W["head"][k] @ np.array([0, .09, .0]); g = w + p.W["head"][k] @ np.array([0, 0, .13]); f2 = lambda w: (C * (i + 1.5) + w @ right * 96, y0 + Hh - 24 - (w[1] * np.cos(b) - w @ fwd * np.sin(b)) * 96); e = f2(w); d.ellipse((e[0] - 10, e[1] - 11, e[0] + 10, e[1] + 11), outline="#444455", width=3); d.line([e, f2(g)], fill="#e0a020", width=3)
    im.save(file); return str(file)


def run(file, pick=None, say=lambda t: print(t, file=sys.stderr, flush=True)):
    raw = json.loads(Path(file).read_text("utf8")); s = tidy(raw); pick = s["pick"] if pick is None else pick
    if pick is not None and pick not in s["seeds"]: raise ValueError(f"候補 {pick} はありません。あるのは {'・'.join(map(str, s['seeds']))}")
    std = J._std(); R = J.rest(std); files, info = generate(s, R, say); made = {}
    for q, f in files.items(): p, t = read(f, R); p, foot = settle(p, t, R); made[q] = p, foot | measure(p, s, R)
    best = min(made, key=lambda q: cost(made[q][1])) if pick is None else pick; img = sheet(made, s, R, work(s["name"]) / "候補.png", best); p = made[best][0]; n = len(p)
    c = dict(m=dict(non_commercial=False), cut=slice(0, n)); m = J.write(s["name"], s["title"], p, R, std, [("Kimodo-SOMA-RP-v1.2", 0, n, c)]) | dict(category="11_文章から", hands=fingers(s["hands"], n), **({"touch": s["touch"]} if s["touch"] else {}), recipe=raw | dict(pick=best), non_commercial=sorted({o["id"] for o in s["poses"] if o["m"]["non_commercial"]}))
    DIR.mkdir(parents=True, exist_ok=True); f = DIR / f"{s['name']}.json"; q = f.with_suffix(".tmp"); q.write_text(json.dumps(m, ensure_ascii=False, separators=(",", ":")), "utf8"); q.replace(f)
    return dict(file=str(f), motion=s["name"], seconds=round(n / RATE, 2), picked=best, by="指定" if pick is not None else "数だけで仮に選択（図を見て決めてください）", candidates={str(q): dict(点数=round(cost(v), 2)) | v for q, (_, v) in made.items()}, images=[img], made=info, non_commercial=m["non_commercial"], look_at=f"{img} を見て、文と合う候補を選ぶ。替えるときは --pick <seed>", next=f'体での検査：python -m halo motion <作品> --clip {s["name"]}　使う："motion": "{s["name"]}"')


def trial(say=lambda t: print(t, file=sys.stderr, flush=True)):
    """入れた直後の試し。短い1文を作り、値が壊れていないかを見る"""
    import tempfile
    R = J.rest(J._std())
    with tempfile.TemporaryDirectory() as d:
        r = run_job(dict(texts=["A person waves with their right hand."], frames=[60], steps=20, constraints=[], seeds=[1], out=d), Path(d) / "job.json", say); p, t = read(r["files"][0], R); p, _ = settle(p, t, R)
    h = J.points(p, R)["hips"][:, 1]; return dict(ok=bool(len(p) == 60 and np.isfinite(h).all() and .6 < h.mean() / R["hips"][1] < 1.2), frames=len(p), device=r["device"], 秒=r["秒"])
