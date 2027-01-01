# Copyright (c) 2026 Lida
"""裸足の写った回転動画へ、足先の形（甲・土踏まず・かかと・幅・足首）を合わせ、outline.json の foot を作る。

  python -m halo bodyfit <作品> --only 足            合わせた値と、重ねた図を出す（作品は変えない）
  python -m halo bodyfit <作品> --only 足 --write    <作品>/outline.json に foot だけを書き足す（ほかの線はそのまま）

絵は体の線と同じ design/body_line.json（file・side・back・chin・sole）。1周する動画で、足が裸足で全方向に写り、背景が無地であること
正面から反対の斜めまで15枚を使い、両足の外の線を、3Dの足の外の線と両側から突き合わせる。カメラの高さ・向き・つま先の開き・足の間も一緒に解くので、カメラの値は要らない
靴のある作品（shoes.json か、models の shoe）では、足の長さは変えず、爪も付けない。靴の大きさは服の設定画が決めていて、足だけ短くすると、つま先が余り、靴の曲がる所もずれる
合わせるのは、くるぶしの少し上まで。すねは体の線（脚）の受け持ちで、股を基準に合わせてあるため、床に近い所では絵と高さがずれる。すねの線は見ずに、なめらかにつなぐ
指・くるぶし・爪は絵の画素では読めないので、foot_form の決まった作り方で整える（toes・bones・nails を 1 で書く）。試験は tests/foot_check.py"""
import json
from pathlib import Path
import numpy as np
from .body import foot_form as F

AT = np.array([-12.5, -10.5, -8.5, -6.5, -4.5, -2, 1, 4, 6.5, 9, 11.5, 15.])      # 表の位置（foot_form の line.at）
S = 4                         # 絵を何倍にして線を読むか
ROUNDS = 26


def contour(m, cut, step=1):
    """塗りの外の線（切った端は除く）"""
    import cv2
    c = [k[:, 0] for k in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(k) > 60]; c = np.concatenate(c).astype(float) if c else np.zeros((0, 2)); h, w = m.shape; return c[(c[:, 1] > cut) & (c[:, 1] < h - 2) & (c[:, 0] > 1) & (c[:, 0] < w - 2)][::step]


class Art:
    """動画の足もと。K は 1 画素の cm"""
    def __init__(s, folder, q, tall):
        import cv2
        from scipy.spatial import cKDTree
        if "file" not in q or not all(isinstance(q.get(k), int) for k in ("side", "back")): raise ValueError("足を合わせるには、1周する動画（body_line.json の file・side・back）が要ります")
        n = q["back"] - q["side"]; front = q.get("front", q["side"] - n); s.frames = [round(front + n * i / 4) for i in range(15)]; s.K = tall / (q["sole"] - q["chin"]); v = cv2.VideoCapture(str(Path(folder) / "design" / q["file"])); total = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
        if s.frames[0] < 0 or s.frames[-1] >= total: raise ValueError(f"動画のコマが足りません（{s.frames[0]}〜{s.frames[-1]} が要る。今 {total} コマ）")
        want, k, A = set(s.frames), 0, {}
        while len(A) < len(want):
            ok, a = v.read()
            if not ok: raise ValueError(f"動画を {k} コマ目までしか読めません")
            if k in want: A[k] = a
            k += 1
        v.release(); s.row = q["sole"] - 2.3 / s.K; s.cx = A[s.frames[0]].shape[1] / 2; s.x0, s.y0 = int(s.cx - 21.2 / s.K), int(s.row - 31.3 / s.K); s.w, s.h = int(42.5 / s.K), int(36.3 / s.K); s.cut = 19.3 / s.K * S; s.views = []
        for k in s.frames:
            a = A[k]; y1, x1 = min(s.y0 + s.h, a.shape[0]), min(s.x0 + s.w, a.shape[1]); g = np.full((s.h, s.w, 3), 255, np.uint8); g[:] = np.median(a[:20, :20].reshape(-1, 3), 0); g[:y1 - s.y0, :x1 - s.x0] = a[s.y0:y1, s.x0:x1]; bg = np.median(a[:20, :20].reshape(-1, 3), 0); g = cv2.resize(g, (s.w * S, s.h * S), interpolation=cv2.INTER_CUBIC); d = np.abs(g.astype(float) - bg).max(2); m = cv2.morphologyEx((d > 14).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); c = contour(cv2.erode(m, np.ones((3, 3), np.uint8)), s.cut, 2)
            if len(c) < 200: raise ValueError(f"{k} コマ目の足の線を読めません（背景が無地で、足が画面の中にあるか見てください）")
            _, j = cKDTree(c).query(c, 9); e = c[j] - c[j].mean(1, keepdims=True); n_ = np.linalg.eigh(np.einsum("nki,nkj->nij", e, e))[1][:, :, 0]; at = np.round(c + n_ * 5).astype(int); inside = m[np.clip(at[:, 1], 0, m.shape[0] - 1), np.clip(at[:, 0], 0, m.shape[1] - 1)] > 0; n_ = n_ * np.where(inside, 1, -1)[:, None]; c = c + n_ * s.pen(g, c, n_, inside); s.views.append((g, c, n_, cKDTree(c)))


    @staticmethod
    def pen(g, c, n, ok):
        """読んだ縁から、輪郭線の中心までの距離 px。体の縁は線の中心とみなす（bodyline の pen と同じ約束）。線の無い絵では、ぼけの分だけ"""
        import cv2
        a = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.float32); r = np.arange(0, 3.6 * S, .5); P = (c[ok][:, None] + n[ok][:, None] * r[None, :, None]).astype(np.float32); v = cv2.remap(a, P[..., 0], P[..., 1], cv2.INTER_LINEAR); dark = v.min(1) < v[:, -1] - 40; return float(np.median(r[v[dark].argmin(1)])) if dark.mean() > .3 else .35 * S


class Leg:
    """今の左足（足首の関節・点・四角・辺）"""
    def __init__(s, b):
        p = b.face; i = F._side(b, p, "L", .34); V = p.V.astype(float) * 100; Q = np.asarray(p.quads) if getattr(p, "quads", None) is not None else np.c_[p.T, p.T[:, 2]]; Q = Q[i[Q].all(1)]; ids = np.unique(Q); s.V, s.Q = V[ids], np.searchsorted(ids, Q); s.joint = b.rig.H[b.rig.i["Foot.L"]] * 100; s.form = F.Foot(s.V, np.unique(np.sort(np.concatenate([s.Q[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0), s.joint); s.B = s.form.basis(s.V, AT)


def fit(b, art, tall, say=print):
    """→ {"foot": 設定, "ずれmm": {コマ: mm}, …}"""
    import cv2
    from scipy.spatial import cKDTree
    leg = Leg(b); V0, Q, B = leg.V, leg.Q, leg.B; n, na, N = B.shape[2], len(AT), len(V0); kn = len(art.frames); nc = 4 + 3 * kn; far = 2.1 * tall; sc = S / art.K; A = np.array([leg.joint[0], leg.joint[1], V0[:, 2].min()]); th = np.zeros(n); cam = np.zeros(nc); cam[:4] = .3, 4., leg.joint[1], 0.; nominal = np.radians(np.arange(kn) * 22.5); cam[4::3] = nominal; o = np.array([(art.cx - art.x0) * S, (art.row - art.y0) * S])
    def shot(V, cam, k, side):
        t = np.radians(cam[1]); v = V - A; h, l = np.cos(cam[3]), np.sin(cam[3]); v = np.stack([v[:, 0] * h + v[:, 2] * l, v[:, 1], v[:, 2] * h - v[:, 0] * l], 1); x, y = v[:, 0] * np.cos(t) - v[:, 1] * np.sin(t), (v[:, 0] * np.sin(t) + v[:, 1] * np.cos(t) + cam[2]) * side; a, p = cam[4 + 3 * k], cam[0]; d = x * np.cos(a) + y * np.sin(a); w = sc / (1 - d / far)      # 水平なカメラ。縮尺 K は あご〜足の裏の高さで決めているので、高さは縮めない。p はカメラの高さ ÷ 距離で、手前の足ほど下に写る
        return np.stack([o[0] + cam[5 + 3 * k] + (-np.sin(a) * x + np.cos(a) * y) * w, o[1] + cam[6 + 3 * k] + -v[:, 2] * w + p * far * (w - sc)], 1)
    def outline(px):
        m = np.zeros((art.h * S, art.w * S), np.uint8)
        for P, sg in zip(px, (1, -1)):
            q = P[Q]; u, v = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]; a = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * sg * face; [cv2.fillConvexPoly(m, x, 1, cv2.LINE_8, 3) for x in np.round(q[a > 0] * 8).astype(np.int32)]
        c = contour(m, art.cut, 3); d, i = cKDTree(np.concatenate(px)).query(c); return c[d < 40], i[d < 40]
    e = np.cross(V0[Q[:, 2]] - V0[Q[:, 0]], V0[Q[:, 3]] - V0[Q[:, 1]]); face = -1. if (e * (V0[Q].mean(1) - V0.mean(0))).sum() > 0 else 1.      # 画面は下が + なので、外向きの面は時計回りになる
    D2 = np.zeros((na - 2, na)); D2[np.arange(na - 2), np.arange(na - 2)] = D2[np.arange(na - 2), np.arange(na - 2) + 2] = 1; D2[np.arange(na - 2), np.arange(na - 2) + 1] = -2; blk = lambda g: slice(1 + g * na, 1 + (g + 1) * na)
    gapz = (leg.form.o[2] - np.interp(AT, leg.form.g, leg.form.box[1])) - A[2]; gapz = np.where(AT < 0, gapz, 0.); flat = (AT < -4) | ((AT > 3) & (AT < 7)); gapz[(AT >= 0) & ~flat] = 9.      # 足の裏の、床からの高さ cm（真下を向いた所だけ）
    def reg(bend, keep):
        M = []
        for g in range(5): X = np.zeros((na - 2, n)); X[:, blk(g)] = D2 * bend * np.where(AT[2:] > 10, 2.5, 1.)[:, None]; M.append(X); X = np.zeros((na, n)); X[:, blk(g)] = np.diag([keep] * (na - 1) + [30.]); M.append(X)
        X = np.zeros((na, n)); tie = np.diag(np.where(AT > 7, 3., .35)); X[:, blk(1)] = tie; X[:, blk(2)] = -tie; M.append(X); up = np.diag(np.where(AT > 6, 2.5, 0)); X = np.zeros((na, n)); X[:, blk(3)] = up; X[:, blk(4)] = -up; M.append(X); up = np.diag(np.where(AT > 8, 2.5, 0)); X = np.zeros((na, n)); X[:, blk(0)] = up; X[:, blk(2)] = -up; M.append(X)      # 足首は細く・太くはするが、横や前後へずらさない（足の置き場所は、絵の側のずれとして解く）
        for g in (1, 2):      # 足の裏は床に着く。指〜付け根とかかとは床の上、土踏まずは床より下げない
            X = np.zeros((na, n)); X[:, blk(g)] = np.diag(np.where(flat, np.where(AT > 0, 9., 4.), np.where(th[blk(g)] > gapz, 4., 0))); M.append(X)
        return np.concatenate(M)      # 足の裏の内と外は、線の無い所では同じだけ動く（かかとの後ろから上は、ほぼ同じ）
    def reseat(V, cam, k):
        """外れた向きを置き直す：角度を振り、外の線の左右と下の端をそろえた中で、いちばん重なる所"""
        _, ac, _, at = art.views[k]; ends = lambda c: np.array([(c[:, 0].min() + c[:, 0].max()) / 2, c[:, 1].max()]); best = None
        for da in np.radians((0, -8, 8, -16, 16, -24, 24)):
            q = cam.copy(); q[4 + 3 * k] = nominal[k] + da; c, _ = outline([shot(V, q, k, s) for s in (1, -1)]); m = ends(ac) - ends(c); c = c + m; e = np.minimum(at.query(c)[0], 40).mean() + np.minimum(cKDTree(c).query(ac)[0], 40).mean()
            if best is None or e < best[0]: q[5 + 3 * k:7 + 3 * k] += m; best = e, q
        return best[1]
    err = {}
    for it in range(ROUNDS):
        V = V0 + B @ th
        if it in (0, 8, 14):
            for k in range(kn):
                if it == 0 or err[k] > 1.5 * np.median(list(err.values())): cam = reseat(V, cam, k)
        wide, hub = (60, 30.) if it < 8 else (36, 10.) if it < 15 else (18, 2.5); J, r = [], []; t = np.radians(cam[1]); h, l = np.cos(cam[3]), np.sin(cam[3]); R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]) @ np.array([[h, 0, l], [0, 1, 0], [-l, 0, h]])
        for k, (_, ac, an, at) in enumerate(art.views):
            view = lambda c: np.concatenate([shot(V, c, k, s) for s in (1, -1)])
            px = view(cam); c, i = outline([px[:N], px[N:]]); dd, j = at.query(c); a = dd < wide; dd2, j2 = cKDTree(c).query(ac); a2 = dd2 < wide; off = c - px[i]; idx = np.concatenate([i[a], i[j2[a2]]]); nn = np.concatenate([an[j[a]], an[a2]]); res = ((px[idx] + np.concatenate([off[a], off[j2[a2]]]) - np.concatenate([ac[j[a]], ac[a2]])) * nn).sum(1); far_ = np.where(dd < 6, np.abs(((c - ac[j]) * an[j]).sum(1)), dd), np.where(dd2 < 6, np.abs(((c[j2] - ac) * an).sum(1)), dd2); err[k] = float(np.sqrt(np.mean(np.clip(np.concatenate(far_), 0, 14) ** 2))) / sc * 10      # 線に垂直な距離
            w = 1 / np.maximum(1, np.abs(res) / hub) / np.sqrt(len(idx)); side = np.where(idx < N, 1, -1); jac = np.zeros((len(idx), n + nc)); BB = np.einsum("ab,nbj->naj", R, B[idx % N]); y, p = cam[4 + 3 * k], cam[0]; by = BB[:, 1] * side[:, None]; jac[:, :n] = ((-np.sin(y) * BB[:, 0] + np.cos(y) * by) * nn[:, :1] + (-BB[:, 2] + (BB[:, 0] * np.cos(y) + by * np.sin(y)) * p) * nn[:, 1:]) * sc
            for m, h in ((0, 1e-3), (1, .05), (2, .05), (3, 1e-3), (4 + 3 * k, 1e-3)): q = cam.copy(); q[m] += h; jac[:, n + m] = ((view(q) - px)[idx] / h * nn).sum(1)
            jac[:, n + 5 + 3 * k], jac[:, n + 6 + 3 * k] = nn[:, 0], nn[:, 1]; J.append(jac * w[:, None]); r.append(res * w)
        M = reg(1.2 if it < 12 else .55, .09); pw = np.r_[4, .05, .3, 3, np.tile([6., .004, .004], kn)]; pr = np.zeros(nc); pr[4::3] = (cam[4::3] - nominal) * 6.; pr[3] = cam[3] * 3; my = M @ th; my[-2 * na:-na] -= M[-2 * na:-na, blk(1)] @ gapz; my[-na:] -= M[-na:, blk(2)] @ gapz; X = np.concatenate([np.concatenate(J), np.concatenate([M, np.zeros((len(M), nc))], 1), np.concatenate([np.zeros((nc, n)), np.diag(pw)], 1), np.eye(n + nc) * .02]); y = np.concatenate([*r, my, pr, np.zeros(n + nc)])
        if it < 3: X[:, 1:n] = 0      # 初めは、向き・位置と長さだけを合わせる
        s = -np.linalg.solve(X.T @ X + 1e-9 * np.eye(n + nc), X.T @ y) * .85; th, cam = th + s[:n], cam + s[n:]
    mm = np.round(th * 10, 1); foot = {"line": {"at": AT.tolist(), **{k: [float(v) for v in mm[blk(g)][:-1]] + [0.] for g, k in enumerate(F.LINE)}}, "length": float(mm[0]), "toes": 1, "bones": 1, "nails": True}; V = V0 + B @ th; draw = lambda U, k: outline([shot(U, cam, k, s) for s in (1, -1)])[0]; low = lambda U: U[U[:, 2] < 4]
    return {"foot": F.validate(foot), "ずれmm": {str(f): round(err[k], 1) for k, f in enumerate(art.frames)}, "長さcm": [round(float(np.ptp(low(U)[:, 0])), 1) for U in (V0, V)], "幅cm": [round(float(np.ptp(low(U)[:, 1])), 1) for U in (V0, V)], "カメラの高さcm": round(float(cam[0] * far)), "絵の足の傾き度": round(float(np.degrees(cam[3])), 1), "線": [(draw(V0, k), draw(V, k)) for k in range(kn)]}


def picture(r, art, out):
    """動画に重ねた図。赤＝今の足、青＝合わせた足"""
    import cv2
    R = []
    for f, (g, *_), (a, c) in zip(art.frames, art.views, r["線"]):
        im = g.copy()
        for pts, col in ((a, (90, 90, 235)), (c, (215, 70, 20))): [cv2.circle(im, tuple(int(v) for v in x), 1, col, -1) for x in pts]
        cv2.putText(im, str(f), (12, 34), 0, 1., (90, 90, 90), 2); R.append(im)
    R.append(np.full_like(R[0], 255)); a = np.concatenate([np.concatenate(R[i:i + 4], 1) for i in range(0, 16, 4)]); cv2.imencode(".png", cv2.resize(a, None, fx=.7, fy=.7, interpolation=cv2.INTER_AREA))[1].tofile(str(out))


def shod(folder):
    """靴のある作品か"""
    p = Path(folder); return (p / "shoes.json").is_file() or any('"shoe"' in f.read_text("utf8") for f in (p / "models").glob("*.json"))


def run(project, out=None, write=False, base=None, say=print):
    """base：書き足す元の outline（省くと作品の outline.json）"""
    from . import bodyline, person, spec
    from .body import outline as O
    folder = Path(project); folder = folder if folder.is_dir() else folder.parent; q = bodyline._load(folder)
    if not q: say("足の写った動画がありません。design/body_line.json に、動画の場所と目印を書いてください（halo/footfit.py の先頭）"); return dict(ok=False)
    c = spec.normalize(json.loads((folder / "project.json").read_text("utf8")))["character"]; steps = [x[0] for x in person.chain(c, folder, shade=True).steps]
    if "形の仕上げ" not in steps: say("この作品は体を形の手順（form.json）で作っていないので、足だけを合わせられません"); return dict(ok=False)
    b, _ = person.build(c, folder, shade=True, upto="形の仕上げ"); had = base if base is not None else {k: v for k, v in json.loads((folder / O.FILE).read_text("utf8")).items()} if (folder / O.FILE).is_file() else {}; line = {k: v for k, v in had.items() if k not in ("foot", "note", "raised")}
    if line: O.push(b, line)
    tall = (float(b.landmarks["chin"][2]) - float(b.face.V[:, 2].min())) * 100; art = Art(folder, q, tall); r = fit(b, art, tall, say); old = had.get("foot", {}); worn = shod(folder); foot = {**r["foot"], **({"length": 0., "nails": False} if worn else {}), **{k: old[k] for k in ("toes", "bones", "nails") if k in old}}; v = O.validate({**{k: x for k, x in had.items() if k != "note"}, "foot": foot, "note": had.get("note", f"halo bodyfit が {q['file']} から作った値")}); out = Path(out or Path("work/bodyfit") / folder.resolve().name); out.mkdir(parents=True, exist_ok=True); picture(r, art, out / "重ねた図_足.png"); p = (folder if write else out) / O.FILE
    if write and p.exists(): (out / "前の_outline.json").write_text(p.read_text("utf8"), "utf8")
    p.write_text(json.dumps(v, ensure_ascii=False, separators=(", ", ": ")).replace(', "', ',\n  "') + "\n", "utf8"); e = np.array(list(r["ずれmm"].values()))
    say(f"足の長さ {r['長さcm'][0]} → {r['長さcm'][1]} cm　幅 {r['幅cm'][0]} → {r['幅cm'][1]} cm　外の線のずれ 中央 {np.median(e):.1f}・最大 {e.max():.1f} mm（{list(r['ずれmm'])[int(e.argmax())]} コマ目）"); say(f"{p}{'（作品に foot を書き足しました）' if write else '（作品は変えていません。--write で作品に書きます）'}\n{out / '重ねた図_足.png'}　赤＝今　青＝合わせた後")
    if worn: say(f"靴のある作品なので、足の長さは変えていません（絵の長さにするなら length を {r['foot']['length']} に）。爪も付けていません")
    if np.median(e) > 3: say("ずれが大きめです。足が裸足で、背景が無地か、side・back のコマが真横・真後ろかを、図で確かめてください")
    return dict(ok=True, 差=r["ずれmm"], 長さ=r["長さcm"], 幅=r["幅cm"], outline=str(p))
