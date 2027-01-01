# Copyright (c) 2026 Lida
"""回転動画と3Dを、同じ向き・同じ大きさで1コマずつ並べる。

  {"turn": "hair_turn", "frames": [0, 40, 98], "out": "図.png"}                 静止画：1コマにつき縦に 動画・3D（色）、動画・3D（白黒）
  {"turn": "hair_turn", "every": 1, "movie": "比べる.mp4"}                      動画：左 元の動画、右 3D。上が色、下が白黒
  {"turn": "hair_noacc", "frames": ["F0", "F105"], "bare": true, "out": "図.png"}   顔の寄りの動画と。飾りの無い動画と、生え際・分け目を比べるときに使う（"face" と書くと、顔の線くらべのコマ）
design/hair_turn.json に {"video": 動画, "sheet": 大きさの基準にする頭のシート, "yaw": [コマごとの向き]} を書く。寄りの動画は {"video": 動画, "frames": {"名前": {"at": コマ番号, "eyes", "chin", "side"（書き方は halo/face/trace.py）}}} と書き、向きと大きさを瞳とあご先から解く。
左右と上下の位置は、人物の外形の重なりが最大になる所へ合わせ、前後のコマとなめらかにつなぐ。大きさは変えない（大きさの違いは、違いとして見せる）"""
import json
import numpy as np


def video(path, want=None):
    """{コマ: (高さ,幅,3)}"""
    import cv2
    c = cv2.VideoCapture(str(path)); out, i = {}, 0
    if not c.isOpened(): raise ValueError(f"動画を開けません: {path}")
    while True:
        ok, a = c.read()
        if not ok: break
        if want is None or i in want: out[i] = a[..., ::-1].copy()
        i += 1
    c.release(); return out


def spec(folder, name):
    q = json.loads((folder / "design" / f"{name}.json").read_text("utf8")); q["path"] = folder / "design" / q["video"]; return q


def camera(cams, yaw):
    """シートのカメラの間を、向きでつないだもの"""
    y = np.radians(yaw); n, r, u = np.array([np.cos(y), -np.sin(y), 0.]), np.array([np.sin(y), np.cos(y), 0.]), np.array([0., 0, 1]); L = sorted((c for c in cams if abs(c["pitch"]) < 1), key=lambda c: c["yaw"]); Y = np.array([c["yaw"] for c in L], float); w = (yaw + 180) % 360 - 180
    at = lambda v: float(np.interp(w, np.r_[Y[-1] - 360, Y, Y[0] + 360], np.r_[v[-1], v, v[0]])); O = np.array([[at([c["o"] @ c["r"] for c in L]), at([c["o"] @ c["u"] for c in L])]])[0]
    return dict(yaw=w, pitch=0., n=n, r=r, u=u, h=at([c["h"] for c in L]), o=r * O[0] + u * O[1])


def body(a):
    """人物の範囲（明るい無地の背景から。白い髪の抜けも中とみなす）"""
    import cv2
    b = np.median(a[2:8].reshape(-1, 3), 0); m = (np.abs(a.astype(int) - b).max(2) > 14).astype(np.uint8); k, _ = cv2.findContours(cv2.morphologyEx(np.pad(m, ((0, 1), (0, 0)), constant_values=1), cv2.MORPH_CLOSE, np.ones((7, 7))), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); o = np.zeros((len(m) + 1, m.shape[1]), np.uint8)
    cv2.drawContours(o, k, -1, 1, -1); return o[:-1] > 0


def slide(A, B, reach=24):
    """B を何画素動かすと A に重なるか (右へ, 下へ)。頭の高さだけで決める。重なりから、はみ出しの半分を引いて比べる。片方がすっぽり入って同点になるときは、そのまん中"""
    n = int(len(A) * .72); H, W = A.shape; s = [H + 2 * reach, W + 2 * reach]; f = np.fft.rfft2; w = np.zeros(A.shape); w[:n] = 1.; a = A * w - .5 * w; c = np.fft.irfft2(f(a, s) * np.conj(f(B.astype(float), s)), s); R = np.arange(-reach, reach + 1); v = np.round(c[np.ix_(R, R)], 3); y, x = np.nonzero(v >= v.max() - .5); return int(round(R[x].mean())), int(round(R[y].mean()))


def draw(d, c, size, look=None):
    """d.draw と同じ絵を、好きなカメラで"""
    k = ("turn", 0); q = d.panel; blank = np.zeros((size[1], size[0], 3), np.uint8)
    d.panel = lambda *_: (blank, c)
    try: return d.draw(d.turn_sheet, 0, size, look=look)
    finally: del d.panel


def cams(d, name, frames, F, px=360):
    """使うコマのカメラ。外形で位置を合わせてから、なめらかにする"""
    import cv2
    q = spec(d.folder, name); d.turn_sheet = q["sheet"]; base = d.art_.cams(q["sheet"]); C = [camera(base, q["yaw"][i]) for i in frames]; S = []
    for i, c in zip(frames, C): A = body(cv2.resize(F[i], (px, px), interpolation=cv2.INTER_AREA)); B = body(draw(d, c, (px, px))); S.append(slide(A, B))
    S = np.array(S, float); f = np.array(frames, float)
    if len(f) > 6: S = np.array([(lambda w: (S * w[:, None]).sum(0) / w.sum())(np.exp(-((f - x) / 6) ** 2) * (np.abs(S - np.median(S[np.argsort(np.abs(f - x))[:7]], 0)).max(1) < 8)) for x in f])
    for c, (x, y) in zip(C, S): mm = c["h"] / px; c["o"] = c["o"] - c["r"] * x * mm + c["u"] * y * mm; c["slid"] = [round(x * mm * 1000, 1), round(-y * mm * 1000, 1)]
    return C


def marked(folder, name):
    """瞳とあご先の印つきのコマの一覧。無ければ None"""
    f = folder / "face/frames.json" if name == "face" else folder / "design" / f"{name}.json"; q = json.loads(f.read_text("utf8")); return q if q.get("frames") else None


def close(d, name, names, px=440, look=None, gray=True):
    """印つきのコマと、同じ向き・大きさの3D → pairs と同じ形"""
    import cv2
    from PIL import Image
    from ..face import trace
    q = marked(d.folder, name); names = names or list(q["frames"]); b = d.shot.b; out = []; M = video(d.folder / "design" / q["video"], {q["frames"][n]["at"] for n in names if n in q["frames"]}) if q.get("video") else {}; d.turn_sheet = next((k for k in d.sheets if k in d.art_.marks), next(iter(d.sheets)))
    for n in names:
        if n not in q["frames"]: raise ValueError(f"{name} に無いコマです: {n}（ある物 {', '.join(q['frames'])}）")
        m = q["frames"][n]; F = M[m["at"]] if M else np.asarray(Image.open(d.folder / q["folder"] / m.get("file", f"{n}.png")).convert("RGB")); (yaw, tilt, k, dx, dy), _, err = trace.place(b, m); H, W = F.shape[:2]; y, t = np.radians([yaw, tilt])
        r0, u0 = np.array([np.sin(y), np.cos(y), 0.]), np.array([0., 0, 1]); r, u = r0 * np.cos(t) - u0 * np.sin(t), r0 * np.sin(t) + u0 * np.cos(t)
        c = dict(yaw=yaw, pitch=0., n=np.array([np.cos(y), -np.sin(y), 0.]), r=r, u=u, h=H / k / 1000, o=r * (W / 2 - dx) / k / 1000 + u * (dy - H / 2) / k / 1000, slid=[round(float(err), 2)]); s = (px, round(px * H / W))
        a, e = cv2.resize(F, s, interpolation=cv2.INTER_AREA if px < W else cv2.INTER_CUBIC), np.array(draw(d, c, s, look))[..., :3]; im = np.concatenate([a, e], 1); im = np.concatenate([im, mono(im)]) if gray else im
        out.append((n, label(im, (0, 0, f"元の絵 {n}　{yaw:.0f}度"), (px, 0, "3D")), c))
    return out


def mono(a): g = (a[..., :3] @ np.array([.299, .587, .114])).astype(np.uint8); return np.repeat(g[..., None], 3, 2)


def label(a, *T):
    from PIL import Image, ImageDraw
    from ..core import fonts
    im = Image.fromarray(a); q = ImageDraw.Draw(im); F = fonts.font(18, True, "meiryob.ttc")
    for x, y, t in T: q.rectangle((x + 4, y + 4, x + 14 + q.textlength(t, F), y + 30), fill=(30, 32, 40)); q.text((x + 9, y + 5), t, font=F, fill="white")
    return np.asarray(im)


def pairs(d, name, frames, px=440, look=None, gray=True):
    """→ [(コマ, 絵, カメラ)]。絵は 2×2（色：動画・3D、白黒：動画・3D）"""
    import cv2
    q = spec(d.folder, name); F = video(q["path"], set(frames)); C = cams(d, name, frames, F); out = []
    for i, c in zip(frames, C):
        a, b = cv2.resize(F[i], (px, px), interpolation=cv2.INTER_AREA if px < len(F[i]) else cv2.INTER_CUBIC), np.array(draw(d, c, (px, px), look))[..., :3]; b = b.copy(); b[~body(b)] = 255; im = np.concatenate([a, b], 1); im = np.concatenate([im, mono(im)]) if gray else im
        out.append((i, label(im, (0, 0, f"元の動画　{c['yaw']:.0f}度"), (px, 0, "3D")), c))
    return out


def movie(L, path, fps=24):
    import subprocess
    from ..film.video import ffmpeg
    h, w = L[0][1].shape[:2]; p = subprocess.Popen([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", str(path)], stdin=subprocess.PIPE)
    for _, a, _ in L: p.stdin.write(np.ascontiguousarray(a).tobytes())
    p.stdin.close(); p.wait(); return str(path)
