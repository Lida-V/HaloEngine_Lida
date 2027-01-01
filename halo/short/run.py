# Copyright (c) 2026 Lida
"""短編の全場面を並べて作り、保存した設計からの作り直しと照合し、1本の動画と報告にまとめる。"""
import hashlib
import itertools
import json
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..core.geom import ROOT
from . import plan, report


def child(at, *flags):
    """1場面を別のプロセスで動かす → 終わりの番号。画面へ出す文は 記録.txt へ"""
    log = at/("記録_再開.txt" if "--again" in flags else "記録.txt")
    with log.open("w", encoding="utf8") as f:
        return subprocess.run([sys.executable, "-X", "utf8", "-W", "ignore", "-m", "halo.short.scene", str(at), *flags], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode


def content(p):
    """GLB の、材質の色を除いた中身の印（骨・頂点・重み・表情・動き・画像）。動画を描く回は、空の明るさを材質の色へ掛けているので色だけが違う"""
    b = Path(p).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    q = json.loads(b[20:20+n])
    q.pop("materials", None)
    return hashlib.sha256(json.dumps(q, sort_keys=True).encode()+b[20+n:]).digest()


def same(at):
    """保存した設計から作り直した結果が、はじめの結果と同じか → {"結果", "違い"}"""
    a, b = at/"結果", at/"再開"
    if not (b/"result.json").is_file():
        why = at/"失敗_再開.json"
        return dict(結果="不一致", 違い=["作り直しが止まりました　"+json.loads(why.read_text("utf8"))["理由"] if why.is_file() else "作り直しの結果がありません"])
    odd = []
    files = sorted(p.name for p in a.glob("*.glb"))
    if files != sorted(p.name for p in b.glob("*.glb")) or not files:
        odd.append("GLB の数が違います")
    odd += [f"{n} の中身が違います" for n in files if (b/n).is_file() and content(a/n) != content(b/n)]
    x, y = (json.loads((p/"result.json").read_text("utf8")) for p in (a, b))
    odd += [f"{k} が違います" for k in ("timeline", "metrics", "warnings") if x.get(k) != y.get(k)]
    return dict(結果="不一致" if odd else "一致", 違い=odd, GLB=files)


def make(q, at, sign, video, again, say):
    """1場面。戻り値は報告の行の材料"""
    name = at.name
    t = time.time()
    code = plan.code()
    bad = child(at, *(["--video"] if video else []))
    if bad:
        why = json.loads((at/"失敗.json").read_text("utf8")) if (at/"失敗.json").is_file() else dict(理由="処理が落ちました。記録.txt を見てください", 種類="エンジン")
        say(f"{name}　止まりました　{why['理由'][:120]}")
        return
    say(f"{name}　計算と出力 {time.time()-t:.0f}秒")
    if again:
        t = time.time()
        child(at, "--again")
        got = same(at)
        say(f"{name}　保存した設計からの作り直し {time.time()-t:.0f}秒　{got['結果']}")
    else:
        got = dict(結果="未測定", 違い=["作り直しを省きました"])
    plan.write(at/"照合.json", got)
    plan.write(at/"印.json", dict(入力=sign, コード=code, 動画=video))


def frames(path, size):
    """動画のコマを順に返す"""
    from ..film.video import ffmpeg
    w, h = size
    p = subprocess.Popen([ffmpeg(), "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-vf", "scale=in_color_matrix=bt709", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            b = p.stdout.read(w*h*3)
            if len(b) < w*h*3:
                return
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.kill()                # 使う範囲の後ろは読まない
        p.stdout.close()
        p.wait()


def join(q, places, out):
    """場面の動画をつなぎ、字幕と音を入れる → 書き出しの記録"""
    from ..film import video
    size, fps = q["大きさ"], q["fps"]
    rows, sound, at, use = [], [dict(a) for a in q.get("音") or []], 0., []
    for r, p in zip(q["場面"], places):
        total = json.loads((p/"結果/result.json").read_text("utf8"))["frames"]
        a, b = (0, total) if r["使う秒"] is None else (round(r["使う秒"][0]*fps), min(total, round(r["使う秒"][1]*fps)))
        if b-a < 2:
            raise plan.Wrong(f"場面 {r['名前']}　使う秒が、場面の長さ {total/fps:.2f} 秒の外です")
        n = b-a
        use.append((a, b))
        rows.append(dict(name=r["名前"], seconds=n/fps, transition=r["つなぎ"], caption=r["字幕"]))
        if (p/"結果/beat.wav").is_file():
            sound.append(dict(path=str(p/"結果/beat.wav"), t=at, start=a/fps, seconds=n/fps))
        at += n/fps
    rows[-1]["out"] = q.get("終わり")
    cap = video.Captions(rows, fps, size)
    shown = lambda p, a, b: itertools.islice(frames(p/"結果/preview.mp4", size), a, b)
    chain = (f for p, (a, b) in zip(places, use) for f in shown(p, a, b))
    got = video.write(out/"短編.mp4", (cap.draw(a, f) for f, a in enumerate(video.edit(chain, rows, fps))), fps, sound or None)
    want = sum(c for _, c in video.shot_frames(rows, fps))
    if got["frames"] != want:
        raise RuntimeError(f"つないだ動画が {got['frames']} コマです（{want} コマのはず）")
    board = []
    for r, p, (a, b) in zip(q["場面"], places, use):
        L = list(shown(p, a, b))
        ids = np.linspace(.04, .96, 5)*(len(L)-1)
        board.append(dict(name=r["名前"], text=f"{len(L)/fps:.1f}秒\n{r['目的'][:15]}\n{r['目的'][15:30]}", images=[L[int(round(i))] for i in ids]))
    video.board(out/"一覧.png", board, 330, q.get("題", ""))
    return got


def build(instruction, out=None, swap=None, *, check=False, resume=False, only=None, jobs=3, video=True, again=True, say=lambda m: print(m, flush=True)):
    q = plan.load(instruction, swap)
    names = [r["名前"] for r in q["場面"]]
    if only and set(only)-set(names):
        raise plan.Wrong(f"場面 {'・'.join(sorted(set(only)-set(names)))} がありません（{'・'.join(names)}）")
    if check:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="halo_short_") as t:
            return dict(題=q.get("題"), 場面=verify(q, Path(t)), checked=True)
    if not out:
        raise plan.Wrong("--out に結果のフォルダを書いてください")
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()) and not (resume and (out/"短編.json").is_file()):
        raise plan.Wrong("空のフォルダを指定してください。前の結果の続きなら --resume を付けます")
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    verify(q, out)
    home = {r["名前"]: out/"場面"/f"{r['番号']:02}_{r['名前']}" for r in q["場面"] if "続き" not in r}
    places = [home[r.get("続き", r["名前"])] for r in q["場面"]]
    plan.write(out/"短編.json", dict(指示=q["指示"], 題=q.get("題"), 人物=swap or q.get("人物"), 命令=command_line(instruction, swap)))
    todo = []
    for r, at in zip(q["場面"], places):
        if "続き" in r or only and r["名前"] not in only:
            continue
        sign = plan.signature(at)
        old = json.loads((at/"印.json").read_text("utf8")) if (at/"印.json").is_file() else {}
        if resume and old.get("入力") == sign and (not video or old.get("動画")) and (at/"結果/result.json").is_file():
            say(f"{at.name}　入力が同じなので使い回します")
            continue
        (at/"印.json").unlink(missing_ok=True)
        todo.append((q, at, sign, video, again, say))
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        for job in [pool.submit(make, *x) for x in todo]:
            job.result()
    got = None
    if video and not only and all((p/"結果/preview.mp4").is_file() for p in places):
        t = time.time()
        got = join(q, places, out)
        say(f"場面をつなぎました　{got['seconds']}秒　{time.time()-t:.0f}秒")
    r = report.write_up(q, places, out, got, time.time()-start, swap)
    return dict(out=str(out), 動画=None if got is None else got["path"], 報告=str(out/"報告.md"), ok=r["ok"], 場面={s["名前"]: s["判定"] for s in r["場面"]}, checked=True, scope="計算と検査。見た目の採否は動画でLidaが決める")


def verify(q, out):
    """全場面の設計を、解く前に確かめる → [(名前, 秒)]"""
    from ..motion_studio import design
    from .. import film
    rows, bad = [], []
    for r in q["場面"]:
        if "続き" in r:
            continue
        at = plan.place(r, out)
        try:
            _, c, d = design.check(at/"作品", json.loads((at/"設計.json").read_text("utf8")))
            sec = None if d["daily"] or d["battle"] else round(sum(n for _, n in film.shot_frames(c["movie"]["shots"], c["movie"]["fps"]))/c["movie"]["fps"], 2)
            rows.append(dict(名前=r["名前"], 人物=r["人物"], 秒=sec if sec is not None else "解くと決まる"))
        except (ValueError, KeyError, TypeError) as e:
            bad.append(f"場面 {r['番号']} {r['名前']}　{e}")
    if bad:
        raise plan.Wrong("\n".join(bad))
    return rows


def command_line(instruction, swap):
    p = Path(instruction).resolve()
    p = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
    return f"python -m halo short {p}"+(f" --actor {swap}" if swap else "")+" --out <新規フォルダ>"


def command(a):
    if a.compare:
        return report.compare(a.instruction, a.compare)
    return build(a.instruction, a.out, a.actor, check=a.check, resume=a.resume, only=a.only, jobs=a.jobs, video=not a.no_video, again=not a.no_again, say=lambda m: print(m, file=sys.stderr, flush=True))
