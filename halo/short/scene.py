# Copyright (c) 2026 Lida
"""短編の1場面を、別のプロセスで作る。

  python -m halo.short.scene <場面のフォルダ> [--video]      設計.json から計算・補正・検査・出力 → 結果/
  python -m halo.short.scene <場面のフォルダ> --again         結果/plan.json（保存した設計）から作り直す → 再開/

段ごとの秒は 時間.json（再開は 時間_再開.json）、止まった理由は 失敗.json。
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

from .plan import write


def work(at, video=False, again=False):
    at = Path(at).resolve()
    name = "再開" if again else "結果"
    out = at/name
    note = at/("時間_再開.json" if again else "時間.json")
    fail = at/("失敗_再開.json" if again else "失敗.json")
    for p in (note, fail):
        p.unlink(missing_ok=True)
    if out.exists():                                # この場面のフォルダは短編の結果の中だけに作る。前の回の物だけを片付ける
        shutil.rmtree(out)
    start = last = time.time()
    rows = [["準備", 0.]]

    def say(text):
        nonlocal last
        now = time.time()
        rows[-1][1] = round(now-last, 2)
        rows.append([text, 0.])
        last = now
        print(f"{now-start:7.1f}秒　{text}", flush=True)
    if again:
        os.environ["HALO_FRESH"] = "1"              # 照合の回は、貫通の補正を使い回さずに計算する
    try:
        from ..motion_studio import session
        d = json.loads(((at/"結果/plan.json") if again else (at/"設計.json")).read_text("utf8"))
        d.update(video=video and not again, views=False, glb=True)
        r = session.run(at/"作品", d, out, say)
        rows[-1][1] = round(time.time()-last, 2)
        write(note, dict(秒=round(time.time()-start, 1), 段=rows, コマ=r["frames"], fps=r["fps"]))
        return 0
    except Exception as e:
        rows[-1][1] = round(time.time()-last, 2)
        kind = "指示" if isinstance(e, ValueError) else "エンジン"
        write(fail, dict(理由=str(e) or type(e).__name__, 種類=kind, 段=rows[-1][0], 秒=round(time.time()-start, 1), 詳細=traceback.format_exc()[-3000:]))
        print(f"止まりました（{rows[-1][0]}）　{e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("scene")
    a.add_argument("--video", action="store_true")
    a.add_argument("--again", action="store_true")
    v = a.parse_args()
    sys.exit(work(v.scene, v.video, v.again))
