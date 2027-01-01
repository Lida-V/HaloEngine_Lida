# Copyright (c) 2026 Lida
import argparse
import json
import sys

from . import __doc__ as about
from . import run


def _confirm():
    try:
        return input("この結果を保存しますか？「保存」と入力すると書き込みます：").strip() == "保存"
    except (EOFError, KeyboardInterrupt):
        return False


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.repair", description=about, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("project"); p.add_argument("--mend", action="store_true", help="効かない直しを外し、足りない直しを探して書く"); p.add_argument("--dry", action="store_true", help="--mend の結果を書かずに見る"); p.add_argument("--undo", action="store_true", help="--mend を始める前の直しへ戻す")
    p.add_argument("--restore-legacy", action="store_true", help="現在の直しを退避して旧形式の控えを復元する")
    p.add_argument("--ask", action="store_true", help="--mend の結果を確認して、再計算せずに保存する")
    p.add_argument("--only", nargs="+", metavar="種類", help="mesh・bends・expressions のどれか"); p.add_argument("--workers", type=int, default=10); p.add_argument("--minutes", type=float, help="種類ごとに、この分数で止める（省くと最後まで試す。止めると、PCの速さで直る数が変わる）"); a = p.parse_args(argv)
    if a.ask and (not a.mend or a.dry or a.undo or a.restore_legacy):
        p.error("--ask は --mend と一緒に使い、--dry・--undo・--restore-legacy は外してください")
    if a.undo or a.restore_legacy:
        if (a.undo and a.restore_legacy) or a.dry or a.mend or a.only:
            p.error("--undo と --restore-legacy は下見・修正・種類の指定を付けずに単独で使ってください")
        done = run.undo(a.project, restore_legacy=a.restore_legacy)
        print(f"戻しました：{'・'.join(done)}" if done else "直しは、始める前と同じです")
        if a.restore_legacy and done:
            print("復元前の直しに戻すには --undo を使ってください")
        return 0
    r = run.run(a.project, a.mend, a.dry, a.only, a.workers, a.minutes,
                lambda x: print(x, flush=True), confirm=_confirm if a.ask else None)
    if r.get("cancelled"):
        print("保存を中止しました。直し・控え・報告は変更していません。", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in r.items() if k in ("checked", "scope", "mend", "dry", "complete", "not_fixed", "not_tested", "seconds")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    try: sys.exit(main())
    except (OSError, ValueError) as e: print(f"できません：{e}", file=sys.stderr); sys.exit(2)
