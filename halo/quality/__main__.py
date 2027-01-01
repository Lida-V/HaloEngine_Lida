# Copyright (c) 2026 Lida
"""python -m halo.quality check <GLB か素体の名前> [--out 場所] [--fast]
python -m halo.quality compare <前> <後> [--region x,y,z,半径] [--out 場所]
終わりの番号：0 最低条件の外れなし、1 外れあり"""
import argparse, sys


def main(a=None):
    sys.stdout.reconfigure(encoding="utf8"); p = argparse.ArgumentParser(prog="halo.quality", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="do", required=True); c = s.add_parser("check"); c.add_argument("target"); c.add_argument("--fast", action="store_true", help="網目だけ見る"); q = s.add_parser("compare"); q.add_argument("before"); q.add_argument("after"); q.add_argument("--region", action="append", help="直す範囲の球 x,y,z,半径（m）")
    for x in (c, q): x.add_argument("--out"); x.add_argument("--no-images", action="store_true")
    a = p.parse_args(a); from . import check, compare, text
    if a.do == "check": r = check(a.target, out=a.out, images=not a.no_images, **(dict(poses=None, expressions=False) if a.fast else {}))
    else: r = compare(a.before, a.after, [dict(p=v[:3], r=v[3]) for v in ([float(x) for x in t.split(",")] for t in a.region)] if a.region else None, out=a.out, images=not a.no_images)
    print(text(r)); print("秒:", r["seconds"]); return int(bool(r["summary"]["minimum_failed"]))


if __name__ == "__main__": sys.exit(main())
