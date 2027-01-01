# Copyright (c) 2026 Lida
"""点検の計算役。全部の直しを当てた人物を持ち、「この直しだけを外した形」の列を、姿勢ごとに調べて返す"""
import pickle
import sys
import traceback
from importlib import import_module


class Review:
    """desk：bends か expressions の計算役（全部の直しを当てた形）"""
    def __init__(s, kind, look, body, poses): D = import_module(f"halo.{kind}.worker").Desk; s.kind = kind; s.desk = D(look, body, poses) if kind == "bends" else D(look, poses); s.sets = []

    def do(s, q):
        d = s.desk
        if "sets" in q: s.sets = [(new, d.look.with_parts(new)) for new in q["sets"]]; return True      # 案ごとの、全部当てた形と違う部品だけ
        i = q["pose"]; r = d.look.one(d.poses[i]), [d.changed(new if s.kind == "bends" else set(new), look, i) if new else None for new, look in s.sets]; d.held.clear(); d.first.clear(); return r      # 次の姿勢では使わない形を手放す


def main(src):
    with open(src, "rb") as h: desk = Review(*pickle.load(h))
    out = sys.stdout.buffer; sys.stdout = sys.stderr
    while True:
        try: q = pickle.load(sys.stdin.buffer)
        except EOFError: return
        try: r = desk.do(q)
        except Exception: r = traceback.format_exc()[-1500:]
        pickle.dump(r, out, protocol=5); out.flush()


if __name__ == "__main__": main(sys.argv[1])
