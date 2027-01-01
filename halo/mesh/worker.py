# Copyright (c) 2026 Lida
"""網目の計算役。部品を1つずつ受け取り、直す案を返す（repair.Crew が動かす）"""
import pickle, sys, traceback


def main():
    from .flip import calm
    from .repair import one
    out = sys.stdout.buffer; sys.stdout = sys.stderr
    while True:
        try: q = pickle.load(sys.stdin.buffer)
        except EOFError: return
        try: r = (calm if q.get("do") == "calm" else one)(q)
        except Exception: r = traceback.format_exc()[-1500:]
        pickle.dump(r, out, protocol=5); out.flush()


if __name__ == "__main__": main()
