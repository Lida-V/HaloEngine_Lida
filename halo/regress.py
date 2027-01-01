# Copyright (c) 2026 Lida
"""試験をまとめて回す。 python -m halo test

前に合格してから、関わる物（動いた関数・使った定数・開いたファイル・DLL）が変わった試験だけを、何本か並べて回す。何に関わるかは、
試験を回すたびに自動で記録する（core/stages.py の trace。子の処理も追う）。人が書くのは一覧 tests/suite.json だけ。

一覧の1件：{"run": "poly_check.py", "area": "造形", "seconds": 6}
  run      tests の中のファイルと引数          area     分野（--area で絞る）
  seconds  だいたいの秒。長い物から始め、6倍（最低60秒）を過ぎたら止める
  alone    true なら、ほかの試験と重ねない（速さを測る物）
  lock     同じ文字の物どうしは、同時に回さない（同じ作業用ファイルを使う物）
  known    前から通らない理由。不合格でも全体は合格のまま、一覧には残す。通ったら知らせる
  needs    無ければ飛ばすファイルや素体（エンジンのフォルダから見た場所。"Windows:場所" ならその OS だけ）    os  "Windows" など、動く OS"""
import json, os, platform, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .core import anatomy, stages
from .core.geom import ROOT
SUITE, KEEP = ROOT / "tests/suite.json", ROOT / "work/cache/tests"
OLD = {"HALO_DEBUG_SHADER": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}       # 試験は、準備の速い確認用シェーダーで回す


def needs(q, system=None):
    """無ければ飛ばす物。"Windows:場所" と書いた物は、その OS だけで見る"""
    system = system or platform.system(); rows = [n.partition(":") if n.split(":")[0] in ("Windows", "Linux", "Darwin") else ("", "", n) for n in q.get("needs", [])]
    return [n for o, _, n in rows if o in ("", system)]


def suite(path=None):
    """一覧を読む。書き間違いは、どの件かを示して止める"""
    p = Path(path or SUITE); L = json.loads(p.read_text("utf8"))["tests"]; seen = set(); ok = {"run", "area", "seconds", "alone", "lock", "known", "needs", "os", "note"}
    for i, q in enumerate(L):
        at = f"{p.name} の {i + 1} 件目（{q.get('run')}）"
        if set(q) - ok: raise ValueError(f"{at}: 知らない項目 {'・'.join(sorted(set(q) - ok))}")
        if not q.get("run") or not q.get("area"): raise ValueError(f"{at}: run と area が要ります")
        if not (p.parent / q["run"].split()[0]).is_file(): raise ValueError(f"{at}: ファイルがありません")
        if q["run"] in seen: raise ValueError(f"{at}: 同じ物が2件あります")
        seen.add(q["run"])
    return L


def _name(run): return "".join(c if c.isalnum() or c in "-_." else "_" for c in run)


def _now(n):
    """今の中身。コードは単位に分けた物"""
    if n.endswith("/"): return stages.Now(None).look(n)
    return stages._anatomy(n) if n.startswith("halo/") and n.endswith(".py") else stages._file(Path(n) if os.path.isabs(n) else ROOT / n)


def gather(folder, begun, script):
    """試験 script の処理と、子の処理の記録をまとめる → ({物: 印}, 使い回せない理由)"""
    F = sorted(Path(folder).glob("*.start")); J = [json.loads(f.with_suffix(".json").read_text("utf8")) for f in F if f.with_suffix(".json").is_file()]
    if not F: return {}, "halo を読み込まない試験なので、何に関わるかが分からない"
    if len(J) < len(F): return {}, "途中で終わった処理があり、記録が足りない"
    files, wrote, start, out = {stages.short(script)}, set(), set(), {}       # 試験そのものは、記録を始める前に開かれている
    for q in J:
        files |= {stages.short(f) for f in q["files"]} | {(stages.short(d) or "") + "/" for d in q["dirs"]}; wrote |= {stages.short(f) for f in q["wrote"]}; start |= {tuple(u) for u in q["units"]}
        for f, name in q["code"]:
            n = stages.short(f)
            if n and n.startswith("halo/"): a = _now(n); start.add((n, anatomy.unit(name, a) if isinstance(a, dict) else anatomy.ALL))
            elif n and not os.path.isabs(n): files.add(n)
    if any(n == "halo/core/render.py" for n, _ in start): files |= {f"engine/{f.name}" for f in (ROOT / "engine").glob("*.hlsl")}      # 描画の DLL が、自分で開く
    for n in files - wrote:
        if not n or n == "/" or os.path.isabs(n) or n.startswith(("work/cache/", ".git/")) or n.endswith((".pyc", "__pycache__/")) or (n.startswith("halo/") and n.endswith((".py", "/"))) or n == "halo/" or n.rstrip("/") in {str(Path(w).parent).replace("\\", "/") for w in wrote if w}: continue
        out[n] = _now(n)
    for n, u in sorted(anatomy.reach(start, lambda n: a if isinstance(a := _now(n), dict) else None, stages._exists)):
        a = _now(n); q = out.setdefault(n, {} if isinstance(a, dict) else a)
        if isinstance(q, dict): q[u] = a[u][0] if u in a else None
    late = [n for n in out if not n.endswith("/") and (ROOT / n).is_file() and (ROOT / n).stat().st_mtime > begun]
    return out, f"回している間に書き換わった物がある：{'・'.join(late[:4])}" if late else None


def changed(deps):
    """前の記録から変わった物の一覧。コードは「ファイル の 関数」"""
    out = []
    for n, was in deps.items():
        now = _now(n)
        if stages._same(now, was): continue
        if isinstance(was, dict) and isinstance(now, dict): out += [f"{n} の {u.lstrip('=') or '本文'}" for u, v in was.items() if (now[u][0] if u in now else None) != v]
        else: out.append(n)
    return out


def last(run):
    try: return json.loads((KEEP / f"{_name(run)}.json").read_text("utf8"))
    except (OSError, ValueError): return None


def busy(wait=.4):
    """今の CPU の混み具合（0〜1）。分からなければ 0"""
    try:
        if os.name == "nt":
            import ctypes
            def read(): v = [ctypes.c_ulonglong() for _ in range(3)]; ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, v)); return [x.value for x in v]
            a = read(); time.sleep(wait); b = read(); i, k, u = (y - x for x, y in zip(a, b)); return 1 - i / max(k + u, 1)
        if sys.platform == "darwin":                         # Mac の平均負荷は、CPU に空きがあっても1を超えたままになる。使った時間から求める
            import ctypes
            lib = ctypes.CDLL(None); lib.mach_host_self.restype = ctypes.c_uint; host = ctypes.c_uint(lib.mach_host_self())
            def read():
                v = (ctypes.c_uint * 4)()                    # 利用者・システム・空き・低優先
                if lib.host_statistics(host, 3, v, ctypes.byref(ctypes.c_uint(4))): raise OSError("CPUの使用時間を読めません")
                return list(v)
            a = read(); time.sleep(wait); b = read(); d = [(y - x) % 2 ** 32 for x, y in zip(a, b)]; return 1 - d[2] / max(sum(d), 1)
        return min(1., os.getloadavg()[0] / (os.cpu_count() or 1))
    except (OSError, AttributeError): return 0.


def one(q, tests=None):
    """1本を回して、結果を残す"""
    run = q["run"]; a = run.split(); box = Path(tempfile.mkdtemp(prefix="halo_test_")); begun = time.time(); limit = max(60., 6 * q.get("seconds", 60)); log = KEEP / f"{_name(run)}.txt"; KEEP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **OLD, HALO_TRACE=str(box)); cmd = [sys.executable, "-W", "ignore", str(Path(tests or SUITE.parent) / a[0]), *a[1:]]
    with open(log, "wb") as f:
        p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try: code = p.wait(limit)
        except subprocess.TimeoutExpired:
            if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)      # 自分が起こした試験と、その子だけ
            p.kill(); p.wait(); code = None
    sec = time.time() - begun; tail = [l for l in log.read_text("utf8", errors="replace").split("\n") if l.strip()][-12:]
    deps, why = gather(box, begun, cmd[3]) if code == 0 else ({}, None); shutil.rmtree(box, ignore_errors=True); was = last(run) or {}
    r = dict(run=run, ok=code == 0, code=code, seconds=round(sec, 1), when=time.strftime("%Y-%m-%d %H:%M"), tail=tail)
    if code is None: r["why"] = f"{limit:.0f}秒で終わらないので止めた"
    if code == 0: r |= dict(deps=deps, **({"again": why} if why else {}))
    else: r |= dict(deps=was.get("deps", {}), passed=was.get("when") if was.get("ok") else was.get("passed"), suspects=changed(was["deps"])[:40] if was.get("deps") else None)
    (KEEP / f"{_name(run)}.json").write_text(json.dumps(r, ensure_ascii=False), "utf8"); return r


def pick(L, names=(), area=None):
    """名前の一部か分野で選ぶ"""
    lost = [n for n in names if not any(n in q["run"] for q in L)]
    if lost: raise ValueError(f"一覧に無い名前です：{'・'.join(lost)}。一覧は python -m halo test --list、足すときは tests/suite.json")
    out = [q for q in L if (not names or any(n in q["run"] for n in names)) and (not area or q["area"] in area)]
    if not out: raise ValueError(f"当てはまる試験がありません。分野は {'・'.join(dict.fromkeys(q['area'] for q in L))}")
    return out


FIRST_RELEASE = (
    "eng_vs09_resume.py --save-only", "eng_gr01_save.py", "eng_ap_pictures.py",
    "eng_os10.py update", "eng_release_audit.py safety", "eng_os02.py results",
    "eng_os06_app.py", "eng_os09_export.py", "eng_os01.py --temporary",
)


def _first_release(rows):
    """部分一致だと同名の描画や配布ビルドも選んでしまう。引数まで一致させる。"""
    by_run = {q["run"]: q for q in rows}
    missing = [name for name in FIRST_RELEASE if name not in by_run]
    if missing:
        raise ValueError("初版の軽量試験が一覧にありません：" + "・".join(missing))
    return [by_run[name] for name in FIRST_RELEASE]


def plan(L, every=False):
    """→ (回す物, 前の合格を使う物, 飛ばす物と理由)"""
    run, keep, skip = [], [], []
    for q in L:
        miss = [n for n in needs(q) if not (ROOT / n).exists()]
        if q.get("os") and platform.system() not in q["os"]: skip.append((q, f"{q['os']} だけで動く")); continue
        if miss: skip.append((q, f"{'・'.join(miss)} がありません")); continue
        w = last(q["run"]); (keep if not every and w and w["ok"] and w.get("deps") and not w.get("again") and not changed(w["deps"]) else run).append(q)
    return run, keep, skip


def go(names=(), area=None, every=False, jobs=None, path=None, say=None, *, first_release=False):
    """初版は全件実行・合格が必要。通常は既知の物を除いて不合格が無ければ合格。"""
    t0 = time.time(); say = say or (lambda m: print(m, file=sys.stderr, flush=True))
    if first_release:
        if names or area or every:
            raise ValueError("--first-release は名前・--area・--all と一緒に指定できません")
        L = _first_release(suite(path))
        jobs = 1 if jobs is None else jobs
        if jobs < 1:
            raise ValueError("--jobs は1以上を指定してください")
    else:
        L = pick(suite(path), names, area)
    run, keep, skip = plan(L, first_release or every or bool(names))
    n = jobs or max(2, min(6, (os.cpu_count() or 4) // 5)); tests = Path(path).parent if path else None
    say(f"{len(L)}本のうち {len(run)}本を回す（{len(keep)}本は、関わる物が前の合格から変わっていない。飛ばす {len(skip)}本）。同時に {n}本まで"); locks, gate, R, done, live = {}, threading.Lock(), [], [0], [0]
    def enter(calm):
        with gate: ok = calm or not live[0]; live[0] += ok; return ok
    def work(q):
        while not enter(n == 1 or busy() <= .92 or time.time() - t0 > 1800): time.sleep(2)      # ほかの仕事で埋まっている間は、増やさない。自分の試験が動いていなければ1本は進める
        try:
            with locks.setdefault(q.get("lock", q["run"]), threading.Lock()): r = one(q, tests)
        finally:
            with gate: live[0] -= 1
        r["known"] = q.get("known"); r["area"] = q["area"]
        with gate: done[0] += 1; R.append(r); say(f"[{done[0]}/{len(run)}] {'合格' if r['ok'] else '既知の不合格' if r['known'] else '不合格'} {q['run']} {r['seconds']:.0f}秒" + ("" if r["ok"] else f"  {r.get('why') or (r['tail'] or [''])[-1][:140]}"))
    order = sorted((q for q in run if not q.get("alone")), key=lambda q: -q.get("seconds", 60))
    with ThreadPoolExecutor(n) as E: list(E.map(work, order))
    for q in (q for q in run if q.get("alone")): work(q)
    bad = [r for r in R if not r["ok"] and not r["known"]]; brief = lambda r: dict(run=r["run"], area=r["area"], why=r.get("why") or (r["tail"] or [""])[-1][:300], passed=r.get("passed"), changed=(r.get("suspects") or [])[:12], log=str(KEEP / f"{_name(r['run'])}.txt"))
    ok = len(R) == len(L) and all(r["ok"] for r in R) if first_release else not bad
    return dict(ok=ok, failed=[brief(r) for r in bad], known=[dict(run=r["run"], reason=r["known"]) for r in R if not r["ok"] and r["known"]], fixed=[r["run"] for r in R if r["ok"] and r["known"]],
                ran=len(R), passed=sum(r["ok"] for r in R), unchanged=len(keep), skipped=[dict(run=q["run"], why=w) for q, w in skip], always=[dict(run=r["run"], why=r["again"]) for r in R if r.get("again")], seconds=round(time.time() - t0, 1))


def table(path=None, *, first_release=False):
    """一覧と、前の結果"""
    rows = suite(path)
    if first_release:
        rows = _first_release(rows)
    return [dict(run=q["run"], area=q["area"], seconds=(w or {}).get("seconds", q.get("seconds")), last=None if not w else ("合格" if w["ok"] else "不合格") + " " + w["when"], known=q.get("known")) for q in rows for w in [last(q["run"])]]


if __name__ == "__main__":
    import argparse
    sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8"); a = argparse.ArgumentParser(); a.add_argument("names", nargs="*"); a.add_argument("--area", nargs="+"); a.add_argument("--all", action="store_true"); a.add_argument("--jobs", type=int); a.add_argument("--list", action="store_true"); a.add_argument("--suite"); a = a.parse_args()
    r = table(a.suite) if a.list else go(a.names, a.area, a.all, a.jobs, a.suite); print(json.dumps(r, ensure_ascii=False, indent=1)); sys.exit(0 if a.list or r["ok"] else 1)
