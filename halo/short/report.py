# Copyright (c) 2026 Lida
"""短編の報告。場面ごとに、判定・手直し・補正・残り・未測定・待ち時間・作り直しの一致・再現の命令を1枚にする。"""
import json
import re
from pathlib import Path

from .plan import write

KIND = dict(daily="日常動作", battle="戦闘", dialogue="会話", task="運搬")


def read(p):
    p = Path(p)
    return json.loads(p.read_text("utf8")) if p.is_file() else None


def verdict(r):
    """動きごとの検査の合否 → (合格か None, 種類)"""
    d = r["plan"]
    for k, name in KIND.items():
        if d.get(k):
            got = r.get(k)
            if isinstance(got, dict) and "ok" in got:
                return bool(got["ok"]), name
            return None, name
    if r.get("dance"):
        rows = r["dance"] if isinstance(r["dance"], list) else [r["dance"]]
        return all(x.get("result") == "合格" for x in rows), "踊り"
    return None, "カット"


def edits(r):
    from ..motion_studio.direct import LABEL
    out = []
    for i, e in enumerate(r["plan"].get("edits") or [], 1):
        where = f"{e['beat']}拍目" if "beat" in e else f"{e.get('frame')}コマ"
        out.append(dict(名前=e.get("id", f"e{i}"), 部位=LABEL.get(e.get("part"), e.get("part")), 所=where, 方法=e.get("method", "goal")))
    return out


def scene(row, at):
    out = dict(番号=row["番号"], 名前=row["名前"], 目的=row["目的"], 人物=row["人物"], フォルダ=str(at))
    fail, r = read(at/"失敗.json"), read(at/"結果/result.json")
    if fail or r is None:
        return out | dict(判定="止まった" if fail else "作っていない", 理由=(fail or {}).get("理由"), 止まった段=(fail or {}).get("段"), 秒={}, 手直し=[], 残り=[], 未測定=[])
    ok, kind = verdict(r)
    t, again, twin = read(at/"時間.json") or {}, read(at/"時間_再開.json"), read(at/"照合.json") or dict(結果="未測定")
    out |= dict(種類=kind, 尺=round(r["frames"]/r["fps"], 2), コマ=r["frames"], 判定="合格" if ok else "不合格" if ok is False else "専用の検査なし", 作り直し=twin,
                秒=dict(合計=t.get("秒"), 段=t.get("段", []), 作り直し=None if again is None else again["秒"]), 手直し=edits(r), 残り=list(r["warnings"]))
    fix = {}
    for k, name in (("pierce", "貫通"), ("touch", "接触")):
        if k in r:
            fix[name] = dict(採用=len(r[k].get("steps", [])), 保留=len(r[k].get("blocked", [])), 残り=r["metrics"].get(k+"_left"))
    if "joints" in r:
        fix["関節"] = dict(採用=len(r["joints"].get("steps", [])) if r["joints"].get("applied") else 0, 保留=len(r["joints"].get("blocked", [])))
    out["補正"] = fix
    if isinstance(r.get("battle"), dict) and r["battle"].get("間合い"):
        out["間合い"] = r["battle"]["間合い"]
    miss = list((r.get("audit") or {}).get("not_tested", []))
    miss += [f"{who} の GLB（{x.get('result')}）" for who, x in (r.get("glb") or {}).items() if x.get("result") != "合格"]
    for x in r["dance"] if isinstance(r.get("dance"), list) else []:
        if (x.get("loop") or {}).get("result") == "未測定":
            miss.append("くり返しの継ぎ目（"+x["loop"].get("reason", "")+"）")
    if not fix:
        miss.append("体と服の貫通（補正を選んでいない）")
    out["未測定"] = miss
    out["GLB"] = {who: x.get("result") for who, x in (r.get("glb") or {}).items()}
    mark = read(at/"印.json") or {}
    from .plan import code
    out["前のコードの結果"] = bool(mark) and mark.get("コード") != code()
    return out


def write_up(q, places, out, movie, seconds, swap):
    rows = [scene(r, p) for r, p in zip(q["場面"], places) if "続き" not in r]
    good = lambda s: s["判定"] in ("合格", "専用の検査なし") and s.get("作り直し", {}).get("結果") != "不一致" and all(v == "合格" for v in s.get("GLB", {}).values())
    r = dict(題=q.get("題"), 指示=q["指示"], 人物=swap or q.get("人物"), 尺=None if movie is None else movie["seconds"], かかった秒=round(seconds, 1), 場面=rows, ok=all(good(s) for s in rows), 品質="未確認（見た目はLidaが決める）")
    write(Path(out)/"報告.json", r)
    (Path(out)/"報告.md").write_text(text(r, read(Path(out)/"短編.json")), "utf8")
    return r


def cell(x):
    return str(x).replace("|", "／").replace("\n", " ")


def text(r, head):
    L = [f"# {r['題'] or '短編'}", "", f"人物　{r['人物'] or '場面ごと'}　｜　尺　{r['尺'] or '—'} 秒　｜　全体の待ち時間　{r['かかった秒']} 秒　｜　見た目　{r['品質']}", ""]
    if r["尺"]:
        L += ["[短編の動画](短編.mp4)　｜　[場面の一覧](一覧.png)", ""]
    L += ["| 場面 | 人物 | 種類 | 尺（秒） | 判定 | 手直し | 補正（採用・保留・残り） | 作り直し | 待ち時間（秒） |", "|---|---|---|---:|---|---|---|---|---:|"]
    for s in r["場面"]:
        fix = "　".join(f"{k} {v['採用']}・{v['保留']}・{v.get('残り', '—')}" for k, v in s.get("補正", {}).items()) or "なし"
        L.append("| "+" | ".join(map(cell, (s["名前"], s["人物"], s.get("種類", "—"), s.get("尺", "—"), s["判定"], f"{len(s['手直し'])}件" if s["手直し"] else "なし", fix, s.get("作り直し", {}).get("結果", "—"), s["秒"].get("合計", "—"))))+" |")
    for s in r["場面"]:
        L += ["", f"## {s['番号']}　{s['名前']}", ""]
        if s["目的"]:
            L.append(f"見せたいこと　{s['目的']}")
        if s["判定"] in ("止まった", "作っていない"):
            L.append(f"**{s['判定']}**　{s.get('止まった段') or ''}　{s.get('理由') or ''}")
            continue
        L.append("時間　"+"・".join(f"{a} {b:g}" for a, b in s["秒"]["段"] if b >= .5)+f"　／　作り直し {s['秒']['作り直し'] or '—'}")
        for e in s["手直し"]:
            L.append(f"- 手直し　{e['部位']}　{e['所']}（{e['方法']}）")
        for g in s.get("間合い", []):
            L.append(f"- 間合いを体格から決めた　{g['人物']} の{g['決めた物']}　"+(f"相手まで {g['相手まで_m']} m" if "相手まで_m" in g else f"歩幅 {g['歩幅m']} m"))
        L += [f"- 残り　{w}" for w in s["残り"]] or ["- 残り　なし"]
        L += [f"- 未測定　{'・'.join(s['未測定'])}"] if s["未測定"] else []
        L += [f"- 作り直しの違い　{w}" for w in s["作り直し"].get("違い", [])]
        if s.get("前のコードの結果"):
            L.append("- この場面は、今と違う版のコードで作った結果")
    if head:
        L += ["", "## 再現", "", "```", head["命令"], "```", "", "1場面だけなら `--only 場面の名前`、変えた場面だけなら同じフォルダへ `--resume`。"]
    return "\n".join(L)+"\n"


def kind_of(w):
    """注意の文から、数・人・部位の違いを除いた種類"""
    return re.sub(r"[0-9][0-9.,〜～\-]*", "N", w).split("　")[0][:40]


def compare(a, b):
    """2回の結果を場面ごとに並べる。同じ種類の残りは「再発」、片方だけの物を分ける"""
    x, y = (read(Path(p)/"報告.json") for p in (a, b))
    if x is None or y is None:
        raise ValueError("報告.json のある、短編の結果のフォルダを2つ指定してください")
    P, Q = ({s["名前"]: s for s in r["場面"]} for r in (x, y))
    rows = []
    for n in [*P, *[k for k in Q if k not in P]]:
        p, q = P.get(n), Q.get(n)
        if p is None or q is None:
            rows.append(dict(場面=n, 結果="片方にしかない場面"))
            continue
        A, B = ({kind_of(w) for w in s["残り"]} for s in (p, q))
        rows.append(dict(場面=n, 判定=[p["判定"], q["判定"]], 尺=[p.get("尺"), q.get("尺")], 待ち時間=[p["秒"].get("合計"), q["秒"].get("合計")], 再発=sorted(A & B), 前だけ=sorted(A-B), 後だけ=sorted(B-A)))
    return dict(前=dict(人物=x["人物"], 秒=x["かかった秒"]), 後=dict(人物=y["人物"], 秒=y["かかった秒"]), 場面=rows, checked=True, scope="数値の検査の並べ比べ")
