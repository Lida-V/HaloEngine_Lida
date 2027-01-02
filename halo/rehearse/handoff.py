# Copyright (c) 2026 Lida
"""動作検査の結果（run.person の戻り値）から、次のセッションへ渡す下書きを作る。完了・承認は判定しない。標準ライブラリだけで動く"""
import math
import re
import unicodedata

OK, WARN, BAD, KEPT, ODD = "合格", "注意", "要修正", "認めた", "状態不明"      # run.py と同じ言葉。run は重いので読み込まない
RANK = {BAD: 0, ODD: 1, WARN: 2, KEPT: 3, OK: 4}
UNKNOWN, BLANK, MOST = "未確認", "（未記入）", 40
STILL = ("曲げ", "服の曲げ", "力", "足もと", "肌の揺れ", "服の裂け")      # コマをいつも 0 と書く検査
NOW, PAST, VAGUE = "今回", "過去", "今回か過去か不明"


def _clean(x):
    """改行・制御文字・向きを変える文字を空白に、UTF-8 で書けない文字を置き換える"""
    return "".join("\ufffd" if (c := unicodedata.category(ch)) == "Cs" else " " if c in ("Cc", "Cf", "Zl", "Zp") else ch for ch in str(x))


def _text(x, none=UNKNOWN):
    """1行の文字にし、Markdown・HTML・自動リンクとして働く記号を無効にする"""
    t = "" if x is None else " ".join(_clean(x).split())
    return re.sub(r"(?i)\bwww\.", lambda m: m[0][:-1] + "\\.", re.sub(r"([\\`*_\[\]<>|~&#!$@])", r"\\\1", t).replace("://", "\\://")) if t else none


def _path(x):
    """場所は、そのまま写せるように、中身より長い囲みのコードにする"""
    t = "" if x is None else _clean(x)
    if not t.strip(): return UNKNOWN
    q = "`" * (max(map(len, re.findall("`+", t)), default=0) + 1); s = " " if t[0] in " `" or t[-1] in " `" else ""
    return f"{q}{s}{t}{s}{q}"


def _number(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _list(x): return list(x) if isinstance(x, (list, tuple)) else None


def _names(L, empty): return UNKNOWN + "（記録がない）" if L is None else "・".join(map(_text, L)) or empty


def _state(q): s = q.get("state"); return s if isinstance(s, str) and s in RANK else ODD


def _origin(q, done, moves, left):
    """今回の結果か、run.person が前の記録から残した結果か"""
    c = q.get("check")
    if done is None or not c: return VAGUE
    if c not in done and not (c == "足もと" and "力" in done): return PAST
    if left is None: return VAGUE
    if left and (moves is None or q.get("motion") not in moves): return VAGUE if c == "構造" or moves is None else PAST      # 動きを選んだ回。構造は今回と過去の両方が残りうる
    return NOW


def _value(q):
    if not _number(q.get("value")): return f"{UNKNOWN}（値がないか、数でない）"
    return f"{q['value']:.10g} " + _text(q.get("unit"), "（単位の記載なし）")


def _item(i, q, origin):
    f = q.get("frame"); parts = _text(q.get("part")) + (f"　相手・場所：{_text(q['other'])}" if q.get("other") else ""); s = _state(q)
    out = [f"{i}. **{s}** {_text(q.get('check'))}／{_text(q.get('what'))}：{_value(q)}" + ("" if origin == NOW else f"（{origin}の結果。今回は{UNKNOWN}）" if origin == PAST else f"（{origin}）"),
           f"   - 動き：{_text(q.get('motion'))}　コマ：{f'{f:g}' if _number(f) else UNKNOWN}　部品：{parts}"]
    if s == ODD: out.append(f"   - 記録の状態：{_text(q.get('state'))}")
    if q.get("text"): out.append(f"   - 内容：{_text(q['text'])}")
    if s == KEPT: out.append(f"   - 認めた理由：{_text(q.get('why'), UNKNOWN + '（記載なし）')}")
    else: out += [f"   - 直す所の候補：{_text(x.get('file'))}　{_text(x.get('how'))}" for x in _list(q.get("fix")) or [] if isinstance(x, dict)]
    return out


def _items(L, empty):
    out = [s for i, (q, o) in enumerate(L[:MOST], 1) for s in _item(i, q, o)] or [f"- {empty}"]
    return out + ([""] + [f"ほか {len(L) - MOST}件は省略。検査の記録を見る。"] if len(L) > MOST else [])


def _pictures(r):
    out = []; P = r.get("図")
    if isinstance(P, dict) and P:
        for m, v in P.items(): v = [*(_list(v) or [v]), None, None]; out.append(f"- {_text(m)}　図：{_path(v[0])}　動画：{_path(v[1]) if v[1] else 'なし（記録がない）'}")
    else: out.append(f"- 全身の図・動画：{UNKNOWN}（記録がない）")
    return out + [f"- 寄り：{_path(r['寄り']) if r.get('寄り') else UNKNOWN + '（記録がない）'}", "- ファイルがあるか、今の形で描いた物かは、この下書きでは確かめていない。"]


def render(report, part, *, partial=False) -> str:
    """run.person の戻り値と部位の名前 → 日本語 Markdown の下書き。partial は、検査や動きを選んで流したときに True"""
    r = report if isinstance(report, dict) else {}; done, moves, left, raw = (_list(r.get(k)) for k in ("確かめた", "動き", "残り", "found")); good = [q for q in raw or [] if isinstance(q, dict)]; broken = len(raw or []) - len(good)
    L = [(q, _origin(q, done, moves, left)) for q in good]; L.sort(key=lambda x: (RANK[_state(x[0])], -x[0]["value"] if _number(x[0].get("value")) else -math.inf))
    todo = [x for x in L if _state(x[0]) in (BAD, WARN, ODD)]; kept = [x for x in L if _state(x[0]) == KEPT]; count = {o: [x for x in L if x[1] == o] for o in (NOW, PAST, VAGUE)}
    seen = [q for q, o in L if o != PAST]; quiet = [c for c in done or [] if not any(q.get("check") == c for q in seen)]; still = [m for m in moves or [] if not any(q.get("motion") == m for q in seen)]

    doubt = []
    if partial: doubt.append("部分検査として渡された。流していない検査・動きは未確認。")
    if left: doubt.append(f"動きを選んだ部分検査。全体で確かめ直す検査：{_names(left, '')}")
    if not partial and not left: doubt.append("段の全検査を流したかは、この記録だけでは未確認。")
    if count[PAST]: doubt.append(f"過去の結果が {len(count[PAST])}件混ざっている。今の形での結果は未確認。")
    if count[VAGUE]: doubt.append(f"今回か過去か区別できない結果が {len(count[VAGUE])}件ある。")
    if gone := [k for k in ("作品", "段", "時刻", "確かめた", "動き", "残り", "found") if r.get(k) is None or r.get(k) == ""]: doubt.append(f"記録に欠けている項目：{'・'.join(gone)}")
    if not raw: doubt.append("検査結果が空か、読めない。合格とは扱わない。")
    if broken: doubt.append(f"読めない結果が {broken}件ある。件数と残件に入れていない。")
    if quiet: doubt.append(f"今回の結果がない検査：{_names(quiet, '')}（対象なし・省略・問題なしを区別できない）")
    if still: doubt.append(f"今回の結果がない動き：{_names(still, '')}")
    doubt.append("変更がないとき、検査は前回の記録をそのまま返す。時刻が今回の作業の後かを見る。")

    def tally(name, X): return f"- {name}：" + "・".join(f"{k} {sum(_state(q) == k for q, _ in X)}件" for k in RANK)
    total = [tally("合計" if count[PAST] or count[VAGUE] else "今回", L)] if L else [f"- {UNKNOWN}（読める結果が0件。合格ではない）"]
    if count[PAST] or count[VAGUE]: total += [tally(o, X) for o, X in count.items() if X]

    again = {}
    for q, _ in todo: again.setdefault(_text(q.get("check")), {})[_text(q.get("motion"))] = 1
    after = [f"- 直した後に確かめ直す：{c}（動き：{'・'.join(m)}）" for c, m in again.items()]
    if partial or left or count[PAST] or count[VAGUE] or not raw or broken or gone: after.append("- 未確認の範囲を、同じ段の全検査（--all）で確かめる。")
    if quiet or still: after.append("- 結果がない検査・動きの理由を確かめる。")

    # 全体の上位40件から漏れる部位にも、独立した内訳を残す。
    term = str(part).strip().casefold()
    focused = [(q, origin) for q, origin in L if term and any(
        term in str(q.get(field) or "").casefold() for field in ("part", "other"))]
    details = [item for item in focused if _state(item[0]) in (BAD, WARN, ODD)]
    focus = [f"部品名・相手欄の部分一致 {len(focused)}件。表記の異なる結果は全体欄で確認する。"]
    if focused:
        focus.append(tally("内訳", focused))
        focus.extend(_items(details, "該当する記録に残件なし。目視と検査範囲の確認が必要。"))
    else:
        focus.append("該当部位は未確認。部品名の表記を確認する。")
    remain = _items(todo, "記録の中に、要修正・注意・状態不明はない。未確認の範囲は上を見る。" if L else f"{UNKNOWN}（読める結果がない）")
    if todo: remain += ["", "順番は状態、次に値の大きさ。単位が違う値どうしの大小は、悪さの比較にならない。"]
    if any(q.get("check") in STILL and q.get("frame") == 0 for q, _ in todo + kept): remain += ["", "曲げ・力・足もと・肌の揺れなどの 0コマは決まった値で、起きた時点ではない。"]
    out = [f"# 引継の下書き：{_text(r.get('作品'))}／{_text(part)}", "", "全体の集計と担当部位の内訳を併記。「今回」は記録時点を指す。値は計算による検査値で、完了・承認は判定していない。", "",
           f"- 作品：{_text(r.get('作品'))}", f"- 部位：{_text(part)}", f"- 段：{_text(r.get('段'))}", f"- 検査の時刻：{_text(r.get('時刻'))}", "",
           "## 検査範囲", "", f"- 確かめた検査：{_names(done, UNKNOWN + '（空）')}", f"- 流した動き：{_names(moves, UNKNOWN + '（空）')}", "- 結果は記録にある人物全体の分。部位では絞っていない。", "",
           "## 未確認・注意", "", *(f"- {x}" for x in doubt), "", "## 結果件数", "", *total, "", "「認めた」は見て許した件で、「合格」とは別に数える。", "",
           "## 担当部位の内訳", "", *focus, "", "## 残件（悪い順）", "", *remain, "", "## 認めた件（合格ではない）", "", *_items(kept, "記録にない。" if L else UNKNOWN), "",
           "## 図・動画の場所", "", *_pictures(r), "", "## 次の検査", "", *(after or ["- 記録から挙がる項目はない。目視は別に行う。"]), f"- 追記：{BLANK}", "",
           "## 手記", "", *(f"- {k}：{BLANK}" for k in ("目視（図と動画で気付いた所）", "変更点", "利用者の承認（日時・返事）", "次の部位"))]
    return "\n".join(out) + "\n"


def draft(folder, stage, part, report_path=None):
    """保存済みの動作検査を読む。検査・描画・承認は行わない。"""
    import json
    from pathlib import Path
    from . import link

    root = Path(__file__).resolve().parents[2]
    folder = Path(folder).resolve()
    if stage not in link.STAGES:
        raise ValueError("検査段が不明です")
    if not (folder / "project.json").is_file() or not part.strip():
        raise ValueError("作品フォルダと部位を指定してください")
    path = Path(report_path) if report_path else root / "work/rehearse" / folder.name / stage / "last.json"
    report = json.loads(path.read_text("utf-8-sig"))
    if not isinstance(report, dict) or report.get("作品") != folder.name or report.get("段") != stage:
        raise ValueError("作品名または検査段が一致しません")
    if not isinstance(report.get("found"), list) or not all(isinstance(x, dict) for x in report["found"]):
        raise ValueError("検査結果の形式を確認してください")
    reasons = []
    # 同名の外部作品や設定変更の後に古い結果を現行版の実測として扱わない。
    if report.get("stamps") != link.stamps(folder):
        reasons.append("作品設定が異なるか、記録がありません")
    if report.get("計算") != link.code(root):
        reasons.append("計算処理が異なるか、記録がありません")
    checks = report.get("確かめた")
    if not isinstance(checks, list) or not all(isinstance(c, str) for c in checks) or set(checks) != set(link.STAGES[stage]) or report.get("残り") != []:
        reasons.append("検査範囲が部分的または不明です")
    if reasons:
        warning = "> **要再検査**　" + "。".join(reasons) + "。以下は過去の記録です。\n\n"
    else:
        warning = ""
    return warning + render(report, part, partial=bool(reasons))


def main(argv=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="保存済みの動作検査から部位別の引継下書きを作成")
    parser.add_argument("project", type=Path, help="project.json のあるフォルダ")
    parser.add_argument("--stage", choices=("体", "服"), required=True)
    parser.add_argument("--part", required=True, help="今回の担当部位。部品名・相手欄を部分一致で検索")
    parser.add_argument("--report", type=Path, help="別の場所にある last.json")
    parser.add_argument("--out", type=Path, help="新規の .md ファイル。省略時は画面表示")
    args = parser.parse_args(argv)
    try:
        text = draft(args.project, args.stage, args.part, args.report)
        if args.out is None:
            print(text)
        else:
            if args.out.suffix.lower() != ".md":
                raise ValueError("保存先は新規の .md ファイルを指定してください")
            with args.out.open("x", encoding="utf8") as dest:
                dest.write(text)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
