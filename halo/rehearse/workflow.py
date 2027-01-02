"""部位別の下見と全件再検証。通常の差分検査の履歴とは分けて保存する。"""
import hashlib
import json
from pathlib import Path
import sys
import time

from . import link, run
from .coverage import gaps

FOCUS = {
    "股関節": "前後の開脚 左右の開脚 ハト 合せき あぐら 深いしゃがみ",
    "腰": "コブラ ラクダ ブリッジ 寝て腰をひねる",
    "背中": "鋤 開脚して前屈 立って前屈 三角でひねる",
    "肩": "合掌 背中で手をつなぐ 腕を前でからめる 肩を外へ回しきる",
    "膝": "正座 割座 深いしゃがみ ひざを抱える",
    "手": "手首を手のひら側へ折る 手首を甲側へ反らす 指を反らす 固く握って手首を折る",
    "足": "つま先立ちで伸びる 足首を伸ばして指を丸める 足首と指を反らす",
    "首": "首を後ろへ反らす 首を横へ倒してひねる",
}


def options(p):
    p.add_argument("--pose", choices=("focus", "full", "retry", "status", "review"),
                   help="重点・全件・再試験・残件・目視記録。--stage 体 または 服 を指定")
    p.add_argument("--focus", nargs="+", choices=FOCUS, help="重点部位（複数可）")
    p.add_argument("--review", help="今回の目視記録JSON")


def expected(stage):
    return list(dict.fromkeys([*link.motions(link.STAGES[stage]), *link.LIMITS]))


def signature(folder):
    from .. import notes
    stamps = {k: v for k, v in notes.stamps(folder).items() if k != "rehearse.json"}
    data = [stamps, link.stamps(folder), link.code(run.ROOT), run.accepted(folder)]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def location(folder, stage):
    return run.HOME / "poses" / hashlib.sha256(str(folder).encode()).hexdigest()[:16] / stage


def targets(r):
    # 構造・49姿勢の曲げなど、動画の名前に含まれない警告も残す。
    return list(dict.fromkeys([*r.get("対象", []), *(
        q.get("motion", "不明") for q in r.get("found", []) if q.get("state") in (run.WARN, run.BAD))]))


def missing(r):
    def exists(p):
        try:
            return bool(p and Path(p).is_file() and Path(p).stat().st_size > 0)
        except (OSError, ValueError, TypeError):
            return False
    return [m for m in r["対象"] if m not in r["動きの秒"]
            or not isinstance(r["図"].get(m), (list, tuple)) or len(r["図"][m]) != 2 or not all(map(exists, r["図"][m]))]


def record(r, data):
    if not isinstance(data, dict) or data.get("回") != r["回"] or not data.get("目視"):
        raise ValueError("今回の回番号と目視記録を指定してください")
    if not isinstance(data["目視"], dict):
        raise ValueError("目視は動き名ごとの辞書です")
    absent = set(missing(r))
    for name, item in data["目視"].items():
        if name not in targets(r) or name in absent:
            raise ValueError(f"{name} は未実施か図・動画がありません")
        if (not isinstance(item, dict) or item.get("判定") not in ("確認済", "要修正")
                or not isinstance(item.get("所見"), str) or not item["所見"].strip()):
            raise ValueError(f"{name} の判定と具体的な所見が必要です")
        if r["目視"].get(name, {}).get("判定") == "要修正" and item["判定"] != "要修正":
            raise ValueError(f"{name} は修正後に再試験してください")
    r["目視"].update(data["目視"])


def status(r, stage, sig):
    current = r.get("版") == sig
    full = current and r.get("範囲") == "full" and r.get("対象") == expected(stage)
    errors = gaps(r, expected(stage)) if current and r.get("範囲") == "full" else {}
    seen = r.get("目視") if current and isinstance(r.get("目視"), dict) else {}
    def field(key, kind):
        value = r.get(key)
        return value if isinstance(value, kind) else kind()

    if full:
        if r.get("段") != stage:
            errors["段の不一致"] = [stage]
        if field("確かめた", list) != list(link.STAGES[stage]) or r.get("残り") != []:
            errors["検査項目の不足"] = list(link.STAGES[stage])
        if not field("found", list):
            errors["検査結果なし"] = ["found"]
    findings = [q for q in field("found", list) if isinstance(q, dict)]
    valid = dict(r, found=findings, 対象=[m for m in field("対象", list) if isinstance(m, str)],
                 動きの秒=field("動きの秒", dict), 図=field("図", dict))
    absent = missing(valid) if current else []
    remaining = [m for m in expected(stage) if not current or m not in valid["対象"] or m in absent]
    unseen = [m for m in targets(valid) if m not in seen] if current else []
    for key in ("目視の空欄", "判定が不正", "所見の欠落"):
        unseen.extend(m for m in errors.get(key, []) if m not in unseen)
    bad = [q for q in findings if q.get("state") == run.BAD]
    issues = list(dict.fromkeys([q.get("motion", "不明") for q in bad] +
                                [m for m, v in seen.items() if isinstance(v, dict) and v.get("判定") == "要修正"]))
    data_errors = errors.keys() - {"目視の空欄", "所見の欠落", "判定が不正"}
    if not current:
        step = "版が変わりました。修正箇所を再試験後、full" if r else "focus または full"
    elif absent:
        step = "不足を再出力し、全件を再検証"
    elif data_errors:
        step = "記録の不整合を確認して full"
    elif issues:
        step = "修正 → retry → full"
    elif unseen or errors:
        step = "図と動画、注意箇所を確認して review"
    elif not full:
        step = "full"
    else:
        step = "利用者に体の承認を依頼" if stage == "体" else "着衣の検証結果を報告"
    return dict(段=stage, 回=r.get("回"), 現行版=current, 全件実施=full and not (absent or data_errors),
                全件数=len(expected(stage)), 未実施または出力不足=remaining, 今回の対象=r.get("対象", []), 不足=absent,
                未目視=unseen, 要修正=issues, 注意件数=sum(q.get("state") == run.WARN for q in findings), 記録の不備=errors,
                検証完了=full and not (absent or unseen or issues or errors), 次=step)


def preflight(folder):
    """全件の最後に実行する軟体検査の依存を、重い計算の前に確認する。"""
    source = folder / "softbody.json"
    if not source.is_file():
        return
    config = json.loads(source.read_text("utf-8-sig"))
    if config.get("enabled", True) and any(
            isinstance(opt, dict) and isinstance(opt.get("chest"), dict)
            for opt in config.get("fit", {}).values()):
        from ..softbody.chest import library
        library()


def main(a, p):
    from .. import notes
    if (not a.stage or not a.pose or a.case or a.check or a.motion or a.sheet or a.movie
            or a.all or a.ok_body is not None or a.ask or a.list is not None
            or bool(a.focus) != (a.pose == "focus") or bool(a.review) != (a.pose == "review")):
        p.error("--stage と --pose を指定。focus は --focus 部位、review は --review 記録.json が必要。検査・出力は自動選択")
    folder = notes.folder_of(a.target)
    stage = run.gate(folder, a.stage)
    home = location(folder, stage)
    latest = home / "latest.json"
    pending = home / "running.json"
    r = json.loads(latest.read_text("utf8")) if latest.exists() else {}
    sig = signature(folder)
    if pending.exists() and a.pose in ("review", "status"):
        print(json.dumps(dict(検証完了=False, 次="実行中または中断。終了を確認し、同じ指定で再実行",
                              実行=json.loads(pending.read_text("utf8"))), ensure_ascii=False))
        return 1
    if a.pose == "review":
        if r.get("版") != sig:
            p.error("現行版の検査が必要です")
        try:
            record(r, json.loads(Path(a.review).read_text("utf-8-sig")))
        except (OSError, ValueError) as e:
            p.error(str(e))
        run.write(home / r["回"] / "result.json", r)
        run.write(latest, r)
    elif a.pose != "status":
        motions = None
        if a.focus:
            motions = list(dict.fromkeys(m for k in a.focus for m in FOCUS[k].split()))
        if a.pose == "retry":
            if not r:
                p.error("先に focus または full を実行してください")
            motions = r["対象"] if r["範囲"] != "full" else None
        if motions is None:
            preflight(folder)
        number = str(time.time_ns())
        out = home / number
        out.mkdir(parents=True)
        run.write(pending, dict(回=number, 対象=motions or expected(stage)))
        result = run.person(folder, motions=motions, every=True, workers=a.workers, build=True,
                            sheet=out, movie=True, stage=stage, home=out, save=False, audit=True,
                            say=lambda msg: print(msg, file=sys.stderr, flush=True))
        if signature(folder) != sig:
            p.error("検査中に設定が変わりました。再実行してください")
        scope = "full" if motions is None else "focus"
        result.update(回=number, 版=sig, 範囲=scope, 対象=motions or expected(stage), 目視={})
        previous = home / ("full.json" if not motions else "focus.json")
        if previous.exists():
            before = json.loads(previous.read_text("utf8"))
            if before["対象"] == result["対象"]:
                result["前回"] = before["回"]
                result["前との違い"] = run.compare(result["found"], before["found"])
        run.write(out / "result.json", result)
        run.write(out / "review.json", dict(回=number, 目視={
            m: dict(判定="", 所見="") for m in targets(result)}))
        run.write(previous, result)
        run.write(latest, result)
        pending.unlink()
        r = result
    summary = status(r, stage, sig)
    summary["詳細"] = str(latest)
    if r:
        summary["目視記入用"] = str(home / r["回"] / "review.json")
    summary["前との違い"] = r.get("前との違い")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if summary["検証完了"] else 1
