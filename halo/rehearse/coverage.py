"""full検査の記録の抜けと矛盾を返す。版・範囲・ファイルの実在はworkflowが見る。"""
from collections import Counter
import ntpath
from pathlib import PurePath

STATES = ("合格", "注意", "要修正", "認めた")      # run.py の OK, WARN, BAD, KEPT と同じ
VERDICTS = ("確認済", "要修正")


def _path(p):
    return ntpath.normpath(str(p)) if isinstance(p, (str, PurePath)) and str(p).strip() else ""


def _blank(v):
    return v is None or isinstance(v, str) and not v.strip()


def gaps(report, expected):
    """{異常の種類: [動き名]}。異常が無ければ空。入力は変えず、承認もしない。"""
    def get(key, kind):
        v = report.get(key)
        return v if isinstance(v, kind) else kind()

    names = list(dict.fromkeys(expected))
    count = Counter(map(str, get("対象", list)))
    seconds, pictures, seen = (get(k, dict) for k in ("動きの秒", "図", "目視"))
    found = [q if isinstance(q, dict) else {} for q in get("found", list)]
    pairs = {m: [_path(p) for p in v] if isinstance(v, (list, tuple)) else []
             for m, v in pictures.items()}
    used = Counter(ntpath.normcase(p) for v in pairs.values() for p in v if p)

    def timed(m):
        v = seconds.get(m)      # 0.1秒に丸めた処理時間なので、0.0 は正常
        return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < float("inf")

    def paired(m):
        def fits(p, ext):       # 名前は run._show の「段_動き.png / .mp4」
            stem, suffix = ntpath.splitext(ntpath.basename(p))
            stage, _, motion = stem.partition("_")
            return suffix.lower() == ext and motion == m and stage == report.get("段", stage)
        v = pairs.get(m, [])
        return len(v) == 2 and fits(v[0], ".png") and fits(v[1], ".mp4")

    flagged = [str(q.get("motion")) for q in found if q.get("state") in STATES[1:3]]
    review = {m: seen[m] if isinstance(seen.get(m), dict) else {}
              for m in dict.fromkeys([*names, *flagged, *seen])}
    out = {
        "対象の抜け": [m for m in names if m not in count],
        "対象の重複": [m for m, n in count.items() if n > 1],
        "対象外": [m for m in count if m not in names],
        "秒が不正": [m for m in names if not timed(m)],
        "図と動画の不一致": [m for m in names if not paired(m)],
        "パスの使い回し": [m for m, v in pairs.items() if any(used[ntpath.normcase(p)] > 1 for p in v)],
        "目視の空欄": [m for m, v in review.items() if _blank(v.get("判定"))],
        "判定が不正": [m for m, v in review.items()
                       if not _blank(v.get("判定")) and v["判定"] not in VERDICTS],
        "所見の欠落": [m for m, v in review.items()
                       if not isinstance(v.get("所見"), str) or _blank(v["所見"])],
        "未知のstate": [str(q.get("motion")) for q in found if q.get("state") not in STATES],
        "検査結果なし": [] if isinstance(report.get("found"), list) else ["found"],
    }
    return {k: list(dict.fromkeys(v)) for k, v in out.items() if v}
