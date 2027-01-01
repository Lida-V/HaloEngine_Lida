# Copyright (c) 2026 Lida
"""head_track向けsequence.jsonの、内部にある短い欠落だけを時刻に比例して補間する。

使い方:
    python -m halo.motion_studio.head_gaps sequence.json dest
        [--max-gap 3] [--max-seconds 0.15]

sequence.json の形式はhead_trackと同じ(座標は m、時刻は秒)。ただしアンカーも
一時的に欠けてよく、目印が1つもないコマは marks を {} とする。
補間するのは、同じ目印が前後のコマにあり、次の両方を満たす欠落だけ。
    連続して欠けたコマ数 <= max_gap
    直前の観測から直後の観測までの秒数 <= max_seconds
端の欠落や長い欠落は一部だけ埋めることもしない。表情の目印なら欠けたまま報告し、
アンカーなら全体を拒否する。観測済みの座標は変えない。補間値は実測ではなく推定値。

dest は新規フォルダーで、次の2つをまとめて保存する。
    sequence.json  補間後の時系列
    report.json    補間した欠落(repaired)と残した欠落(unrepaired)
コマ番号は0から始まる。reasonsは no_previous / no_next / max_gap / max_seconds。
"""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys

from . import head_basis, head_track, reference_fit

DEFAULT_MAX_GAP = 3
DEFAULT_MAX_SECONDS = .15
_JUNCTION_TAG = 0xA0000003


def _is_link(info):
    """シンボリックリンクとWindowsのジャンクションを見分ける。"""
    return (stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_reparse_tag", 0) == _JUNCTION_TAG)


def _check_limits(max_gap, max_seconds):
    largest = head_track.MAX_FRAMES - 2
    if type(max_gap) is not int or not 1 <= max_gap <= largest:
        raise ValueError(f"max_gap は1〜{largest}の整数にしてください")
    # 比較を先に行い、巨大整数のfloat変換とNaNを避ける。
    if (type(max_seconds) not in (int, float)
            or not 0 < max_seconds <= sys.float_info.max):
        raise ValueError("max_seconds は0より大きい有限の数値にしてください")
    return float(max_seconds)


def _check_dest(dest):
    if os.path.lexists(dest):
        raise ValueError("出力先が既に存在します。上書きはしません")
    try:
        info = os.lstat(dest.parent)
    except FileNotFoundError:
        raise ValueError("出力先の親フォルダーがありません") from None
    if _is_link(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError("出力先の親にはリンクでないフォルダーが必要です")


def _read(path):
    """リンクでない通常ファイルを、上限を確かめて1度だけ読む。"""
    try:
        before = os.lstat(path)
    except FileNotFoundError:
        raise ValueError("sequence: 通常ファイルが見つかりません") from None
    if _is_link(before) or not stat.S_ISREG(before.st_mode):
        raise ValueError("sequence: リンクでない通常ファイルが必要です")
    # 確認後に差し替えられても、リンクをたどったりFIFOで止まったりしない。
    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, name, 0)
    with open(os.open(path, flags), "rb") as stream:
        after = os.fstat(stream.fileno())
        if not stat.S_ISREG(after.st_mode) or not os.path.samestat(before, after):
            raise ValueError("sequence: 読込中にファイルが差し替えられました")
        raw = stream.read(head_track.MAX_SEQUENCE_BYTES + 1)
    if len(raw) > head_track.MAX_SEQUENCE_BYTES:
        raise ValueError("sequence: ファイルが大きすぎます")
    return raw


def _load(path):
    """欠落を許して検査し、(元のデータ, 時刻, コマごとの検査済み座標) を返す。

    head_track._load_sequenceとの違いは、アンカーの欠落と空のmarksを許す点と、
    名前の総数も512に限る点だけ。
    """
    try:
        data = json.loads(_read(path).decode("utf-8-sig"),
                          object_pairs_hook=head_basis._unique_object)
    except RecursionError:
        raise ValueError("sequence: JSONの入れ子が深すぎます") from None
    except UnicodeDecodeError:
        raise ValueError("sequence: UTF-8のJSONが必要です") from None
    except json.JSONDecodeError:
        raise ValueError("sequence: JSONとして読めません") from None
    if not isinstance(data, dict) or data.keys() != {"anchors", "frames"}:
        raise ValueError("sequence: 項目はanchorsとframesの2つだけです")
    anchors, items = data["anchors"], data["frames"]
    limit = head_track.MAX_MARKS
    if (not isinstance(anchors, list) or not 3 <= len(anchors) <= limit
            or any(not isinstance(n, str) or not n.strip() for n in anchors)
            or len(set(anchors)) != len(anchors)):
        raise ValueError(f"anchors: 重複しない名前が3〜{limit}個必要です")
    low, high = head_track.MIN_FRAMES, head_track.MAX_FRAMES
    if not isinstance(items, list) or not low <= len(items) <= high:
        raise ValueError(f"frames: {low}〜{high}コマの配列が必要です")
    times, points, names = [], [], set(anchors)
    for number, item in enumerate(items):
        label = f"frames[{number}]"
        if not isinstance(item, dict) or item.keys() != {"time", "marks"}:
            raise ValueError(f"{label}: 項目はtimeとmarksの2つだけです")
        time, marks = item["time"], item["marks"]
        if type(time) not in (int, float) or not 0 <= time <= sys.float_info.max:
            raise ValueError(f"{label}: timeは0以上の有限の数値が必要です")
        time = float(time)
        if not times and time != 0:
            raise ValueError(f"{label}: 最初のtimeは0が必要です")
        if times and time <= times[-1]:
            raise ValueError(f"{label}: timeは直前のコマより大きくしてください")
        if not isinstance(marks, dict) or len(marks) > limit:
            raise ValueError(f"{label}: marksは{limit}点以下のオブジェクトが必要です")
        checked = {}
        for name, xyz in marks.items():
            where = f"{label} marks {name!r}"
            if not name.strip() or not isinstance(xyz, list) or len(xyz) != 3:
                raise ValueError(f"{where}: 空でない名前と3要素の配列が必要です")
            checked[name] = [float(reference_fit._number(v, where)) for v in xyz]
        names.update(checked)
        if len(names) > limit:
            raise ValueError(f"{label}: 目印の名前は全コマ合計で{limit}個までです")
        times.append(time)
        points.append(checked)
    return data, times, points


def _gaps(anchors, times, points, max_gap, max_seconds):
    """目印ごとの連続した欠落を、補間できない理由(reasons)付きで列挙する。"""
    seen = {name: [] for name in anchors}
    for number, marks in enumerate(points):
        for name in marks:
            seen.setdefault(name, []).append(number)
    fixed, gaps = set(anchors), []
    for name, observed in seen.items():
        edges = [-1, *observed, len(times)]
        for left, right in zip(edges, edges[1:]):
            count = right - left - 1
            if not count:
                continue
            reasons, seconds = [], None
            if left < 0:
                reasons.append("no_previous")
            if right == len(times):
                reasons.append("no_next")
            if count > max_gap:
                reasons.append("max_gap")
            if left >= 0 and right < len(times):
                seconds = times[right] - times[left]
                # 時刻の引き算で生じる丸めだけを許す(0.45 - 0.3 > 0.15 など)。
                slack = min(2 * math.ulp(times[right]), max_seconds * 1e-9)
                if seconds > max_seconds + slack:
                    reasons.append("max_seconds")
            gaps.append(dict(
                name=name, kind="anchor" if name in fixed else "expression",
                first_frame=left + 1, last_frame=right - 1, frame_count=count,
                previous_frame=left if left >= 0 else None,
                next_frame=right if right < len(times) else None,
                seconds=seconds, reasons=reasons))
    return gaps


def _between(start, end, ratio):
    """差を取らずに混ぜて桁あふれを避け、丸めで両端を越えないようにする。"""
    value = start * (1 - ratio) + end * ratio
    return min(max(value, min(start, end)), max(start, end))


def _fill(data, times, points, gaps):
    """補間できる欠落の座標を、元のデータのmarksへ追加する。"""
    for gap in gaps:
        name, left, right = gap["name"], gap["previous_frame"], gap["next_frame"]
        start, end = points[left][name], points[right][name]
        for number in range(left + 1, right):
            ratio = (times[number] - times[left]) / (times[right] - times[left])
            data["frames"][number]["marks"][name] = [
                _between(a, b, ratio) for a, b in zip(start, end)]


def _save(dest, data, report):
    """隣の一時フォルダーで書込と検査を終えてから、1回の改名で公開する。"""
    payloads = {
        name: (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        for name, value in (("sequence.json", data), ("report.json", report))}
    work = dest.parent / f".head_gaps-{secrets.token_hex(8)}"
    work.mkdir()
    try:
        for name, payload in payloads.items():
            with (work / name).open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        head_track._load_sequence(work / "sequence.json")
        _check_dest(dest)
        # 直後に出力先を作られても、中身のあるフォルダーやファイルは置き換わらない。
        os.rename(work, dest)
    except BaseException:
        for name in payloads:
            with contextlib.suppress(OSError):
                (work / name).unlink()
        with contextlib.suppress(OSError):
            work.rmdir()
        raise


def repair(source, dest, *, max_gap=DEFAULT_MAX_GAP, max_seconds=DEFAULT_MAX_SECONDS):
    """短い欠落を補間して新規フォルダーdestへ保存し、報告の辞書を返す。

    不正な入力と、補間できないアンカーの欠落はValueError。そのとき何も残さない。
    """
    max_seconds = _check_limits(max_gap, max_seconds)
    source, dest = Path(source), Path(dest)
    _check_dest(dest)
    data, times, points = _load(source)
    gaps = _gaps(data["anchors"], times, points, max_gap, max_seconds)
    repaired = [gap for gap in gaps if not gap["reasons"]]
    unrepaired = [gap for gap in gaps if gap["reasons"]]
    broken = [gap for gap in unrepaired if gap["kind"] == "anchor"]
    if broken:
        detail = ", ".join(
            f"{g['name']!r} frames[{g['first_frame']}〜{g['last_frame']}]"
            f" ({'/'.join(g['reasons'])})" for g in broken[:10])
        raise ValueError(f"アンカーの欠落{len(broken)}か所を補間できません: {detail}")
    _fill(data, times, points, repaired)
    report = dict(
        units="m", method="linear_by_time", frame_count=len(times), duration=times[-1],
        anchors=data["anchors"], max_gap=max_gap, max_seconds=max_seconds,
        measured_point_count=sum(map(len, points)),
        interpolated_point_count=sum(g["frame_count"] for g in repaired),
        interpolated_anchor_point_count=sum(
            g["frame_count"] for g in repaired if g["kind"] == "anchor"),
        remaining_missing_point_count=sum(g["frame_count"] for g in unrepaired),
        repaired=repaired, unrepaired=unrepaired)
    _save(dest, data, report)
    return report


def main(argv=None):
    """CLI入口。成功は0、入力・入出力の誤りは2を返す。"""
    parser = argparse.ArgumentParser(
        prog="python -m halo.motion_studio.head_gaps",
        description="時系列の3D目印の短い欠落だけを時刻に比例して補間する")
    parser.add_argument("source", type=Path, help="入力のsequence.json")
    parser.add_argument("dest", type=Path, help="新規の出力フォルダー")
    parser.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP,
                        help="補間する連続欠落の最大コマ数")
    parser.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS,
                        help="欠落の直前と直後の観測の最大間隔(秒)")
    args = parser.parse_args(argv)
    try:
        report = repair(args.source, args.dest, max_gap=args.max_gap,
                        max_seconds=args.max_seconds)
    except (OSError, MemoryError) as exc:
        # 利用者名を含みうる絶対パスは表示しない。
        detail = getattr(exc, "strerror", None) or type(exc).__name__
        print(f"エラー: 処理できません({detail})", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    print(f"{report['frame_count']}コマ、補間 {report['interpolated_point_count']}点、"
          f"残った欠落 {report['remaining_missing_point_count']}点")
    return 0


if __name__ == "__main__":
    sys.exit(main())
