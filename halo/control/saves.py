# Copyright (c) 2026 Lida
"""進行の保存と再開（VS08）。ゲームの進行と、続いている合図を1つのファイルにする。

save(path, dict(quest=進行, cues=合図), design=作品フォルダ)
pack(...) と store(...)                           計算と書き込みを分けるとき（画面を止めない）
data = load(path, design=作品フォルダ)            中身と版を確かめて返す
resume(path, quest=QuestSession(...))            確かめてから戻す。合図は data から作り直す

- 書き換えの途中で止まっても、前の保存が残る。前の版は .1、.2 … に keep 個まで残す。
- 版違い・壊れ・設計の変更は SaveError。元のファイルには触れない。
- 使えないときは latest() が、前の版を新しい順に調べ、使えなかった理由も返す。
- 状態だけを入れる。関数・描画器・音の機器は入れず、再開する側が用意する。
- 進行の履歴（QuestSession.trace）は続きの計算に使わないので入れない。再開後の履歴は再開した所から始まる。
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from math import isfinite
import os
import stat
import sys
import uuid
from pathlib import Path

from ..file_move import move_new, swap
from .cues import Conductor
from .edits import _read as _read_design, design_files, digest

VERSION = 1
_HEADER_LIMIT = 4096  # 改行を含む。保存前と控えへの繰り上げで同じ上限を使う。


class SaveError(ValueError):
    """保存を使えない理由。元のファイルは残っている。"""


class _DesignMismatch(SaveError):
    """旧版で記録した場面名を照合できるよう、項目名を残す。"""
    def __init__(self, message, names):
        super().__init__(message)
        self.names = tuple(names)


class _OtherVersion(SaveError):
    """別の版で使える保存を破損扱いで押し出さない。"""


class _MissingOrDamaged(SaveError):
    """欠落、または最後まで読み取った内容の破損。旧保存の候補に進める。"""


class CleanupError(OSError):
    """本体の保存には成功したが、古い控えの後始末が残った。"""


def _unique(pairs):
    # json.loads の既定では同じキーの最後の値だけが残り、進行が変わる。
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("保存の中に同名の項目があります")
    return row


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf8")


def stamp(folder, *, include=None, is_output=None):
    """作品の設計ファイルの版。対象外のファイルは開かない。"""
    folder = Path(folder).resolve()
    versions = {}
    for name in design_files(folder):
        if include is not None and not include(name):
            continue
        data = _read_design(folder / name)
        if is_output is None or not is_output(name, data):
            versions[name] = digest(data)
    return versions


def older(path, n):
    path = Path(path)
    return path.with_name(f"{path.name}.{n}")


def _design(design):
    """作品フォルダか、決めておいた版の表。"""
    return design if design is None or isinstance(design, dict) else stamp(design)


def pack(parts, design=None):
    """parts は snapshot() を持つ物か、JSONにできる値。→ 書き込む中身"""
    if not isinstance(parts, dict) or not parts:
        raise ValueError("保存する状態を1つ以上指定してください")
    state = {}
    for name, part in parts.items():
        trace, value = getattr(part, "trace", None), part
        if hasattr(part, "snapshot"):
            try:
                if trace is not None:
                    part.trace = []
                value = part.snapshot()
            finally:
                if trace is not None:
                    part.trace = trace
        state[name] = value
    body = _bytes(dict(state=state, design=_design(design)))
    return _bytes(dict(halo_save=VERSION, sha256=hashlib.sha256(body).hexdigest()))+b"\n"+body


def save(path, parts, design=None, keep=2):
    """→ 書いた大きさ（バイト）"""
    _check_keep(keep)
    path = Path(path)
    check_folder = _folder_guard(path.parent)
    versions = _save_versions(path, keep)
    data = pack(parts, design)
    check_folder()
    store(path, data, keep, check_design=check_folder, expected_slots=versions)
    return len(data)


def _slot_info(path, *, writing=False):
    """保存の入れ替えに使う通常ファイルだけを許す。切れたリンクも空きに数えない。"""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise SaveError(f"{path.name}: 保存先にリンクや通常ファイル以外は使えません")
    # 親が書き込み可能なら読み取り専用のファイルも改名で置き換えられる。
    # 交換時に変わるctimeを除外しても、直前の保護設定の変更は見落とさない。
    writable = bool(info.st_mode & 0o222)
    if writing and not writable:
        raise SaveError(f"{path.name}: 読み取り専用のため保存できません")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, writable, info.st_ctime_ns


@contextmanager
def _open_slot(path, expected):
    """名前の確認後に別の実体を開いていないか、本文を使う前に調べる。"""
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))

    def opened_state(stream):
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != expected[:4]):
            # 読み取り失敗は本文の破損と区別し、控えの繰り上げを始めない。
            raise OSError(f"{path.name}: 開いた保存が確認した版と違います")
        return info.st_ctime_ns

    with open(path, "rb", opener=opener) as stream:
        start = opened_state(stream)
        yield stream
        # Windowsではlstatとfstatのctimeの意味が異なる。同じ取得方法で比べる。
        if opened_state(stream) != start or _slot_info(path) != expected:
            raise OSError(f"{path.name}: 読み込み中に保存先が変更されました")


def _read(path):
    expected = _slot_info(path)
    if expected is None:
        return None
    with _open_slot(path, expected) as stream:
        return stream.read()


def _existing_header(path, head):
    """本体・控え・復旧直後で、保存とみなす条件をそろえる。"""
    checksum = _header(path, head).get("sha256")
    if (not head.endswith(b"\n") or not isinstance(checksum, str) or len(checksum) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in checksum)):
        raise SaveError(f"{path.name}: 保存の見出しが不完全です")


def _rename_new_mac(src, dest):
    """空いた名前へ一度で移す。リンク作成と削除の間に終了すると、次回の保存で両方とも使えない。"""
    move_new(src, dest)


def _replace_slot(src, dest):
    if sys.platform == "darwin":
        swap(src, dest)  # 交換直前に別の保存が入っても残す。
    else:
        os.replace(src, dest)


def _matches_moved(path, before, body):
    """改名でctimeが変わるため、元の本文と読み取り前後の状態も比べる。"""
    now = _slot_info(path)
    return (now is not None and now[:-1] == before[:-1]
            and _read(path) == body and _slot_info(path) == now)


def _finish_swap(path, staged, expected, ready, original, data):
    """macOSで交換した両側を確認する。"""
    try:
        try:
            previous = _slot_info(staged)
        except SaveError:
            # 交換直前に別名が付いた通常ファイルは、読み書きせず元の名前に戻す。
            info = staged.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink <= 1:
                raise
            previous = None
        old_ok = previous is not None and previous[:-1] == expected[:-1] and _read(staged) == original
        if not _matches_moved(path, ready, data):
            raise SaveError("交換後の保存先が変更されました")
        if not old_ok:
            # 本体がまだ自分の書いた版なら、割り込んだ保存を元の場所に戻す。
            _replace_slot(staged, path)
            if not _matches_moved(staged, ready, data):
                raise SaveError("巻き戻し中に別の保存がありました")
    except (OSError, SaveError) as error:
        raise SaveError(f"保存の入れ替えを確認できません。{path} と {staged} を確認してください（{error}）") from error
    if not old_ok:
        raise SaveError(f"{path.name}: 直前に保存先が変更されたため、元に戻しました")
    # ここからは本体と控えが確定済み。片付けだけの失敗で控えを巻き戻さない。
    try:
        _discard_checked(staged, previous, original, "new")
    except (OSError, SaveError) as error:
        raise CleanupError(f"保存は完了しましたが、交換前の原本を削除できません: {staged}（{error}）") from error


@contextmanager
def _staged(path, data, suffix):
    """本体と控えを同じ手順で同期・照合する。失敗時は自分が書いた物だけを消す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{uuid.uuid4().hex}.{suffix}")
    f = staged.open("xb")
    cleanup = True
    identity = None
    flushed = False
    ready = None

    def staged_info():
        # 別の窓が同じ名前で保存した物は、失敗時の後始末でも消さない。
        try:
            info = _slot_info(staged, writing=True)
        except SaveError:
            return None
        if info is None or info[:2] != identity:
            return None
        # write・flush の失敗直後でも、同じファイルに別の進行が保存されることがある。
        # 未書き込みの空ファイルか、自分が書いた全内容と一致する場合だけ片付ける。
        expected = b"" if not flushed and info[2] == 0 else data
        if info[2] != len(expected) or _read(staged) != expected or _slot_info(staged) != info:
            return None
        return info

    try:
        with f:
            opened = os.fstat(f.fileno())
            identity = opened.st_dev, opened.st_ino
            try:
                f.write(data)
                f.flush()
                flushed = True
            finally:
                # exFAT・FATは、空のファイルに書くと識別番号が変わる。開いたままの自分のファイルから取り直す。
                opened = os.fstat(f.fileno())
                identity = opened.st_dev, opened.st_ino
            os.fsync(f.fileno())
        ready = staged_info()
        if ready is None:
            raise SaveError(f"{path.name}: 書き込み中に一時ファイルが変更されました（{staged.name}）")
        yield staged, ready
        cleanup = False
    except FileExistsError as error:
        raise SaveError(f"{path.name}: 書き込み中に保存先が作成されました") from error
    except OSError as error:
        # flush後でも同期に失敗する。保護されたファイルは消さず、場所を知らせる。
        if ready is None and os.path.lexists(staged):
            cleanup = False
            try:
                own = staged_info()
            except (OSError, SaveError):
                own = None
            if own is None:
                raise OSError(f"{path.name}: 書き込み失敗後に残したファイルを確認してください（{staged}）。{error}") from error
            try:
                _discard_checked(staged, own, data if own[2] else b"", suffix)
            except (OSError, SaveError) as conflict:
                raise OSError(f"{error}。一時ファイルを確認してください {staged}（{conflict}）") from conflict
        raise
    finally:
        if cleanup and (own := staged_info()) is not None:
            # 同期後に別の検査で中断した場合も、照合した名前を直接消さない。
            cause = sys.exc_info()[1]
            try:
                _discard_checked(staged, own, data if own[2] else b"", suffix)
            except (OSError, SaveError) as conflict:
                kind = CleanupError if isinstance(cause, CleanupError) else SaveError
                raise kind(f"{cause}。一時ファイルを確認してください {staged}（{conflict}）") from conflict


def _publish(path, data, expected, verify_backups=None, original=None, check_design=None):
    """書き出し中に他の窓が作成・更新した本体を上書きしない。"""
    with _staged(path, data, "new") as (staged, ready):
        # 控えの準備や同期中に作品が更新されたら、控えを元に戻して本体は替えない。
        if check_design is not None:
            try:
                check_design()
            except SaveError:
                raise
            except Exception as error:
                # 更新中の不完全なJSONなども、控えを巻き戻す失敗として扱う。
                raise SaveError(f"{path.name}: 保存中に作品を確認できません（{error}）") from error
        # 同期を待つ間に、元の進行を残すはずの控えが消えた場合も本体を保つ。
        if verify_backups is not None:
            verify_backups()
        if _slot_info(staged) != ready:
            raise SaveError(f"{path.name}: 書き込み中に一時ファイルが変更されました（{staged.name}）")
        if _slot_info(path, writing=True) != expected:
            raise SaveError(f"{path.name}: 書き込み中に保存先が変更されました")
        if expected is not None:
            _replace_slot(staged, path)
            if sys.platform == "darwin":
                _finish_swap(path, staged, expected, ready, original, data)
        elif os.name == "nt":
            staged.rename(path)  # Windows の rename は既存のファイルを置換しない。
        elif sys.platform == "darwin":
            _rename_new_mac(staged, path)
            # 新規作成でも改名直前の一時ファイルや直後の本体が別の保存に替わり得る。
            try:
                if not _matches_moved(path, ready, data):
                    raise SaveError(f"{path}: 新規保存中に保存先が変更されました。保存内容を確認してください")
            except OSError as error:
                raise SaveError(f"{path}: 新規保存の結果を確認できません（{error}）") from error
        else:
            path.hardlink_to(staged)
    if expected is None and os.name != "nt" and sys.platform != "darwin":
        try:
            staged.unlink()
        except OSError as error:
            raise CleanupError(f"保存は完了しましたが、一時ファイルを削除できません: {staged}（{error}）") from error


def _write_backup(dest, data):
    with _staged(dest, data, "backup") as (staged, ready):
        return _move_backup(staged, dest, ready)


def _same_backup(path, written, data):
    # 読み取り中に同名の別保存が入っても、開いている側からは元の本文が返る。
    return (written is not None and _slot_info(path) == written
            and _read(path) == data and _slot_info(path) == written
            and _read(path) == data and _slot_info(path) == written)


def _discard_backup(path, expected, data):
    _discard_checked(path, expected, data, "old")


def _discard_checked(path, expected, data, suffix):
    # 他の世代や本体を確認する間に、片付ける予定の名前へ新しい進行が入る場合がある。
    if (expected is None or _slot_info(path, writing=True) != expected
            or _read(path) != data or _slot_info(path) != expected):
        raise SaveError(f"{path}: 照合後に変更された控えを残しました")
    # 照合した名前を直接消さない。移動の直前に保存が入っても、実際に取り出した
    # 版の本文と実体を確認する。別の保存を戻すときも、同名の進行を置き換えない。
    aside = _spare_path(path, suffix)
    try:
        move_new(path, aside)
    except OSError as error:
        if os.path.lexists(aside):
            raise SaveError(f"控えの移動を確認できません。{path} と {aside} を確認してください（{error}）") from error
        raise
    try:
        if not _matches_moved(aside, expected, data):
            raise SaveError(f"{path}: 移動直前に変更された控えを残しました")
        aside.unlink()
    except (OSError, SaveError) as error:
        try:
            move_new(aside, path)
        except OSError as restore:
            raise SaveError(f"{error}。控えを戻せません。{path} と {aside} を確認してください（{restore}）") from restore
        raise
    if os.path.lexists(path):
        raise SaveError(f"{path}: 片付け中に同名で保存された進行を残しました")


def _spare_path(path, suffix):
    """退避名だけを短縮する。識別子と拡張子、元の保存名は変えない。"""
    tail = f".{uuid.uuid4().hex}.{suffix}"
    name = path.name
    if len(os.fsencode(name + tail)) > 255:
        # 日本語の途中でバイト列を切らない。末尾の世代番号は下の識別用の値にも含める。
        tail = "." + hashlib.sha256(os.fsencode(name)).hexdigest()[:12] + tail
        while name and len(os.fsencode(name + tail)) > 255:
            name = name[:-1]
    return path.with_name(name + tail)


def _after_recovery(path, data, previous, *, old=None, check_design=None):
    """再開できない本体を別に残し、控えは繰り上げない。"""
    def check():
        if (path, _slot_info(path, writing=True)) != previous:
            raise SaveError(f"{path.name}: 再開後に保存先が変更されました。もう一度読み込んでください")

    check()
    if previous[1] is None:
        _publish(path, data, None, check_design=check_design)
        return
    # 通常の保存では、見出しを確認した時に読み込んだ本体をそのまま使う。
    if old is None:
        with _open_slot(path, previous[1]) as f:
            head = f.readline(_HEADER_LIMIT)
            try:
                _existing_header(path, head)
            except _OtherVersion:
                raise
            except SaveError:
                # 専用の保存名以外では、壊れた保存と利用者の素材を区別できない。
                if path.suffix.casefold() != ".save" and path.name != "save":
                    raise
            old = head + f.read()
        check()
    spare = _spare_path(path, "unrecognized")
    written = _write_backup(spare, old)

    def verify_spare():
        if not _same_backup(spare, written, old):
            raise SaveError(f"{spare.name}: 保存中に退避した原本が変更されました")

    try:
        check()
        _publish(path, data, previous[1], verify_spare, old, check_design)
    except (SaveError, OSError):
        # 退避した原本の読み取り中に本体が入れ替わった場合も原本を残す。
        if (path, _slot_info(path)) == previous:
            verify_spare()
            if (path, _slot_info(path)) == previous:
                _discard_backup(spare, written, old)
        raise


def _move_backup(src, dest, expected):
    """控えの移動とその取り消しは、空いている名前に限る。"""
    if expected is None or _slot_info(src, writing=True) != expected:
        raise SaveError(f"{src.name}: 移動前に控えが変更されました")
    try:
        if os.name == "nt":
            src.rename(dest)
        elif sys.platform == "darwin":
            _rename_new_mac(src, dest)
        else:
            dest.hardlink_to(src)
            try:
                src.unlink()
            except OSError:
                # 元の名前を外せなければ、同じ実体を指す時だけ作ったリンクを取り消す。
                if src.exists() and dest.samefile(src):
                    dest.unlink()
                raise
    except FileExistsError as error:
        raise SaveError(f"{dest.name}: 保存中に同名の控えが作成されました") from error
    info = _slot_info(dest)
    # 移動そのもので変わる ctime は移動後の値から照合する。
    if info is None or info[:-1] != expected[:-1]:
        raise SaveError(f"{dest.name}: 移動中に控えが変更されました")
    return info


def _folder_guard(folder):
    """初回保存でまだない階層は、既存の親と作成予定の場所で照合する。"""
    try:
        target = folder.resolve()
        anchor = folder
        while True:
            try:
                initial = anchor.stat()
                break
            except FileNotFoundError:
                if anchor == anchor.parent:
                    raise
                anchor = anchor.parent
    except (OSError, RuntimeError) as exc:
        raise SaveError(f"進行の保存先を確認できません（{folder}）") from exc

    def check():
        try:
            if folder.resolve() == target and os.path.samestat(initial, anchor.stat()):
                return
        except (OSError, RuntimeError) as exc:
            raise SaveError(f"進行の保存先フォルダを確認できません（{folder}）") from exc
        raise SaveError(f"進行の保存先フォルダが変更されました（{folder}）")
    return check


@contextmanager
def _writing(folder):
    """本体・控えの移動と失敗時の復旧をまとめて排他する。異常終了時もOSが解放する。"""
    folder.mkdir(parents=True, exist_ok=True)
    before = folder.stat()
    try:
        if os.name == "nt":
            # 最後のハンドルが閉じると消える。既存ファイルは開かない。
            fd = os.open(folder / ".halo-save.lock",
                         os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_TEMPORARY)
        else:
            import fcntl
            # 保存ファイル自体は入れ替わるので、同じ場所に残る親を使う。
            fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                os.close(fd)
                raise
    except (BlockingIOError, FileExistsError) as exc:
        raise SaveError("同じフォルダで別の保存が進行中です。完了後にもう一度保存してください") from exc
    try:
        # フォルダ名だけが同じ別の場所には、取得したロックが効かない。
        if os.name != "nt" and not os.path.samestat(before, os.fstat(fd)):
            raise SaveError(f"進行の保存先フォルダが変更されました（{folder}）")
        yield before
    finally:
        os.close(fd)


def _check_keep(keep):
    if type(keep) is not int or not 0 <= keep <= 20:
        raise ValueError("keep は0〜20の整数です")


def _save_versions(path, keep=2, *, partial=False):
    """保存で押し出す版を記録する。連続F2用の控えは欠番の先も確認する。"""
    versions = {}
    for n in range(keep + 1):
        place = older(path, n) if n else path
        try:
            versions[place] = _slot_info(place)
        except (SaveError, OSError):
            if partial:
                break  # 控えを調べられなくても正常な本体の再開は妨げない。
            raise
        if versions[place] is None and not partial:
            break
    return versions


def store(path, data, keep=2, *, recovered=None, check_design=None, expected_slots=None, on_saved=None):
    """保存先も検査する。形式不明の控えは .unrecognized として残す。"""
    _check_keep(keep)
    path = Path(path)
    check_folder = _folder_guard(path.parent)
    # store を直接呼ぶ場合も、本文の検査中に完了した別の保存を押し出さない。
    # F2 と save からは状態を集める前の版が渡される。復旧時は previous で照合する。
    if expected_slots is None and recovered is None:
        expected_slots = _save_versions(path, keep)
    # 変更可能なバッファも検査時の内容で固定する。
    if not isinstance(data, bytes):
        try:
            data = memoryview(data).tobytes()
        except (TypeError, ValueError) as e:
            raise SaveError(f"{path.name}: pack で作成した保存データが必要です") from e
    # 次の保存で見出しを読み切れないデータは、本体や控えに触れる前に断る。
    # 旧版が既に書いた長い見出しは load で読めるままにする。
    if len(data) >= _HEADER_LIMIT and data.find(b"\n", 0, _HEADER_LIMIT) < 0:
        raise SaveError(f"{path.name}: 保存の見出しは改行を含めて{_HEADER_LIMIT}バイトまでです")
    _decode(path, data)
    check_folder()
    with _writing(path.parent) as locked:
        def check():
            if check_design is not None:
                check_design()
            check_folder()
            if not os.path.samestat(locked, path.parent.stat()):
                raise SaveError(f"進行の保存先フォルダが変更されました（{path.parent}）")

        # 控えを動かす前と、本体の書き込みを確定する前の両方で確認する。
        check()
        try:
            _store_locked(path, data, keep, recovered, check, expected_slots)
        except CleanupError:
            # 片付けだけの失敗でも保存本体は確定している。
            if on_saved is not None:
                on_saved()
            raise
        if on_saved is not None:
            # ロックを解いた後では、次の窓が書いた版を記録してしまう。
            on_saved()


def _store_locked(path, data, keep, recovered, check_design, expected_slots):
    if recovered is not None:
        _after_recovery(path, data, recovered, check_design=check_design)
        return
    # 欠番や破損で止める。それより古い控えは、最後に再開できた保存かもしれない。
    slots = []
    current = None
    checked = {}
    unknown = False
    keep_backups = False
    # keep=0 の本体と、今回押し出される最後の控えも、本文まで調べてから入れ替える。
    for n in range(keep + 1):
        src = path if n == 0 else older(path, n)
        checked[src] = _slot_info(src)
        if expected_slots is not None and (src not in expected_slots or checked[src] != expected_slots[src]):
            raise SaveError(f"{src.name}: 前回の操作後または保存受付後に進行が変わりました。もう一度読み込んでください")
        if checked[src] is None:
            break
        try:
            with _open_slot(src, checked[src]) as f:
                head = f.readline(_HEADER_LIMIT)
                _existing_header(src, head)
                last = head + f.read()
        except _OtherVersion:
            raise
        except SaveError as e:
            if n == 0:
                raise SaveError(f"{src.name}: 保存形式を確認できません。F3 で控えから再開するか、元のファイルを退避してから保存してください") from e
            unknown = True
            break
        try:
            _decode(src, last)
        except SaveError:
            if n == 0:
                # F3での再開を経ずにF2を押しても、壊れた本体と古い控えを両方残す。
                _after_recovery(path, data, (path, checked[path]), old=last, check_design=check_design)
                return
            unknown = True
            break
        # 正常な .1 があるとき、本体と同じ内容の再保存では別の進行を押し出さない。
        # 中断で .1 と本体が同じ場合も繰り上げ不要。いずれも設計を含めた全文で比べる。
        if n == 1 and (current == data or current == last):
            keep_backups = True
        if n == 0:
            current = last
        if n == keep:
            break
        slots.append(older(path, n + 1))
    def unchanged(src):
        if _slot_info(src, writing=src == path or not keep_backups) != checked[src]:
            raise SaveError(f"{src.name}: 確認中に保存先が変更されました")

    for src in checked:
        unchanged(src)
    if not slots or keep_backups:
        verify = (lambda: unchanged(slots[0])) if keep_backups else None
        _publish(path, data, checked[path], verify, current, check_design)
        return

    # 最古の控えも本体の保存が成功するまで捨てない。容量不足でも名前を戻すだけで復旧できる。
    oldest = slots[-1]
    spare = _spare_path(oldest, "unrecognized" if unknown else "old")
    has_oldest = checked[oldest] is not None
    moved = []
    first = slots[0]
    written = None

    def move(src, dest):
        info = _move_backup(src, dest, checked[src])
        moved.append((src, dest, info))
        return info

    def record_rotation():
        # 本体の確定後に読み直すと、別の進行が戻った控えまで今回の版として覚えてしまう。
        if expected_slots is not None:
            expected_slots[first] = written
            for _, dest, info in moved:
                if dest != spare:
                    expected_slots[dest] = info

    def verify_backups():
        # 本体から複製した .1 を読み終えてから、移動した控えと最古の退避先を照合する。
        if written is not None and not _same_backup(first, written, current):
            raise SaveError(f"{first.name}: 保存中に控えが変更されました")
        for _, dest, expected in moved:
            if dest == spare and not unknown and not _same_backup(dest, expected, last):
                raise SaveError(f"{dest.name}: 最古の控えが変更されました")
            if _slot_info(dest) != expected:
                raise SaveError(f"{dest.name}: 保存中に控えが変更されました")

    try:
        if has_oldest:
            spare_info = move(oldest, spare)
        for n in range(len(slots) - 1, 0, -1):
            move(slots[n - 1], slots[n])
        # 書き込み中に空いた .1 が埋まっても、後から保存された内容を置き換えない。
        written = _write_backup(first, current)
        # 控えを準備する間に他の窓で保存した進行に、古い状態をかぶせない。
        unchanged(path)
        _publish(path, data, checked[path], verify_backups, current, check_design)
    except CleanupError as error:
        # 本体の交換は確定済み。控えを失敗前の版に戻さない。
        record_rotation()
        if has_oldest:
            raise CleanupError(f"{error}。最古の控えも残しました: {spare}") from error
        raise
    except (OSError, SaveError):
        try:
            verify_backups()
            if written is not None:
                _discard_backup(first, written, current)
            for src, dest, expected in reversed(moved):
                restored = _move_backup(dest, src, expected)
                if expected_slots is not None:
                    # 自分で元に戻した控えだけは、改名後のctimeで次のF2を照合する。
                    expected_slots[src] = restored
        except (OSError, SaveError) as error:
            location = spare if os.path.lexists(spare) else path.parent
            raise SaveError(f"{path.name}: 控えを戻せません。残したファイルを確認してください: {location}（{error}）") from error
        raise
    record_rotation()
    if has_oldest and not unknown:
        try:
            verify_backups()
            _discard_backup(spare, spare_info, last)
        except (OSError, SaveError) as error:
            raise CleanupError(f"保存は完了しましたが、古い控えを削除できません: {spare}（{error}）") from error


def load(path, design=None, *, old_outputs=(), old_values=None):
    """確かめた状態 → {名前: 値}。old_outputs は旧版だけの生成物、old_values は等価な旧表記。"""
    path = Path(path)
    try:
        before = _slot_info(path)
        data = _read(path) if before is not None else None
    except OSError as e:
        raise SaveError(f"{path.name}: 保存を読み取れません（{e}）") from e

    def check_source():
        try:
            if _slot_info(path) != before:
                raise SaveError(f"{path.name}: 読み込み中に保存先が変更されました")
        except OSError as e:
            raise SaveError(f"{path.name}: 保存を確認できません（{e}）") from e

    check_source()
    if before is None:
        raise _MissingOrDamaged(f"保存がありません: {path.name}")
    if data is None:
        raise SaveError(f"{path.name}: 読み込み中に保存先が変更されました")
    try:
        row = _decode(path, data)
    except _OtherVersion:
        raise
    except SaveError as e:
        # 検査中に正常な保存が届いていたら、破損と決めて旧形式へ進まない。
        check_source()
        raise _MissingOrDamaged(str(e)) from e
    if design is not None:
        now, then = _design(design), row["design"]
        if then is None:
            raise SaveError(f"{path.name}: 作品の版が記録されていません")
        # 現在も設計として使う項目は、同じ名前の出力があっても照合する。
        legacy = old_values or {}
        # 旧保存で設計に含めた診断記録は、現在確認した出力と同じ内容のときだけ許す。
        removed = then.keys() - now.keys() - set(old_outputs)
        changed = sorted((now.keys() - then.keys()) | {n for n in removed if n not in legacy or legacy[n] != then[n]}
                         | {n for n in now.keys() & then.keys() if now[n] != then[n]
                            and not (n in legacy and legacy[n] == then[n])})
        if changed:
            raise _DesignMismatch(f"{path.name}: 保存の後に作品が変わっています（{', '.join(changed[:5])}）", then)
    check_source()
    return row["state"]


def _finite_number(text):
    # pack と同じく非有限数を許さない。指数表記の桁あふれもここで検出する。
    value = float(text)
    if not isfinite(value):
        raise ValueError("保存に有限でない数値が含まれています")
    return value


def _header(path, data):
    try:
        head = json.loads(data, object_pairs_hook=_unique)
        version = head["halo_save"]
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise SaveError(f"{path.name}: 保存の形式ではありません") from e
    if type(version) is not int or version != VERSION:
        raise _OtherVersion(f"{path.name}: 対応しない保存の版 {version!r} です（対応は {VERSION}）")
    return head


def _decode(path, data):
    """作品の現行版とは独立に、読み込んだ保存自体の形式と中身を調べる。"""
    head, _, body = data.partition(b"\n")
    head = _header(path, head)
    if head.get("sha256") != hashlib.sha256(body).hexdigest():
        raise SaveError(f"{path.name}: 途中で切れたか、壊れています")
    try:
        row = json.loads(body, object_pairs_hook=_unique, parse_constant=_finite_number, parse_float=_finite_number)
        # json.loads は孤立サロゲートも読める。次の保存で失敗する本文は控えに繰り上げない。
        # エスケープ、UTF-8 の ED 始まり、UTF-16/32 の NUL がない通常の本文は再変換不要。
        if b"\\ud" in body or b"\\uD" in body or b"\xed" in body or b"\0" in body:
            _bytes(row)
    except (ValueError, RecursionError) as e:
        raise SaveError(f"{path.name}: 保存の中身を読み取れません") from e
    if (not isinstance(row, dict) or not isinstance(row.get("state"), dict) or not row["state"]
            or "design" not in row or not isinstance(row["design"], (dict, type(None)))):
        raise SaveError(f"{path.name}: 状態または作品の版の形式が不正です")
    return row


def candidates(path, keep=20, *, design=None):
    """新しい順に (場所, 読み込んだ状態, 読めない理由) を返す。使う候補までしか読まない。"""
    for place, state, error in _candidate_results(path, keep, design=design):
        yield place, state, str(error) if error is not None else None


def _candidate_results(path, keep=20, *, design=None, observed=None):
    """旧保存へ進む判断には、読み直した見出しでなく最初に失敗した理由を使う。"""
    _check_keep(keep)
    path = Path(path)
    for n in range(keep + 1):
        place = older(path, n) if n else path
        try:
            # 欠番だけを飛ばす。リンク切れを欠番扱いすると旧形式へ誤って進んでしまう。
            if n:
                if observed is not None:
                    # 調査中にエラーになっても候補の場所は残す。再開後に
                    # 保護が解けて読めるようになった控えを次の保存で隠さない。
                    observed[place] = None
                version = _slot_info(place)
                if observed is not None:
                    observed[place] = version
                if version is None:
                    continue
            state = load(place, design)
        except (SaveError, OSError) as e:
            yield place, None, e
        else:
            yield place, state, None


def places(path, keep=20):
    """新しい順の (場所, 読めない理由または None)。"""
    for place, _, why in candidates(path, keep):
        yield place, why


def latest(path, design=None, keep=20):
    """使える中で最も新しい保存 → (状態, 使った場所, 使えなかった理由の列)。"""
    reasons = []
    for place, state, why in candidates(path, keep, design=design):
        if why is None:
            return state, place, reasons
        reasons.append(why)
    raise SaveError("使える保存がありません。"+" / ".join(reasons))


def resume(state, quest=None):
    """load の結果から進行を戻す → {名前: 戻した物}。途中で失敗したら、quest は戻す前のまま。"""
    out = {}
    try:
        if "cues" in state:
            out["cues"] = Conductor.restore(state["cues"])
        if "quest" in state:
            if quest is None:
                raise SaveError("進行を戻す QuestSession を渡してください")
            before = quest.snapshot()
            try:
                quest.restore(state["quest"])
            except Exception:
                quest.restore(before)
                raise
            out["quest"] = quest
    except SaveError:
        raise
    except (ValueError, KeyError, TypeError, IndexError) as e:
        raise SaveError(f"保存の中身を戻せません: {type(e).__name__}: {e}") from e
    return out
