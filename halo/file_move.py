# Copyright (c) 2026 Lida
"""既存のファイルを置換しない移動と入れ替え。配布版の更新・復旧でも使うため標準ライブラリのみ。"""
import errno
import os
import stat
import sys
import uuid

# ディスクの形式が命令に対応していない時の番号。macOSのexFATは45、Linuxの /mnt/c（WSL）は EINVAL
UNSUPPORTED = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS} | ({errno.EINVAL} if sys.platform == "linux" else set())


def parent_guard(path, label, error):
    """未作成の保存先は、一番近い既存フォルダの実体と最終的な行き先を覚える。"""
    parent = path.parent
    target = parent.resolve()
    anchor = parent
    while True:
        try:
            initial = anchor.stat()
            break
        except FileNotFoundError:
            if anchor == anchor.parent:
                raise
            anchor = anchor.parent

    def check():
        message = f"{label}の出力先フォルダが変更されたため、保存を中止しました（{path}）"
        try:
            same = parent.resolve() == target and os.path.samestat(initial, anchor.stat())
        except (OSError, RuntimeError) as exc:
            raise error(message) from exc
        if not same:
            raise error(message)
    return check


def _special(src, dest, *, swap):
    """OSの1命令で「空いた名前へ移す」「入れ替える」を行う。"""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        # macOS sys/stdio.h の RENAME_SWAP と RENAME_EXCL
        move = libc.renamex_np
        move.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        args = (os.fsencode(src), os.fsencode(dest), 0x2 if swap else 0x4)
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        # AT_FDCWD、RENAME_EXCHANGE と RENAME_NOREPLACE。相対指定は呼び出し元のまま。
        move = libc.renameat2
        move.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        args = (-100, os.fsencode(src), -100, os.fsencode(dest), 2 if swap else 1)
    else:
        raise OSError("この環境では上書きしないファイル移動を利用できません")
    if move(*args) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(src), None, str(dest))


def _swaps(path):
    """macOS：このディスクは入れ替えに対応しているか。FAT32では、対応していないのに命令が「成功」と返り、
    入れ替えずに相手のファイルが消えた。ディスクの申告（getattrlist の VOL_CAP_INT_RENAME_SWAP）を先に見る。"""
    import ctypes

    class Wanted(ctypes.Structure):          # sys/attr.h の struct attrlist
        _fields_ = [("count", ctypes.c_ushort), ("reserved", ctypes.c_ushort)] + [
            (n, ctypes.c_uint32) for n in ("common", "vol", "dir", "file", "fork")]
    want = Wanted(5, 0, 0, 0x80000000 | 0x00020000, 0, 0, 0)      # ATTR_VOL_INFO | ATTR_VOL_CAPABILITIES
    got = (ctypes.c_uint32 * 9)()             # 長さ、対応する機能4語、申告が有効な機能4語
    folder = os.path.dirname(os.path.abspath(os.fspath(path)))
    if ctypes.CDLL(None).getattrlist(os.fsencode(folder), ctypes.byref(want), got, ctypes.c_size_t(ctypes.sizeof(got)), ctypes.c_uint32(0)):
        return False
    return bool(got[2] & got[6] & 0x00040000)


def _claim(src, dest):
    """命令に対応していないディスク用。先に空の名前を取り、既にあれば止まる。"""
    if stat.S_ISDIR(os.lstat(src).st_mode):
        os.mkdir(dest)                     # 既にあれば FileExistsError
        try:
            os.rename(src, dest)           # 空のフォルダにだけ重なる。間に何か入れば、OSが断る
        except BaseException:
            try:
                os.rmdir(dest)             # 中身があれば消えない
            except OSError:
                pass
            raise
        return
    try:
        os.link(src, dest, follow_symlinks=False)
    except FileExistsError:
        raise
    except (OSError, NotImplementedError):
        pass                               # ハードリンクも無い（exFAT・FAT）
    else:
        try:
            os.unlink(src)
        except BaseException:
            os.unlink(dest)
            raise
        return
    os.close(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    mine = os.lstat(dest)

    def untouched():
        now = os.lstat(dest)
        return (now.st_ino, now.st_size, now.st_mtime_ns) == (mine.st_ino, 0, mine.st_mtime_ns)
    try:
        # この確認と改名の間だけは、同じ名前を直接開いて書く別のソフトを防げない。move_new どうしは、名前を取る所で止まる。
        if not untouched():
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(src), None, str(dest))
        os.rename(src, dest)
    except BaseException:
        try:
            if untouched():
                os.unlink(dest)
        except OSError:
            pass
        raise


def move_new(src, dest):
    """確認と改名の間に別の保存が入っても、相手のファイルを置き換えない。"""
    if os.name == "nt":
        return src.rename(dest)
    before = os.lstat(src)
    try:
        _special(src, dest, swap=False)
    except OSError as error:
        if error.errno not in UNSUPPORTED:
            raise
        _claim(src, dest)
    _keep_time(dest, before)
    return dest


def _keep_time(path, before):
    """macOSのFAT32は、移すだけで更新時刻を今に書き換える。呼び出し元は「中身が変わった」と見るので、元へ戻す。"""
    now = os.lstat(path)
    if (stat.S_ISREG(now.st_mode) and now.st_mtime_ns != before.st_mtime_ns
            and (now.st_dev, now.st_ino, now.st_size) == (before.st_dev, before.st_ino, before.st_size)):
        os.utime(path, ns=(now.st_atime_ns, before.st_mtime_ns))


def swap(a, b):
    """2つのファイルを入れ替える（macOS・Linux）。対応していないディスクでは、b を隣へよけて順に移す。
    途中で失敗したら元へ戻し、戻せない時は、よけた場所を知らせる。"""
    if sys.platform != "darwin" or _swaps(b):
        try:
            return _special(a, b, swap=True)
        except OSError as error:
            if error.errno not in UNSUPPORTED:
                raise
    os.lstat(a)
    aside = os.path.join(os.path.dirname(os.fspath(b)), f".{uuid.uuid4().hex}.swap")
    move_new(b, aside)
    try:
        move_new(a, b)
    except BaseException as error:
        try:
            move_new(aside, b)
        except OSError:
            raise OSError(f"入れ替えの途中で止まりました。元のファイルは {aside} にあります（{error}）") from error
        raise
    try:
        move_new(aside, a)
    except OSError as error:
        raise OSError(f"入れ替えの途中で止まりました。前のファイルは {aside} にあります（{error}）") from error
