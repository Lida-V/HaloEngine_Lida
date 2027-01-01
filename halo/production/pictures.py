# Copyright (c) 2026 Lida
"""制作の写しに入れる設定画を、中身ごとに1つだけ保存する。

人物の制作は「原本」と「編集後の人物」の2か所へ作品を写す。設定画は1作品で約130 MBあり、丸ごと書くと試すたびに増えた。
置き場（work/cache/designs）に中身のSHA-256を名前にして1つ置き、写しはそこへつなぐ（ハードリンク）。

- 元の作品とはつながない。写しが壊れても作品は変わらず、作品を描き替えても過去の写しは変わらない
- つなぐ前に置き場の中身を確認する。違っていてほかの写しがなければ、置き場を残して独立した写しにする
- 別のドライブやリンクを作れない場所では、従来どおり書き込む
- 写しの絵を変えるときは、別名で書いてから置き換える。同じファイルへ上書きすると、同じ絵の写しすべてに及ぶ"""
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import time
from uuid import uuid4

from ..core.geom import ROOT
from ..file_move import move_new

STORE = ROOT/"work/cache/designs"
KINDS = (".png",".jpg",".jpeg",".webp")
SMALL = 64*1024      # これより小さい絵は、分けて置いても容量が変わらない
LINKS = 1000         # NTFS は1つの実体に1023個まで
SPARE = 24*3600      # どこからも使われなくなった絵を残しておく秒数


def _local_store():
    return stat.S_ISDIR(STORE.lstat().st_mode) and not getattr(STORE, "is_junction", lambda: False)()


def _same(a, b, *, moved=False):
    # 移動・リンクの作成で状態変更時刻は変わる。
    return (stat.S_ISREG(b.st_mode) and os.path.samestat(a, b)
            and a.st_size == b.st_size and a.st_mtime_ns == b.st_mtime_ns
            and (moved or a.st_ctime_ns == b.st_ctime_ns))


def _matches(path, info, content=None):
    """1 MiBずつ照合。整理時だけは元データがないため、名前のハッシュと比べる。"""
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    if content is None:
        digest = sha256()
    elif info.st_size != len(content):
        return False
    with open(path, "rb", opener=opener) as stream:
        # Windows の lstat と fstat では ctime の意味が違う。別方式の間は
        # 作成時刻を比べ、同じ方式で読んだ前後は変更時刻も比べる。
        opened = os.fstat(stream.fileno())
        if (not _same(info, opened, moved=os.name == "nt")
                or getattr(info, "st_birthtime_ns", None) != getattr(opened, "st_birthtime_ns", None)):
            return False
        offset = 0
        while offset < info.st_size:
            block = stream.read(min(info.st_size - offset, 1024 * 1024))
            if not block:
                return False
            if content is None:
                digest.update(block)
            elif block != content[offset:offset + len(block)]:
                return False
            offset += len(block)
        if not _same(opened, os.fstat(stream.fileno())):
            return False
    current = path.lstat()
    return (_same(info, current) and current.st_nlink == info.st_nlink
            and (content is not None or digest.hexdigest() == path.stem))


def _write_new(path, content):
    with path.open("xb") as stream:
        if stream.write(content) != len(content):
            raise OSError(f"制作の写しの書き込みが途中で止まりました: {path}")
        stream.flush()
        written = os.fstat(stream.fileno())
    info = path.lstat()
    # Windowsでは閉じた時に更新時刻が確定する。
    if (written.st_size != len(content) or info.st_nlink != 1
            or not stat.S_ISREG(info.st_mode) or not os.path.samestat(written, info)
            or info.st_size != len(content) or (os.name != "nt" and not _same(written, info))):
        raise OSError(f"書き込み中に制作の写しが変わりました: {path}")
    if not _matches(path, info, content):
        raise OSError(f"書き込んだ制作の写しが元の内容と一致しません: {path}")
    return info


def _retire(blob, info):
    """確認済みの画像だけを置き場から外す。退避直前に入った別の保存は元へ戻す。"""
    aside = blob.with_name(f"{uuid4().hex}.retire")
    try:
        move_new(blob, aside)
    except OSError:
        # 改名が済んでから時刻の復元に失敗する場合もある。
        if not os.path.lexists(blob) and os.path.lexists(aside) and os.path.samestat(info, aside.lstat()):
            move_new(aside, blob)
        raise
    try:
        saved = aside.lstat()
        if (not _same(info, saved, moved=True) or saved.st_nlink != info.st_nlink
                or not saved.st_mode & 0o222):
            raise OSError(f"退避中に設定画が変わりました: {blob}")
        aside.unlink()
    except OSError:
        # 元の場所にさらに別の保存が来ていれば退避先もそのまま残す。
        move_new(aside, blob)
        raise


def _keep(blob, content):
    """置き場の絵が中身・本数とも使えるかを見て、だめなら新しい実体へ替える。前の実体を使う写しはそのまま残る"""
    try:
        info = blob.lstat()
    except FileNotFoundError:
        info = None
    else:
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"設定画の置き場が通常ファイルではありません: {blob}")
        if not info.st_mode & 0o222:
            raise OSError(f"読み取り専用の設定画は共有しません: {blob}")
        if info.st_nlink < LINKS and _matches(blob, info, content):
            return info
        if info.st_nlink == 1:
            # 別の保存がこの名前に入った可能性がある。唯一の実体を失わず独立した写しにする。
            raise OSError(f"置き場の名前と中身が一致しません: {blob}")
    temp = blob.with_name(f"{uuid4().hex}.tmp")
    written = _write_new(temp, content)
    try:
        if info is not None:
            if not _same(info, blob.lstat()):
                raise OSError(f"保存中に設定画が変わりました: {blob}")
            _retire(blob, info)
        move_new(temp, blob)
    except OSError:
        # 配置に失敗した時に別の保存が残っていれば触らない。
        if (_same(written, temp.lstat()) and _matches(temp, written, content)
                and _same(written, temp.lstat())):
            temp.unlink()
        raise
    ready = blob.lstat()
    if not _same(written, ready, moved=True):
        raise OSError(f"配置後に設定画が変わりました: {blob}")
    return ready


def put(path, content):
    """path へ content を置く → 共有できたか。path は新しいファイルに限る"""
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(f"{path} はすでにあります")
    if path.suffix.lower() in KINDS and len(content)>=SMALL:
        linked = None
        try:
            STORE.mkdir(parents=True,exist_ok=True)
            if _local_store() and STORE.stat().st_dev==path.parent.stat().st_dev:
                blob = STORE/(sha256(content).hexdigest()+path.suffix.lower())
                ready = _keep(blob,content)
                os.link(blob,path)
                linked = ready
        except OSError:
            if os.path.lexists(path):
                raise
        if linked is not None:
            if not _same(linked, path.lstat(), moved=True):
                raise OSError(f"共有中に制作の写しが変わりました: {path}")
            return True
    # 初回の確認後やリンクの失敗直後に同名で保存されても上書きしない。
    _write_new(path, content)
    return False


def sweep(spare=SPARE):
    """どの写しからも使われていない絵を置き場から外す → 空けたバイト数。つながっている絵には触らない"""
    freed,now = 0,time.time()
    try:
        if not _local_store():
            return 0
        entries = list(os.scandir(STORE))
    except OSError:
        return 0
    for entry in entries:
        stem, suffix = os.path.splitext(entry.name)
        if suffix not in KINDS or not re.fullmatch("[0-9a-f]{64}", stem):
            continue
        try:
            info = os.stat(entry.path, follow_symlinks=False)  # Windowsの scandir はリンク数を返さない
            if (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and now - info.st_mtime > spare
                    and info.st_size >= SMALL and info.st_mode & 0o222
                    and _matches(Path(entry.path), info)):
                _retire(Path(entry.path), info)
                freed += info.st_size
        except OSError:
            continue
    return freed
