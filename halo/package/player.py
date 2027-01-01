# Copyright (c) 2026 Lida
"""出来たアプリの中で動く側（GB01）。設定・保存・記録は、遊ぶ人のフォルダ（%LOCALAPPDATA%/題名）に置き、アプリのフォルダへは書かない。"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import stat
import sys
import tempfile
import time
import unicodedata
import zlib

APP = Path(__file__).resolve().parents[2]


def safe(name):
    """ファイル名に使える形"""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name)).strip(" .")
    return ("_" + s if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", s.split(".")[0]) else s)[:80] or "game"


def _entry(path):
    """読めない場所と未作成の場所を区別する。"""
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _linked(entry):
    return stat.S_ISLNK(entry.st_mode) or bool(getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _private_file(entry):
    return not _linked(entry) and stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1


def _damaged(path):
    raise RuntimeError(f"保存先の記録を確認できません。別の場所には保存しません。元の状態に戻してから起動してください（{path}）")


def _matches_title(marker, title):
    """記録なしは旧版、別題名は衝突、壊れた記録は起動を止める。"""
    entry = _entry(marker)
    if entry is None:
        return None
    if _linked(entry) or not stat.S_ISREG(entry.st_mode):
        _damaged(marker)
    # 別の大きなファイルが置かれても、起動時に丸ごと読まない。
    limit = max(65536, len(title.encode("utf8")))
    try:
        with marker.open("rb") as f:
            raw = f.read(limit + 1)
        if len(raw) > limit:
            _damaged(marker)
        owner = raw.decode("utf8")
    except UnicodeDecodeError:
        _damaged(marker)
    if not owner.strip():
        _damaged(marker)
    if owner == title:
        return True
    # 記号・大小・文字数の違いで同じ保存名になる別作品だけ、別の候補へ進む。
    if safe(owner).casefold() == safe(title).casefold():
        return False
    _damaged(marker)


def _owns_home(folder, title):
    """元の題名で照合する。記号の置換・80文字の制限で別作品が同じ名前になり得る。"""
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / ".halo-title"
    logs = (folder / "log.txt", folder / "log_前回.txt")
    data = title.encode("utf8")
    if _linked(folder.lstat()):
        return False
    owned = _matches_title(marker, title)
    if owned is False:
        return False
    found = {}
    files = (*logs, folder / "play.display.json")
    for p in (*files, folder / "saves", folder / "compute", folder / "cache", folder / "cache/halo_shader_cache"):
        entry = _entry(p)
        if entry is None:
            continue
        found[p] = entry
        valid = _private_file(entry) if p in files else not _linked(entry) and stat.S_ISDIR(entry.st_mode)
        if not valid:
            if owned:
                _damaged(p)
            return False
    if owned:
        return True

    # 旧版は起動ログの先頭に「題名 版 LidaHaloEngine エンジンの版」を残している。
    # 別作品のログや所有者の分からない保存は、移動・採用・上書きをしない。
    known = False
    for log in logs:
        if log in found and found[log].st_size:
            with log.open("r", encoding="utf8", errors="replace") as f:
                line = unicodedata.normalize("NFC", f.readline(4096).rstrip("\r\n"))
            if not re.fullmatch(re.escape(title) + r" \d{1,5}(?:\.\d{1,5}){0,2} LidaHaloEngine \S+", line):
                return False
            known = True
    if not known and any(p not in logs for p in folder.iterdir()):
        return False

    # 同時に初回起動しても、先に確定した題名を書き換えない。
    f = tempfile.NamedTemporaryFile(dir=folder.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(data)
        if os.name == "nt":
            tmp.rename(marker)
        else:
            marker.hardlink_to(tmp)
    except FileExistsError:
        winner = _matches_title(marker, title)
        if winner is None:
            _damaged(marker)
        return winner
    finally:
        tmp.unlink(missing_ok=True)
    return True


def _home(info):
    if sys.platform == "win32":
        cands = (os.environ.get("HALO_GAME_HOME"), os.environ.get("LOCALAPPDATA"), os.environ.get("TEMP"))
    elif sys.platform == "darwin":
        cands = (
            os.environ.get("HALO_GAME_HOME"),
            Path.home() / "Library" / "Application Support",
            os.environ.get("TMPDIR"),
            os.environ.get("TEMP"),
            "/tmp",
        )
    else:
        cands = (
            os.environ.get("HALO_GAME_HOME"),
            os.environ.get("XDG_DATA_HOME"),
            Path.home() / ".local" / "share",
            os.environ.get("TMPDIR"),
            os.environ.get("TEMP"),
            "/tmp",
        )
    title = unicodedata.normalize("NFC", info["title"])
    name = safe(info["title"])
    suffix = hashlib.sha256(title.encode("utf8")).hexdigest()[:16]
    for base in cands:
        if not base:
            continue
        # 起動後にアプリ内へ chdir しても、ログ・設定・進行の置き場を変えない。
        base = Path(base).absolute()
        primary = base / name
        alternate = base / f"{name[:60]}-{suffix}"
        try:
            # 先に使われた方が移動しても、分けた後の保存先を使い続ける。
            try:
                entry = _entry(alternate)
            except NotADirectoryError:
                continue  # 指定された基点にフォルダを作れない。
            # 題名ごとの場所に進行や設定が残っていれば、先に旧ログで題名を照合する。
            # 確認できないときは通常名や他の基点に新しい進行を作らない。
            has_alternate = entry is not None and stat.S_ISDIR(entry.st_mode) and not _linked(entry)
            saved = has_alternate and any(_entry(alternate / n) is not None
                                          for n in ("saves", "play.display.json"))
            separate = has_alternate and (saved or _entry(alternate / ".halo-title") is not None
                                          or any((log := _entry(alternate / n)) is not None and log.st_size
                                                 for n in ("log.txt", "log_前回.txt")))
            for p in ((alternate, primary) if separate else (primary, alternate)):
                existing = _entry(p)
                if existing is not None and not stat.S_ISDIR(existing.st_mode):
                    continue
                try:
                    owned = _owns_home(p, title)
                except OSError:
                    if existing is not None:
                        raise
                    # 初回作成に失敗した場合だけ、次の保存場所を試す。
                    break
                if owned:
                    # 初回でも題名を記録した後に別の場所を使うと、次回の起動で進行が見えなくなる。
                    (p / "log.txt").open("a").close()
                    return p
                if saved and p == alternate:
                    _damaged(alternate / ".halo-title")
        except OSError as error:
            raise RuntimeError(f"保存先を確認できません。別の場所には保存しません（{base}、{error}）") from error
    raise RuntimeError("設定と保存を置く場所がありません")


def _shaders(home):
    """変換済みのシェーダーを、描画DLLが読む場所（一時フォルダの下）へ写す。遊ぶ人のPCで変換を待たせない"""
    place = home / "cache"
    seed = place / "halo_shader_cache"
    # 初回の保存先確認とキャッシュ作成の間に別の場所を指すようになっていないか確認する。
    for folder in (place, seed):
        folder.mkdir(exist_ok=True)
        entry = folder.lstat()
        if _linked(entry) or not stat.S_ISDIR(entry.st_mode):
            _damaged(folder)
    if sys.platform == "win32":
        os.environ["TMP"] = os.environ["TEMP"] = str(place)
        for p in (APP / "shaders").glob("*.cso"):
            q = seed / p.name
            cached = _entry(q)
            if cached is not None and not _private_file(cached):
                _damaged(q)
            if cached is None or cached.st_size != p.stat().st_size:
                shutil.copyfile(p, q)
    return seed


def _read_baked_bin(path):
    if not path.is_file():
        return None
    raw = path.read_bytes()
    return pickle.loads(zlib.decompress(raw)) if raw else None


def _baked(info):
    table = {(APP / k).resolve(): APP / v for k, v in info["baked"].items()}
    def find(path):
        folder = table.get(Path(path).resolve())
        if not folder:
            return None
        clips_p = folder / "clips.pkl"
        return dict(
            clips=pickle.loads(clips_p.read_bytes()) if clips_p.is_file() else None,
            sway=_read_baked_bin(folder / "sway.bin"),
            bank=_read_baked_bin(folder / "bank.bin"),
        )
    return find


def _opened(g):
    """窓とタスクバーに、exe に入れたアイコンを出す（Windows のみ）"""
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as w
        u = ct.WinDLL("user32")
        k = ct.WinDLL("kernel32")
        k.GetModuleHandleW.restype = w.HMODULE
        k.GetModuleHandleW.argtypes = [w.LPCWSTR]
        u.LoadImageW.restype = w.HANDLE
        u.LoadImageW.argtypes = [w.HINSTANCE, ct.c_void_p, w.UINT, ct.c_int, ct.c_int, w.UINT]
        u.SendMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
        mine, me = [], os.getpid()
        kind = ct.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        def look(h, _):
            n, name = w.DWORD(), ct.create_unicode_buffer(64)
            u.GetWindowThreadProcessId(w.HWND(h), ct.byref(n))
            u.GetClassNameW(w.HWND(h), name, 64)
            if n.value == me and name.value != "HaloLoading" and u.IsWindowVisible(w.HWND(h)):
                mine.append(h)
            return True
        u.EnumWindows(kind(look), 0)
        for h in mine:
            for size, metric in ((1, 11), (0, 49)):             # 大きい方・小さい方
                icon = u.LoadImageW(k.GetModuleHandleW(None), 1, 1, u.GetSystemMetrics(metric), u.GetSystemMetrics(metric + 1), 0)
                if icon:
                    u.SendMessageW(h, 0x80, size, icon)
    if os.environ.get("HALO_GAME_QUIET"):                   # 音を出さない確かめ用
        g.bank.quiet(True)


def _loaded_dlls():
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as w
        k = ct.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = w.HANDLE
        k.K32EnumProcessModules.argtypes = [w.HANDLE, ct.c_void_p, w.DWORD, ct.POINTER(w.DWORD)]
        k.GetModuleFileNameW.argtypes = [w.HMODULE, w.LPWSTR, w.DWORD]
        a, n = (w.HMODULE * 2048)(), w.DWORD()
        k.K32EnumProcessModules(k.GetCurrentProcess(), a, ct.sizeof(a), ct.byref(n))
        out = []
        for h in a[:n.value // ct.sizeof(w.HMODULE)]:
            b = ct.create_unicode_buffer(32768)
            k.GetModuleFileNameW(h, b, 32768)
            out.append(b.value)
        return out
    if sys.platform.startswith("linux"):
        out = set()
        try:
            for line in Path("/proc/self/maps").read_text("utf8", errors="replace").splitlines():
                parts = line.split(None, 5)
                if len(parts) == 6:
                    path = parts[5].strip()
                    if path.startswith("/") and (path.endswith(".so") or ".so." in path):
                        out.add(path)
        except OSError:
            pass
        return sorted(out)
    if sys.platform == "darwin":
        import ctypes as ct
        d = ct.CDLL(None)
        d._dyld_get_image_name.restype = ct.c_char_p
        return sorted(d._dyld_get_image_name(i).decode("utf8", "replace") for i in range(d._dyld_image_count()))
    return []


def _alert(title, text):
    """macOS の知らせ。文は引数で渡す（中の記号を命令として読ませない）"""
    import subprocess
    subprocess.run(["/usr/bin/osascript", "-e", "on run a", "-e", 'display alert (item 1 of a) message (item 2 of a) as critical', "-e", "end run", title, text],
                   capture_output=True, timeout=600)


def _test(info, spec, began):
    """作った直後の確かめ。窓を出さずに動かし、アプリの外を開かないか・待ち時間・絵を返す"""
    opened = set()
    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            opened.add(os.path.abspath(os.fsdecode(args[0])))
    sys.addaudithook(hook)
    from .. import play
    said, way = {}, []
    def script(k, i, g):
        way.append([round(float(x), 3) for x in g.pos])
        for key in spec.get("keys", {}).get(str(k), ()):
            i.hit[key] = 1
        if k == 0:
            said["ready_s"] = round(time.time() - began, 2)
            said["ready_cpu_s"] = round(time.process_time(), 2)     # 混んだPCでも比べられる、計算そのものの時間
            if spec.get("sound"):                                   # 音は窓を出す時にだけつながるので、ここでも通す
                g.bank.connect()
                said["sound"] = dict(on=g.bank.d is not None, notes=list(g.bank.notes))
        i.down[ord("W")] = k % 60 < 45
        i.down[ord("D")] = 60 <= k % 180 < 90
        if k % 75 == 40:
            i.hit[32] = 1
        if k == spec["frames"] - 1 and spec.get("shot"):
            from ..core.render import save
            save(spec["shot"], g.draw(True))
        return k < spec["frames"]
    r = play.run(APP / spec["stage"], show=False, script=script, control=info["control"], player=dict(title=info["title"], save=Path(spec["home"]) / "saves/play.save"))
    return dict(r, **said, way=way, opened=sorted(opened), dlls=_loaded_dlls(), modules=sorted(m for m in sys.modules if m.split(".")[0] == "halo"))


def _open_log(home):
    """前回の診断を移せない場合は、同じファイルにだけ追記する。"""
    current, previous = home / "log.txt", home / "log_前回.txt"
    before = current.lstat()  # _home が空のログを用意している。
    if not _private_file(before):
        _damaged(current)
    if before.st_size:
        old = _entry(previous)
        if old is not None and not _private_file(old):
            _damaged(previous)
        try:
            os.replace(current, previous)
        except OSError:
            pass
        else:
            # 別の起動が先にログを作ったら、その内容を消さない。
            return current.open("x", encoding="utf8", buffering=1)
    log = current.open("a", encoding="utf8", buffering=1)
    try:
        opened = os.fstat(log.fileno())
        if (opened.st_nlink != 1 or not os.path.samestat(before, opened)
                or not os.path.samestat(opened, current.lstat())):
            _damaged(current)
        if opened.st_size:
            log.write("\n")
        return log
    except BaseException:
        log.close()
        raise


def main():
    began = time.time()
    if sys.platform != "win32":
        os.environ.setdefault("HALO_RENDER", "sdl")
    info = json.loads((APP / "game.json").read_text("utf8"))
    test = os.environ.get("HALO_GAME_TEST")
    log = None
    try:
        home = _home(info)
        log = _open_log(home)
        sys.stdout = sys.stderr = log
        print(info["title"], info["version"], "LidaHaloEngine", info["engine"])
        if home.name != safe(info["title"]):
            print("同名のフォルダの内容を保護するため、設定と進行は別の場所に保存します", home)
        seed = _shaders(home)
        os.chdir(APP)
        spec = json.loads(Path(test).read_text("utf8")) if test else {}
        if spec.get("profile"):
            import cProfile
            meter = cProfile.Profile()
            meter.enable()
        from .. import graphics, play, stage
        from ..core import compute
        compute.CACHE = home / "compute"                         # アプリの中へは書かない（置き場所によっては書けず、Mac では署名が合わなくなる）
        from .figure import Keep
        play.BAKED = _baked(info)
        stage.KEEP = Keep({(APP / k).resolve().parent: APP / v / "figure.bin" for k, v in info["baked"].items()})
        if test:
            before = {p.name for p in seed.iterdir()}
            out = _test(info, dict(spec, home=str(home)), began)
            if spec.get("profile"):
                meter.disable()
                meter.dump_stats(spec["profile"])
            out["compiled"] = sorted({p.name for p in seed.iterdir()} - before)
            Path(spec["report"]).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), "utf8")
            return 0
        mine = home / "play.display.json"
        cfg = graphics.Display.read(mine if mine.is_file() else (APP / info["project"]).with_name("play.display.json"))
        play.run(APP / info["project"], display=cfg, settings_path=mine, control=info["control"],
                 player=dict(title=info["title"], save=home / "saves/play.save", opened=_opened))
        return 0
    except BaseException as e:
        if isinstance(e, SystemExit) and not e.code:
            return 0
        import traceback
        traceback.print_exc(file=log or sys.__stderr__)
        if test:
            try:
                spec = json.loads(Path(test).read_text("utf8"))
                Path(spec["report"]).write_text(json.dumps(dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), ensure_ascii=False), "utf8")
            except OSError:
                pass
        else:
            if sys.platform == "win32":
                import ctypes
                ctypes.windll.user32.MessageBoxW(None, f"ゲームを続けられません。\n\n{e}\n\n記録　{log.name if log else 'なし'}", info["title"], 0x10010)
            elif sys.platform == "darwin":
                _alert(info["title"], f"続けられません。\n\n{e}\n\n記録　{log.name if log else 'なし'}")
            else:
                print(f"ゲームを続けられません：{e}\n記録：{log.name if log else 'なし'}", file=sys.__stderr__)
        return 3
