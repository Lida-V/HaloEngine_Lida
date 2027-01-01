# Copyright (c) 2026 Lida
"""OS別の配布用ZIPを作り、展開した先で検査・更新・復旧する（OS10、標準ライブラリだけ）。

    python -m halo.release build --target linux-amd64 --out work/OS10     作る（制作機）。win32-amd64・linux-amd64・darwin-arm64（仮）
    python -m halo.release check                                         今の場所のファイルが、配った物と同じか
    python -m halo.release update 新しい.zip                              入れ替える。途中で失敗したら自動で元へ戻す
    python -m halo.release restore                                       直前の版へ戻す

作るときはコミット（既定は HEAD）の中身を使う。ほかの人が編集中のファイルを混ぜないため。--worktree で今の作業フォルダから作れる。
入れる物は assets/release_manifest.json の allow だけ（halo/release_audit.py）。Windows は描画の開始に engine の
シェーダー本文が要るため、判断待ち（review）として一覧に残す。自分で足した作品は、更新しても触らない。
"""
import argparse
import ast
from contextlib import ExitStack, contextmanager, suppress
from graphlib import CycleError, TopologicalSorter
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
import zipfile
import zlib

if __package__:
    from .file_move import move_new as _move_new
else:  # halo/release_audit.py 単体でも PNG の検査を共用する。
    from file_move import move_new as _move_new

ROOT = Path(__file__).resolve().parents[1]
INFO, STATE = "release.json", ".halo_update"
UPDATE_LOCK = STATE + ".lock"
SAVED = f"{STATE}/saved.json"
TARGETS = ("win32-amd64", "linux-amd64", "darwin-arm64")
MAC_LIVE = "bin/native/darwin-arm64/modelkit_live.dylib"
SHADERS = ("shaders", "lighting_post", "moving_bounce", "wave_surface", "vfx", "temporal")
NEEDS = "numpy scipy pillow"
START_JA = """LidaHaloEngine（{target}）

展開したフォルダで、Python 3.12 以降を使います。
{prep}1. 基本の部品を入れる    python -m pip install {needs}
2. 動作を確かめる        python -m halo doctor --run --only still compute expression sdl sound mixer rubble pierce render
3. 見本を描く            python -m halo render projects/sample
   読む物と、使える素材・演技の一覧は python -m halo guide（目安です。従わなくてかまいません）
4. 見本のゲームを遊ぶ    python -m halo play projects/treasure --control quest
   初回は動きの計算に時間がかかります。F2 で進行を保存し、保存完了を待って終了します。
   再開するときは同じコマンドで起動し、F3 を押します。Ctrl+S は作品の編集内容を保存します。
※ 自分の新規プロジェクトはエンジンフォルダの外（既定: Documents/LidaHaloProjects、環境変数 HALO_PROJECTS_DIR で変更可）に作成されます。
   エンジン内部への新規作成は抑止されます（同梱の projects/sample 等は参照・実行専用）。

追加機能
   VFX の画像出力には OpenCV が必要です。上と同じ Python で次の順に実行します。
   python -m pip install opencv-python
   python -m halo vfx seal --out 確認図
{more}
ファイルの検査は python -m halo.release check、更新は python -m halo.release update 新しい.zip、
元の版へ戻すときは python -m halo.release restore。
配布後に編集したファイルは更新時に .halo_update/old へ退避します。
次の更新では、前回の編集分を .halo_update/edits 以下に保存します。保存先は更新結果の archived_edits で確認できます。
更新・復旧前に見つからなかった配布ファイルは missing_before に表示します。
復旧時は退避時点の編集を戻し、削除された物は戻しません。復旧した編集分は restored_changes、
復旧後も無い物は restored_missing で確認できます。旧形式で編集分を判別できない場合は null です。
非商用利用は無料です。商用利用ライセンス（FANBOX）は https://lida-vt.fanbox.cc/plans を参照してください。
許諾表示は LICENSES と THIRD_PARTY_LICENSES.txt、各 NOTICE.txt、README.md / README.ja.md。
"""
START_EN = """LidaHaloEngine ({target})

Use Python 3.12 or later inside the extracted folder.
1. Install core dependencies   python -m pip install {needs}
2. Verify runtime              python -m halo doctor --run --only still compute expression sdl sound mixer rubble pierce render
3. Render sample scene         python -m halo render projects/sample
4. Play sample game            python -m halo play projects/treasure --control quest
   The first run computes motions and may take a moment. Press F2 to save progress and wait for completion before closing.
   Launch with the same command and press F3 to resume. Press Ctrl+S to save project edits.

Optional features
   VFX image export requires OpenCV. Install it with the same Python and run:
   python -m pip install opencv-python
   python -m halo vfx seal --out preview_out
{more}
Check files with:    python -m halo.release check
Update with:         python -m halo.release update new.zip
Restore previous:    python -m halo.release restore
Files edited after extraction are backed up under .halo_update/old during update.
On the next update, previous edits are archived under .halo_update/edits (reported in archived_edits).
Free for non-commercial use. Commercial licenses (FANBOX): https://lida-vt.fanbox.cc/plans
License notices: LICENSES/, THIRD_PARTY_LICENSES.txt, NOTICE.txt files, README.md / README.ja.md.
"""
# Mac と Ubuntu には python という命令が無い。手順1の前に、使えるようにする。
PREP = {"linux-amd64": """0. 準備（最初の1回）     sudo apt install python3-venv libpulse0 python3-tk ffmpeg
                         python3 -m venv ~/halo-env
   使う前に（端末ごと）  source ~/halo-env/bin/activate
   これで、下の手順の python が使えます（Ubuntu 24.04 の場合）。
   libpulse0 は音に、python3-tk は制作画面に、ffmpeg は動画に使います。
""",
        "darwin-arm64": """0. 準備（最初の1回）     brew install python@3.13 python-tk@3.13 sdl3 molten-vk ffmpeg
                         python3.13 -m venv ~/halo-env
   使う前に（ターミナルごと）  source ~/halo-env/bin/activate
   これで、下の手順の python が使えます。brew が無いときは https://brew.sh の手順で入れます。
   SDL3 と MoltenVK は描画に、ffmpeg は動画に使います。
""",
        "win32-amd64": ""}
MORE_JA = {"linux-amd64": "",
        "darwin-arm64": "Apple Silicon 用。制作机のCPU再生器は同梱。確認は sh halo.sh doctor --run --only modellive modelstudio。\n",
        "win32-amd64": "Windows x64 では Python 3.13 で確認。動画には ffmpeg と ffprobe を入れて PATH に通す。\n"
                        "ゲームを単体にする初回はシェーダーの準備に10分以上かかる場合がある。\n"}
MORE_EN = {"linux-amd64": "Audio requires libpulse0, Studio UI requires python3-tk, and video export requires ffmpeg (install via sudo apt install).\n",
           "darwin-arm64": "For Apple Silicon. CPU playback library for ModelKit is bundled. Check with: sh halo.sh doctor --run --only modellive modelstudio.\n"
                           "Game rendering requires SDL3 and MoltenVK (brew install sdl3 molten-vk). Video export requires ffmpeg.\n",
           "win32-amd64": "Verified on Windows x64 with Python 3.13. Install ffmpeg and ffprobe and add them to PATH for video export.\n"
                          "The first standalone game package build may take over 10 minutes to prepare shaders.\n"}
START = START_JA
MORE = MORE_JA


def _start_text(target, lang=None):
    """配布用 README（はじめに.txt）を言語に合わせて作る。"""
    if lang is None:
        from . import i18n
        lang = i18n.get_lang()
    if lang == "en":
        return START_EN.format(target=target, needs=NEEDS, more=MORE_EN[target])
    return START_JA.format(target=target, needs=NEEDS, prep=PREP[target], more=MORE_JA[target])


class ReleaseError(ValueError):
    def __str__(self):
        """WindowsのOSErrorは、引用符の中の場所の区切りを2つずつ書く。写して開ける形に戻す。"""
        def plain(m):
            return m[0] if re.search(r"(?<!\\)\\(?!\\)", m[0]) else m[0].replace("\\\\", "\\")

        text = super().__str__()
        return re.sub(r"'[^']*'", plain, text) if os.name == "nt" else text


def here():
    m = platform.machine().lower()
    return f"{sys.platform}-{dict(x86_64='amd64', aarch64='arm64').get(m, m)}"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path, expected=None):
    if expected is None:
        expected = _file_state(path)
    with _open_version(path, expected, path.name) as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if not _same_opened(os.fstat(stream.fileno()), expected):
            raise ReleaseError(f"照合中に {path} が変更されました")
        return digest


def modelkit_source(src, sources=None):
    """制作机のCPU再生器。開発機の改行の違いは無視する。"""
    from . import release_audit as audit
    h = hashlib.sha256()
    for name in ("engine/modelkit_live.c", "engine/modelkit_fine.inl"):
        raw = audit._read_regular(src / name) if sources is None else audit._source_bytes(src, name, sources)
        h.update(name.encode() + b"\0" + raw.replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def modelkit_stamp(blob, source):
    return dict(version=1, target="darwin-arm64", sha256=_sha(blob), source_sha256=source, bytes=len(blob))


def _check_mac_live(src, data, sources=None):
    from . import release_audit as audit
    try:
        blob = data[MAC_LIVE]
        stamp = MAC_LIVE + ".json"
        if not isinstance(data[stamp], bytes):
            raise ValueError(stamp)
        info = audit._read_json(stamp, data[stamp])
        if (blob and isinstance(info, dict) and type(info.get("version")) is int
                and type(info.get("bytes")) is int and info == modelkit_stamp(blob, modelkit_source(src, sources))):
            return
    except (KeyError, ValueError, OSError):
        pass
    raise ReleaseError("制作机のCPU再生器が無いか、配布する版と一致しません。Apple Silicon で python3 engine/build_modelkit_live.py --release を実行してください")


def _for(rel, target):
    """そのOSで使うファイルか"""
    win = target.startswith("win32")
    parts = rel.split("/")
    if parts[0] == "bin":
        if len(parts) > 3:
            return parts[2] == target
        if rel in ("bin/gpu/NOTICE.txt",) or rel.startswith("bin/gpu/shaders.bin"):
            return True
        return win
    if rel.endswith(".cmd"):
        return win
    return True


_RULES = "assets/release_manifest.json"


def _plan(src, target):
    from . import release_audit as audit
    try:
        manifest, version = audit._load_manifest(src / _RULES)
        if not manifest.get("required_legal_files"):
            raise ValueError("必須法的ファイルの指定がありません（required_legal_files）")
        files = audit._source_files(src, manifest)
        # 列挙時に一時的に別の版を見ても、その版を規則として同梱しない。
        if _RULES not in files or audit._file_changes({_RULES: version}, {_RULES: files[_RULES]}):
            raise ValueError(f"同梱する検査規則が読み込んだ版と異なります: {_RULES}")
    except (OSError, ValueError) as exc:
        raise ReleaseError(str(exc)) from exc
    match = audit._build_matchers(manifest)
    index_data = None
    kept, review = [], []
    for rel in files:
        kind, _ = audit.classify_path(rel, manifest, _matchers=match)
        if kind == "allow" and _for(rel, target):
            if rel == "assets/motions/index.json":
                try:
                    index_data = audit._source_index(src, files, manifest, match, {"allow"})
                except (OSError, ValueError) as exc:
                    raise ReleaseError(f"{rel}: {exc}") from exc
            kept.append(rel)
    if target.startswith("win32"):
        review = [f"engine/{n}.hlsl" for n in SHADERS] + [f"engine/fsr1/{n}" for n in ("ffx_a.h", "ffx_fsr1.h", "upscale.hlsl")]
    return manifest, index_data, kept, review, files


def snapshot(folder, commit="HEAD", src=ROOT):
    """コミットの中身を folder へ取り出す。→ コミットの番号"""
    git = ["git", "-c", "safe.directory=*", "-C", str(src)]
    try:
        name = subprocess.run([*git, "rev-parse", "--verify", commit + "^{commit}"], capture_output=True, check=True, text=True).stdout.strip()
        tar = Path(folder) / "src.tar"
        subprocess.run([*git, "archive", "--format=tar", "-o", str(tar), name], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise ReleaseError(f"コミット {commit} を取り出せません。git の中で実行するか --worktree を付けてください") from e
    with tarfile.open(tar) as t:
        t.extractall(folder, filter="data")
    tar.unlink()
    return name


def _base_array(stream, size, limit=None, *, unique=False, referenced=None, weighted=None):
    """素体用の数値配列に限り、NPYの見出しから展開後のバイト数を照合する。"""
    prefix = stream.read(8)
    if prefix[:6] != b"\x93NUMPY" or prefix[6:] not in (b"\x01\0", b"\x02\0", b"\x03\0"):
        raise ValueError("NPYの版が不正です")
    width = 2 if prefix[6] == 1 else 4
    length = int.from_bytes(stream.read(width), "little")
    if not 0 < length <= 10000:  # np.load が既定で読む見出しの上限
        raise ValueError("見出しの長さが不正です")
    raw = stream.read(length)
    if len(raw) != length or not raw.endswith(b"\n"):
        raise ValueError("見出しが途中で切れています")
    try:
        header = ast.literal_eval(raw.decode("utf8" if prefix[6] == 3 else "latin1").strip())
    except (ValueError, SyntaxError, TypeError, RecursionError) as exc:
        raise ValueError("見出しを読み取れません") from exc
    if (not isinstance(header, dict) or header.keys() != {"descr", "shape", "fortran_order"}
            or type(header["fortran_order"]) is not bool):
        raise ValueError("見出しの項目が不正です")
    dtype, shape = header["descr"], header["shape"]
    if (not isinstance(dtype, str) or not re.fullmatch(r"[<>|=](?:[iu][1248]|f[248])", dtype)
            or limit is not None and dtype[1] not in "iu"):
        raise ValueError("配列の数値型が不正です")
    if (not isinstance(shape, tuple) or len(shape) not in (1, 2)
            or any(type(n) is not int or n < 0 for n in shape)):
        raise ValueError("配列の形が不正です")
    expected = int(dtype[-1]) * shape[0] * (shape[1] if len(shape) == 2 else 1)
    if 8 + width + length + expected != size:
        raise ValueError("配列の形と長さが一致しません")
    # 圧縮前から壊れている番号や座標はCRCだけでは分からない。全要素を調べる。
    endian = "=" if dtype[0] == "|" else dtype[0]
    if dtype[1] in "iu":
        code = {1: "b", 2: "h", 4: "i", 8: "q"}[int(dtype[-1])]
        fmt = endian + (code.upper() if dtype[1] == "u" else code)
    elif dtype[1] == "f":
        fmt = endian + {"2": "e", "4": "f", "8": "d"}[dtype[-1]]
    # Base は1つの変形キーの頂点番号を添字にして変位を代入する。同じ点の先の値が消えないようにする。
    seen = set() if unique else None
    # M06（quality.mesh.check_weights）と同じく、面が使う頂点だけを数える。
    totals = None
    if weighted is not None and len(shape) == 2 and all(shape):
        totals = dict.fromkeys(weighted, 0.)
        count, bones = shape
        columns = header["fortran_order"]
        offset = 0
    while expected:
        length = min(65536, expected)
        block = stream.read(length)
        if len(block) != length:
            raise ValueError("配列が途中で切れています")
        if limit is not None:
            for index, in struct.iter_unpack(fmt, block):
                if not 0 <= index < limit:
                    raise ValueError(f"参照番号 {index} が範囲外です（参照先 {limit} 件）")
                if referenced is not None:
                    referenced.add(index)
                if seen is not None:
                    if index in seen:
                        raise ValueError(f"変形キーの頂点番号 {index} が重複しています")
                    seen.add(index)
        elif totals is not None:
            for pos, (weight,) in enumerate(struct.iter_unpack(fmt, block), offset):
                if not weight:
                    continue
                if not math.isfinite(weight):
                    raise ValueError("配列に有限でない値があります")
                vertex = pos % count if columns else pos // bones
                if vertex in totals:
                    if weight < 0:
                        raise ValueError(f"頂点{vertex} に負の骨の重みがあります")
                    totals[vertex] += weight
            offset += length // int(dtype[-1])
        elif dtype[1] == "f":
            if not all(math.isfinite(x) for x, in struct.iter_unpack(fmt, block)):
                raise ValueError("配列に有限でない値があります")
        expected -= length
    if totals is not None:
        for vertex, total in totals.items():
            if abs(total - 1.) > .001:
                raise ValueError(f"頂点{vertex} の骨の重みの合計が1から外れています（{total}）")
    return shape


def _check_base_arrays(blob, parts):
    """Baseが参照する配列と、圧縮された中身を標準ライブラリだけで確認する。"""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        # Baseは拡張子を付けずに取得する。0_V と 0_V.npy が共存すると、
        # 検査した 0_V.npy ではなく別の 0_V を読み込む場合がある。
        keys = set()
        for entry in z.infolist():
            key = entry.filename.removesuffix(".npy")
            if key in keys:
                raise ValueError(f"配列名が重複しています {key}")
            keys.add(key)
        for i, part in enumerate(parts):
            fields = ["V", "T", "uv", "col", "mat", "W"]
            fields.extend(f"k{j}{suffix}" for j in range(len(part["keys"])) for suffix in ("i", "d"))
            shapes = {}
            used = set()
            for field in fields:
                name = f"{i}_{field}.npy"
                with z.open(name) as stream:
                    try:
                        limit = None
                        if field == "T" or field.endswith("i"):
                            limit = shapes["V"][0]
                        elif field == "mat":
                            limit = len(part["mats"])
                        shapes[field] = _base_array(stream, z.getinfo(name).file_size, limit,
                                                    unique=field.endswith("i"),
                                                    referenced=used if field == "T" else None,
                                                    weighted=used if field == "W" else None)
                        if field == "V" and not shapes[field][0]:
                            raise ValueError("頂点がありません")
                    except ValueError as exc:
                        raise ValueError(f"{name}: {exc}") from exc
            vertices, faces = shapes["V"][0], shapes["T"][0]
            # Baseは配列を読み込んだ後にJSONの補正を適用する。負の添字は末尾の点を変えてしまう。
            fixes = part.get("uv", [])
            if not isinstance(fixes, list):
                raise ReleaseError(f"部品{i}のuv補正は一覧で指定してください")
            seen = set()
            for j, row in enumerate(fixes):
                if (not isinstance(row, list) or len(row) != 3 or type(row[0]) is not int
                        or not 0 <= row[0] < vertices or not all(map(_base_number, row[1:]))):
                    raise ReleaseError(f"部品{i}のuv補正{j}の頂点番号または座標が不正です")
                if row[0] in seen:
                    raise ReleaseError(f"部品{i}のuv補正で頂点{row[0]}が重複しています")
                seen.add(row[0])
            if not isinstance(part.get("bones"), list):
                raise ValueError(f"部品{i}の骨の一覧が不正です")
            expected = dict(V=(vertices, 3), T=(faces, 3), uv=(vertices, 2), col=(vertices, 3),
                            mat=(faces,), W=(vertices, len(part["bones"])))
            for j in range(len(part["keys"])):
                count = shapes[f"k{j}i"][0]
                expected[f"k{j}i"], expected[f"k{j}d"] = (count,), (count, 3)
            for field, shape in expected.items():
                if shapes[field] != shape:
                    raise ValueError(f"{i}_{field}.npy の形が一致しません（{shapes[field]}、必要 {shape}）")


def _png_rows(width, height, bits, interlace):
    """各行の先頭にあるフィルター番号を含めた長さ。Adam7では各段で行を区切り直す。"""
    passes = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
              (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)) if interlace else ((0, 0, 1, 1),)
    for x, y, dx, dy in passes:
        columns = len(range(x, width, dx))
        if columns:
            stride = 1 + (columns * bits + 7) // 8
            for _ in range(y, height, dy):
                yield stride


def _png_pixels(blocks, rows):
    """大きな画像でも一度に展開するのは64 KiBまで。画像の再構成は行わない。"""
    decoder, remaining = zlib.decompressobj(), 0
    for block in blocks:
        for offset in range(0, len(block), 65536):
            chunk = block[offset:offset+65536]
            while True:
                try:
                    data = decoder.decompress(chunk, 65536)
                except zlib.error:
                    return False
                if decoder.unused_data:
                    return False
                pos = 0
                while pos < len(data):
                    if not remaining:
                        remaining = next(rows, 0)
                        if not remaining or data[pos] > 4:
                            return False
                    used = min(remaining, len(data) - pos)
                    pos += used
                    remaining -= used
                chunk = decoder.unconsumed_tail
                if not chunk and (len(data) < 65536 or decoder.eof):
                    break
    return decoder.eof and not remaining and next(rows, None) is None


def _valid_base_png(blob):
    """チャンクのCRCに加え、画素の圧縮データが最後の行まで読めるか確認する。"""
    if not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    start, blocks, palette = 8, [], 0
    fixed = {b"pHYs": 9, b"gAMA": 4, b"cHRM": 32, b"sRGB": 1}
    seen = set()
    while start + 12 <= len(blob):
        size = int.from_bytes(blob[start:start+4], "big")
        kind = blob[start+4:start+8]
        end = start + 8 + size
        if (start == 8) != (kind == b"IHDR"):
            return False
        if end + 4 > len(blob) or zlib.crc32(memoryview(blob)[start+4:end]) != int.from_bytes(blob[end:end+4], "big"):
            return False
        body = memoryview(blob)[start+8:end]
        if kind == b"IHDR":
            if size != 13:
                return False
            width, height = int.from_bytes(body[:4], "big"), int.from_bytes(body[4:8], "big")
            depth, color, compression, filtering, interlace = body[8:]
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color)
            depths = {0: (1, 2, 4, 8, 16), 3: (1, 2, 4, 8)}.get(color, (8, 16))
            if (not channels or depth not in depths or compression or filtering or interlace > 1
                    or not 0 < width < 2**31 or not 0 < height < 2**31):
                return False
            rows = _png_rows(width, height, depth * channels, interlace)
        elif kind == b"PLTE":
            if (palette or blocks or b"tRNS" in seen or color in (0, 4) or size % 3 or not 0 < size <= 768
                    or color == 3 and size > 3 * 2**depth):
                return False
            palette = size // 3
        elif kind in fixed or kind == b"tRNS":
            # 画素が正常でも、途中で切れた色や解像度の記録は画像の読み込みを止める。
            if blocks or kind in seen:
                return False
            seen.add(kind)
            if kind == b"tRNS":
                if color == 3:
                    if not 0 < size <= palette:
                        return False
                elif size != {0: 2, 2: 6}.get(color):
                    return False
            elif size != fixed[kind]:
                return False
        elif kind == b"IDAT":
            if (color == 3 and not palette) or (blocks and previous != b"IDAT"):
                return False
            blocks.append(body)
        elif kind == b"IEND":
            return size == 0 and end + 4 == len(blob) and _png_pixels(blocks, rows)
        elif not kind[0] & 32:  # 未対応の必須チャンク
            return False
        previous = kind
        start = end + 4
    return False


def _base_number(value):
    return type(value) in (float, int) and abs(value) <= sys.float_info.max


def _base_vector(value, lengths=(3,)):
    return isinstance(value, list) and len(value) in lengths and all(map(_base_number, value))


def _check_base_rig(spec, source):
    """描画用のモジュールを起動せず、Rigの親子関係と位置を確認する。"""
    bones = spec.get("bones")
    if not isinstance(bones, dict) or not bones:
        raise ReleaseError(f"{source} の骨格がありません")
    order = TopologicalSorter()
    for name, bone in bones.items():
        if (not name.strip() or not isinstance(bone, dict) or "parent" not in bone
                or not _base_vector(bone.get("head")) or not _base_vector(bone.get("tail"))):
            raise ReleaseError(f"{source} の骨 {name} の始点・終点と親を確認してください")
        parent = bone["parent"]
        if parent is not None:
            if not isinstance(parent, str) or parent not in bones:
                raise ReleaseError(f"{source} の骨 {name} の親が見つかりません")
            order.add(name, parent)
    try:
        order.prepare()
    except CycleError as exc:
        raise ReleaseError(f"{source} の骨の親子が輪になっています（{exc.args[1][0]}）") from exc
    marks = spec.get("landmarks")
    if not isinstance(marks, dict) or not all(_base_vector(v) for v in marks.values()):
        raise ReleaseError(f"{source} の landmarks の座標を確認してください")
    # 操作中のカメラ・動作の目線と、見本の顔の確認図で直接参照する目印。
    missing = [k for k in ("head_center", "eye", "mouth", "nose", "chin") if k not in marks]
    if missing:
        raise ReleaseError(f"{source} の landmarks に {', '.join(missing)} がありません")


def _check_sample_base(data, project, name):
    """Base が開く設計・形状・画像を、置換後の収録データだけで照合する。"""
    from . import release_audit as audit
    folder = f"assets/base/{name}/"
    meta = folder + "base.json"
    if not data.get(meta):
        raise ReleaseError(f"{project}: 見本の素体の設計がないか空です {meta}")
    try:
        spec = audit._read_json(meta, data[meta])
    except ValueError as exc:
        raise ReleaseError(f"{project}: 素体の設計を読み取れません {meta}（{exc}）") from exc
    if not isinstance(spec, dict) or not isinstance(spec.get("images"), dict):
        raise ReleaseError(f"{project}: {meta} の images はオブジェクトで指定してください")
    images = spec["images"].values()
    if not all(audit._document_path(path) for path in images):
        raise ReleaseError(f"{project}: {meta} の画像は素体内の相対パスで指定してください")
    for path in images:
        if _name_key(path) in ("base.json", "base.npz", "pose.npz"):
            raise ReleaseError(f"{project}: {meta} の images に素体の設計・形状ファイルが指定されています {path}")
    for path in ("base.npz", *images):
        if not data.get(folder + path):
            raise ReleaseError(f"{project}: 見本の素体のファイルがないか空です {folder + path}")
    parts = spec.get("parts")
    materials = spec.get("materials")
    if not isinstance(parts, list) or not parts or not isinstance(materials, dict):
        raise ReleaseError(f"{project}: {meta} の部品または材質の一覧を確認してください")
    # Base と同じ表を使う。役割を省いた従来の素体は材質名から判定する。
    from .core import roles
    if spec.get("roles") is not None and not isinstance(spec["roles"], dict):
        raise ReleaseError(f"{project}: {meta} の roles は材質名と役割の対応表で指定してください")
    try:
        roles.table(spec)
    except ValueError as exc:
        raise ReleaseError(f"{project}: {meta} の {exc}") from exc
    _check_base_rig(spec, f"{project}: {meta}")
    names = set()
    textures = set()
    for i, part in enumerate(parts):
        label = part.get("name") if isinstance(part, dict) else None
        if not isinstance(label, str) or not label.strip() or label in names:
            raise ReleaseError(f"{project}: {meta} の部品{i}の名前が空・不正または重複しています")
        names.add(label)
        if "behind" in part and not _base_number(part["behind"]):
            raise ReleaseError(f"{project}: {meta} の部品 {label} の behind を確認してください")
        # Baseは名前を辞書のキーにする。同名があると先に読み込んだ要素が消える。
        for field in ("keys", "bones"):
            keys = part.get(field)
            if (not isinstance(keys, list) or not all(isinstance(k, str) and k.strip() for k in keys)
                    or len(set(keys)) != len(keys)):
                raise ReleaseError(f"{project}: {meta} の部品 {label} の {field} の名前を確認してください")
        for bone in part["bones"]:
            if bone not in spec["bones"]:
                raise ReleaseError(f"{project}: {meta} の部品 {label} の骨 {bone} が見つかりません")
        if not isinstance(part.get("mats"), list) or not part["mats"]:
            raise ReleaseError(f"{project}: {meta} の部品 {label} の材質を確認してください")
        for key in part["mats"]:
            material = materials.get(key) if isinstance(key, str) else None
            if not isinstance(material, dict) or "image" not in material:
                raise ReleaseError(f"{project}: {meta} の材質 {key} の指定を確認してください")
            if "cutoff" in material and not _base_number(material["cutoff"]):
                raise ReleaseError(f"{project}: {meta} の材質 {key} の cutoff を確認してください")
            for field in ("ink_color", "shade"):
                if material.get(field) is not None and not _base_vector(material[field]):
                    raise ReleaseError(f"{project}: {meta} の材質 {key} の {field} を確認してください")
            if material.get("rim") is not None and not _base_number(material["rim"]):
                raise ReleaseError(f"{project}: {meta} の材質 {key} の rim を確認してください")
            if "flat" in material and type(material["flat"]) is not bool:
                raise ReleaseError(f"{project}: {meta} の材質 {key} の flat を確認してください")
            lengths = (4,) if "cutoff" in material else (3, 4)
            if not _base_vector(material.get("color"), lengths) or type(material.get("vcol")) is not bool:
                raise ReleaseError(f"{project}: {meta} の材質 {key} の color と vcol を確認してください")
            image = material["image"]
            if image is not None and str(image) not in spec["images"]:
                raise ReleaseError(f"{project}: {meta} に材質 {key} の画像 {image} がありません")
            if image is not None:
                textures.add(spec["images"][str(image)])
    if "face" in spec and (not isinstance(spec["face"], str) or spec["face"] not in names):
        raise ReleaseError(f"{project}: {meta} の face に対応する部品がありません")
    for path in images:
        blob = data[folder + path]
        if not path.lower().endswith(".png") and not blob.startswith(b"\x89PNG\r\n\x1a\n"):
            continue
        if not _valid_base_png(blob):
            raise ReleaseError(f"{project}: 見本の素体の画像が壊れています {folder + path}")
        # Baseは画像を色変換せず配列にする。IHDRの色タイプ2・6だけがRGB・RGBAになる。
        if path in textures and blob[25] not in (2, 6):
            raise ReleaseError(f"{project}: 材質の画像をRGBまたはRGBAのPNGに変換してください {folder + path}")
    try:
        _check_base_arrays(data[folder + "base.npz"], parts)
    except ReleaseError as exc:
        raise ReleaseError(f"{project}: {meta} の{exc}") from exc
    except (zipfile.BadZipFile, KeyError, ValueError, EOFError, RuntimeError, zlib.error, OSError) as exc:
        raise ReleaseError(f"{project}: {folder}base.npz の配列を読み取れません（{exc}）") from exc


def _name_fits(part, target):
    # 合成する前の表記で作れるかを見る。Linux はバイト数、Mac・Windows は UTF-16 単位。
    if target.startswith("linux-"):
        return len(part.encode("utf8")) <= 255
    return len(part.encode("utf-16-le")) <= 510


def _zip_name(target, version):
    if target not in TARGETS:
        raise ReleaseError(f"target は {', '.join(TARGETS)} のどれかです")
    if not _valid_version(version):
        raise ReleaseError("版名にはファイル名に使える文字を指定してください")
    name = f"LidaHaloEngine-{version}-{target}.zip"
    for system in (target, here()):
        if not _name_fits(name, system):
            raise ReleaseError(f"{system} で配布用ZIPの名前が長すぎます。版名を短くしてください")
    return name


def build(target, out, version, src=ROOT, commit=None, *, shader_cache=None):
    from . import release_audit as audit
    src, out = Path(src), Path(out)
    path = out / _zip_name(target, version)
    try:
        location = out.resolve()
        anchor, initial = audit._output_parent(location / path.name)
    except (OSError, ValueError) as error:
        raise ReleaseError(f"配布用ZIPの保存先を確認できません {out}（{error}）") from error
    manifest, index_data, kept, review, sources = _plan(src, target)
    index = "assets/motions/index.json"
    data = {}
    for rel in kept + review:
        if rel == index:
            continue  # 検査済みの一覧から同梱分だけを下で作る。
        try:
            blob = audit._source_bytes(src, rel, sources)
        except (ValueError, OSError) as exc:
            raise ReleaseError(f"{rel}: {exc}") from exc
        if audit._is_motion_json(rel):
            found = audit._inspect_motion_json(src / rel, blob)
            if found and "error" in found:
                raise ReleaseError(f"{rel}: {found['error']}")
            if found:
                continue
        data[rel] = blob
    if target == "darwin-arm64":
        _check_mac_live(src, data, sources)
    for rel, blob in data.items():               # 取り出したOSによらず、同じ改行にそろえる
        if rel.endswith((".cmd", ".sh", ".py", ".json", ".md", ".txt", ".hlsl", ".h", ".html", ".in")):
            blob = blob.replace(b"\r\n", b"\n")
            data[rel] = blob.replace(b"\n", b"\r\n") if rel.endswith(".cmd") else blob
    if shader_cache is not None:
        if target != "win32-amd64":
            raise ReleaseError("--shader-cache は Windows x64 用です")
        from .win_shaders import pack
        try:
            data.update(pack(data, shader_cache))
        except (ValueError, OSError, KeyError) as e:
            raise ReleaseError(f"配布用のシェーダーを用意できません。{e}") from e
    if index_data is not None:
        with tempfile.TemporaryDirectory() as d:
            audit._filter_motions_index(index_data, Path(d) / "i.json", set(data))
            data[index] = (Path(d) / "i.json").read_bytes().replace(b"\r\n", b"\n")
    swapped = []
    checked_bases = set()
    try:
        designs = audit._project_designs(data)
        audit._check_effects(designs, data, data.__getitem__)
    except ValueError as exc:
        raise ReleaseError(str(exc)) from exc
    for rel, q in designs.items():  # 配布できない素体を使う見本はエリースに統一する
        c = q.get("character") or {}
        if "base" in c and f"assets/base/{c['base']}/base.json" not in data:
            q["character"] = dict(base="elyse_body63", hair=dict(style="none"), outfit=dict(type="none"))
            data[rel] = json.dumps(q, ensure_ascii=False, indent=1).encode("utf8")
            swapped.append(rel)
        if "base" in c:
            name = q["character"]["base"]
            if name not in checked_bases:
                _check_sample_base(data, rel, name)
                checked_bases.add(name)
    data["はじめに.txt"] = _start_text(target).encode("utf-8-sig" if target.startswith("win32") else "utf8")
    if not target.startswith("win32"):
        data["halo.sh"] = b'#!/bin/sh\ncd "$(dirname "$0")" && exec python3 -m halo "$@"\n'
    lacking = [n for n in manifest.get("required_legal_files", []) if not audit._has_text(data.get(n, b""))]
    lacking += [f"{t} の {n}" for t, n in audit._required_notices(manifest, data)
                if not audit._has_text(data.get(n, b""))]
    info = dict(format=1, name="LidaHaloEngine", version=version, commit=commit, target=target, needs=NEEDS.split(), review=review, lacking=lacking, swapped=swapped,
                files={k: [_sha(v), len(v)] for k, v in sorted(data.items())})
    _validate(info)
    data[INFO] = json.dumps(info, ensure_ascii=False, indent=1).encode("utf8")

    def check_rules():
        try:
            audit._check_manifest(src / _RULES, sources[_RULES])
        except (OSError, ValueError) as exc:
            raise ReleaseError(f"配布用ZIPの検査規則を再確認してください: {exc}") from exc
        if out.resolve() != location or not os.path.samestat(anchor.lstat(), initial):
            raise ReleaseError(f"配布用ZIPの保存先が変更されました {out}")

    try:
        check_rules()
        out.mkdir(parents=True, exist_ok=True)
        digest, size = _write_zip(path, data, before_publish=check_rules)
    except OSError as e:
        raise ReleaseError(f"配布用ZIPを保存できません {path}（{e}）") from e
    return dict(path=str(path), sha256=digest, bytes=size, commit=commit, files=len(data), review=review, lacking=lacking, swapped=swapped)


class _ZipOutput:
    """zipfileは圧縮前の内容からCRCを作るので、圧縮後の書き込み不足は別に検出する。"""
    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, chunk):
        count = self.stream.write(chunk)
        if count != memoryview(chunk).nbytes:
            raise ReleaseError("配布用ZIPの書き込みが途中で止まりました")
        return count


def _zip_mode(name):
    return 0o755 if name.endswith(".sh") else 0o644


def _check_zip_layout(z):
    """一覧の順番に頼らず、次のヘッダーか一覧の先頭を各項目の上限にする。"""
    limit = z.start_dir
    for entry in sorted(z.infolist(), key=lambda item: item.header_offset, reverse=True):
        _check_zip_header(z.fp, entry, limit)
        limit = entry.header_offset


def _check_zip_header(stream, entry, limit):
    """zipfileは末尾の一覧を優先する。先頭から展開する側が使う個別の記録も照合する。"""
    # 配布物は通常ファイルだけ。展開ソフトによってリンクやフォルダに変わる指定は受け取らない。
    mode = entry.external_attr >> 16
    if (entry.is_dir() or entry.external_attr & 0x18
            or entry.create_system == 3 and stat.S_IFMT(mode) not in (0, stat.S_IFREG)):
        raise ReleaseError(f"ZIPの項目が通常ファイルではありません {entry.filename}")
    error = ReleaseError(f"ZIPの個別ヘッダーと一覧が一致しません {entry.filename}")
    if entry.header_offset < 0 or entry.header_offset + 30 > limit:
        raise error
    stream.seek(entry.header_offset)
    header = stream.read(30)
    if len(header) != 30 or not header.startswith(b"PK\x03\x04"):
        raise error
    flags, method, crc, packed, size, name_len, extra_len = struct.unpack_from("<HH4xIIIHH", header, 6)
    if flags != entry.flag_bits or method != entry.compress_type:
        raise error
    if method == zipfile.ZIP_STORED and entry.compress_size != entry.file_size:
        raise ReleaseError(f"ZIPの個別ヘッダーで無圧縮の長さが一致しません {entry.filename}")
    end = stream.tell() + name_len + extra_len + entry.compress_size
    if end > limit:
        raise ReleaseError(f"ZIPの個別ヘッダーまたはデータが次の項目と重なります {entry.filename}")
    name = stream.read(name_len)
    extra = stream.read(extra_len)
    if (len(extra) != extra_len or b"\0" in name
            or name != entry.orig_filename.encode("utf8" if flags & 0x800 else "cp437")):
        raise error
    zip64 = size == 0xffffffff or packed == 0xffffffff
    found_sizes = False
    for local, fields in ((True, extra), (False, entry.extra)):
        # 一覧と個別の拡張欄は異なってよい。どちらも最後の項目まで読み切れること。
        pos = 0
        while pos < len(fields):
            if pos + 4 > len(fields):
                raise error
            tag, n = struct.unpack_from("<HH", fields, pos)
            pos += 4
            if pos + n > len(fields):
                raise error
            if local and zip64 and tag == 1:
                # ZIP64では元の長さ、圧縮後の長さの順に拡張欄へ移る。
                if found_sizes or n < 16 or size != 0xffffffff or packed != 0xffffffff:
                    raise error
                size, packed = struct.unpack_from("<QQ", fields, pos)
                found_sizes = True
            pos += n
    if zip64 and not found_sizes:
        raise error
    expected = (entry.CRC, entry.compress_size, entry.file_size)
    if flags & 8:
        # 順次書き込みのZIPは長さとCRCをデータの直後に記録する。識別子は省略可能。
        if any(value not in (0, actual) for value, actual in zip((crc, packed, size), expected)):
            raise error
        if not zip64 and max(expected[1:]) > 0xffffffff:
            raise error
        record = struct.pack("<IQQ" if zip64 else "<III", *expected)
        stream.seek(entry.compress_size, os.SEEK_CUR)
        tail = stream.read(min(len(record) + 4, limit - end))
        if not tail.startswith((record, b"PK\x07\x08" + record)):
            raise error
    elif (crc, packed, size) != expected:
        raise error


def _zip_contents(stream, data):
    z = zipfile.ZipFile(_ZipOutput(stream), "w", zipfile.ZIP_DEFLATED, compresslevel=6)
    try:
        for rel, blob in sorted(data.items()):
            q = zipfile.ZipInfo(rel, (2026, 1, 1, 0, 0, 0))       # 中身が同じなら、いつ作っても同じZIPになる
            q.compress_type, q.external_attr, q.create_system = zipfile.ZIP_DEFLATED, _zip_mode(rel) << 16, 3
            z.writestr(q, blob)
    except BaseException:
        # ZipFile.close() は中断時にも末尾の一覧を書き足す。空のZIPを作ったり、
        # その間に別保存された内容を上書きしたりしないよう、先に出力を閉じる。
        with suppress(OSError):
            stream.close()
        with suppress(OSError, ValueError):
            z.close()
        raise
    z.close()
    # 一覧のCRCは圧縮前の値。書き込んだ本体も少しずつ読み戻し、入力と直接比べる。
    stream.flush()
    before = _version(os.fstat(stream.fileno()))
    try:
        with zipfile.ZipFile(stream) as z:
            if z.namelist() != sorted(data):
                raise ReleaseError("配布用ZIPのファイル一覧が一致しません")
            _check_zip_layout(z)
            for entry in z.infolist():
                name = entry.filename
                expected = memoryview(data[name])
                if entry.create_system != 3 or entry.external_attr >> 16 != _zip_mode(name):
                    raise ReleaseError(f"配布用ZIPの権限が一致しません {name}")
                if entry.file_size != len(expected) or entry.CRC != zlib.crc32(expected):
                    raise ReleaseError(f"配布用ZIPのサイズかCRCが一致しません {name}")
                offset = 0
                try:
                    with z.open(entry) as source:
                        while chunk := source.read(256 * 1024):
                            if chunk != expected[offset:offset+len(chunk)]:
                                raise ReleaseError(f"配布用ZIPの内容が一致しません {name}")
                            offset += len(chunk)
                except (zipfile.BadZipFile, EOFError, zlib.error, RuntimeError, UnicodeError) as exc:
                    raise ReleaseError(f"配布用ZIPの中身を読み直せません {name}（{exc}）") from exc
                if offset != len(expected):
                    raise ReleaseError(f"配布用ZIPの内容が途中で終わっています {name}")
    except (zipfile.BadZipFile, UnicodeError, NotImplementedError) as e:
        raise ReleaseError("配布用ZIPの一覧を読み直せません") from e
    if _version(os.fstat(stream.fileno())) != before:
        raise ReleaseError("配布用ZIPが内容の照合中に変更されました")


def _discard_part(part, owner, ready, digest=None):
    """書き込み前の空ファイルか、照合済みの版だけを片付ける。"""
    try:
        current = part.lstat()
    except FileNotFoundError:
        return True
    if not os.path.samestat(owner, current) or current.st_nlink != 1 or not current.st_mode & 0o222:
        return False
    if ready is None:
        # Windowsは閉じたときに時刻が確定する。中身のある未照合の版は必ず残す。
        if current.st_size or (os.name != "nt" and _version(current) != _version(owner)):
            return False
    elif _version(current) != ready:
        return False
    try:
        removed = _discard_checked(part, _version(current), _sha(b"") if ready is None else digest)
    except (OSError, ReleaseError) as error:
        raise ReleaseError(f"作業先を確認してください {part}（{error}）") from error
    return removed and not os.path.lexists(part)


def _write_zip(path, data, *, before_publish=None):
    """同じ版を同時に作っても作業中のZIPを共有せず、同一内容の再作成だけを許す。"""
    part = path.parent / f".halo-zip-{os.urandom(12).hex()}.tmp"
    owner = ready = digest = None
    sync_error = None
    try:
        with part.open("x+b") as stream:
            owner = os.fstat(stream.fileno())
            _zip_contents(stream, data)
            stream.flush()
            written = os.fstat(stream.fileno())
            ready = _version(written)
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if _version(os.fstat(stream.fileno())) != ready:
                raise ReleaseError(f"配布用ZIPが読み取り中に変更されました {part}")
            # 読み戻せても書き込みのエラーが同期時に初めて返る場合がある。
            try:
                os.fsync(stream.fileno())
            except OSError as error:
                sync_error = error
        current = part.lstat()
        size = written.st_size
        _check_replaceable(part, current)
        if sync_error is not None:
            # Windows では閉じた後の更新時刻で照合する。片付け時には内容も比較する。
            if os.name == "nt" and os.path.samestat(written, current) and current.st_size == size:
                ready = _version(current)
            raise sync_error
        if (not os.path.samestat(written, current) or current.st_size != size
                or (os.name != "nt" and _version(current) != ready)):
            raise ReleaseError(f"配布用ZIPが保存中に変更されました {part}")
        ready = _version(current)
        if before_publish is not None:
            before_publish()
            # 規則を再確認する間に別の保存に替わっていれば、完成名へ移動しない。
            if _file_state(part, moving=True) != ready:
                raise ReleaseError(f"配布用ZIPが検査規則の確認中に変更されました {part}")
        try:
            _move_new(part, path)
        except FileExistsError:
            _no_links(path.parent, [path.name])
            before = _file_state(path)
            if (not path.is_file() or path.stat().st_size != size
                    or _file_sha(path, before) != digest or _file_state(path) != before):
                raise ReleaseError(f"同名の出力があります。版名か出力先を変えてください {path}") from None
        else:
            owner = None
            # 改名ではctimeが変わる。配置後の別保存は消さず、成功として返さない。
            placed = _file_state(path, moving=True)
            if placed[:-1] != ready[:-1] or _file_sha(path, placed) != digest or _file_state(path) != placed:
                raise ReleaseError(f"配布用ZIPが配置中に変更されました {path}")
    except (OSError, ReleaseError, zipfile.BadZipFile, zipfile.LargeZipFile) as e:
        if owner is not None:
            try:
                removed = _discard_part(part, owner, ready, digest)
            except (OSError, ReleaseError) as cleanup:
                raise ReleaseError(f"{e}。片付けにも失敗しました（{cleanup}）") from cleanup
            if not removed:
                raise ReleaseError(f"配布用ZIPの作業先に残したファイルを確認してください {part}（{e}）") from e
        if isinstance(e, (zipfile.BadZipFile, zipfile.LargeZipFile)):
            raise ReleaseError(f"配布用ZIPを作成できません（{e}）") from e
        raise
    if owner is not None:
        if not _discard_part(part, owner, ready, digest):
            raise ReleaseError(f"同じZIPがあります。作業先に残したファイルを確認してください {part}")
        # 既存ZIPを使う場合は、一時版を片付ける間にも差し替えられる。
        try:
            current = _file_state(path)
        except OSError as error:
            raise ReleaseError(f"同名のZIPを片付け後に確認できません {path}（{error}）") from error
        if current != before:
            raise ReleaseError(f"同名のZIPが片付け中に変更されました {path}")
    return digest, size


def _name_key(name):
    return unicodedata.normalize("NFC", name).casefold()


def _valid_version(version):
    return (isinstance(version, str) and bool(version.strip())
            and not re.search(r'[\\/:*?"<>|\x00-\x1f\ud800-\udfff]', version))


def _unique_keys(pairs):
    # 同じ名前の後の値だけを採用すると、一覧から配布物が消えてしまう。
    result = {}
    for key, value in pairs:
        if key in result:
            raise ReleaseError(f"一覧の項目が重複しています {key!r}")
        result[key] = value
    return result


def _load_list(data):
    q = json.loads(data.decode("utf8"), object_pairs_hook=_unique_keys)
    # エスケープされた孤立サロゲートを入れ替え後のパスや結果出力へ持ち込まない。
    if b"\\ud" in data or b"\\uD" in data:
        json.dumps(q, ensure_ascii=False).encode("utf8")
    return q


def _parse_info(data):
    try:
        q = _load_list(data)
    except ReleaseError as e:
        raise ReleaseError(f"{INFO} の{e}") from e
    except (ValueError, RecursionError):
        raise ReleaseError(f"{INFO} が壊れています") from None
    _validate(q)
    return q


def _windows_reserved(part):
    """Macで作るWindows用ZIPでも、ファイル名と途中のフォルダ名を同じ規則で調べる。"""
    if part.endswith((" ", ".")) or re.search(r'[<>:"/\\|?*\x00-\x1f]', part):
        return True
    stem = part.partition(".")[0].rstrip(" ").upper()
    return stem in ("CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$") or bool(
        re.fullmatch(r"(?:COM|LPT)[1-9¹²³]", stem))


def _validate(q):
    """更新と復旧で同じ一覧を使う。Macでは濁点の表し方が違っても同じ名前になり得る。"""
    if (not isinstance(q, dict) or type(q.get("format")) is not int or q["format"] != 1
            or not isinstance(q.get("files"), dict) or not q["files"]
            or not _valid_version(q.get("version")) or q.get("target") not in TARGETS):
        raise ReleaseError(f"{INFO} が壊れています")
    portable = sys.platform in ("darwin", "win32") or q["target"] != "linux-amd64"
    windows = sys.platform == "win32" or q["target"] == "win32-amd64"
    names = set()
    for n, entry in q["files"].items():
        p = PurePosixPath(n)
        if (not p.parts or p.is_absolute() or ".." in p.parts or p.as_posix() != n
                or "\\" in n or ":" in n or "\0" in n or p.parts[0].casefold() in (INFO, STATE)):
            raise ReleaseError(f"使えないパスがあります {n}")
        # work/ は配布対象外。現行版の一覧が誤っていても、進行や控えを旧版へ移さない。
        if _name_key(p.parts[0]) == "work":
            raise ReleaseError(f"作業用の work は配布一覧に含められません {n}")
        if windows and (_name_key(p.parts[0]) == UPDATE_LOCK or any(_windows_reserved(part) for part in p.parts)):
            raise ReleaseError(f"Windowsで使えないパスがあります {n!r}")
        # ZIP作成元のOSではなく、展開先の各ファイル名・フォルダ名で調べる。
        for part in p.parts:
            if not _name_fits(part, q["target"]):
                raise ReleaseError(f"{q['target']} 用のファイル名かフォルダ名が長すぎます {n!r}")
        key = _name_key(n) if portable else n
        if key in names:
            raise ReleaseError(f"配布ファイルの名前が重なります {n}")
        names.add(key)
        if (not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str)
                or not re.fullmatch("[0-9a-f]{64}", entry[0])
                or type(entry[1]) is not int or entry[1] < 0):
            raise ReleaseError(f"{INFO} のファイル情報が壊れています {n}")
    for name in names:
        if any(p.as_posix() in names for p in PurePosixPath(name).parents):
            raise ReleaseError(f"ファイルとフォルダの名前が重なります {name}")


def _check_replaceable(path, info):
    # 書き込み可能なフォルダでは、読み取り専用の作品も改名で移動・置換できてしまう。
    if stat.S_ISREG(info.st_mode) and not info.st_mode & 0o222:
        raise ReleaseError(f"読み取り専用のため入れ替えられません {path}")
    # 一方の名前だけを差し替えると、別名からの編集が以前の版へ届くようになる。
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise ReleaseError(f"ハードリンクで別名が付いているため入れ替えられません {path}")


def _no_links(root, names, *, moving=False, versions=None, parents=None):
    """展開先自体の別名は許し、配布物と退避先の途中にあるリンクはたどらない。"""
    checked = set()
    for name in names:
        p = Path(root)
        for part in PurePosixPath(name).parts:
            p = p / part
            if p in checked:
                continue
            try:
                info = p.lstat()
            except FileNotFoundError:
                break
            except OSError as e:
                raise ReleaseError(f"配布先を調べられません {p}（{e}）") from e
            if (stat.S_ISLNK(info.st_mode) or
                    getattr(info, "st_reparse_tag", None) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)):
                raise ReleaseError(f"配布先にリンクがあります。実体のファイル・フォルダに戻してください {p}")
            if moving:
                _check_replaceable(p, info)
            if versions is not None and stat.S_ISREG(info.st_mode):
                versions[name] = _version(info)
            if parents is not None and stat.S_ISDIR(info.st_mode):
                parents.setdefault(p, info)
            checked.add(p)


def _read_info(root, *, moving=False, versions=None, parents=None):
    _no_links(root, [INFO])
    path = Path(root) / INFO
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ReleaseError(f"{INFO} は通常ファイルではありません")
        if moving:
            _check_replaceable(path, info)
        before = _version(info)
        q = _parse_info(_read_version(path, before))
        _no_links(root, q["files"], moving=moving, versions=versions, parents=parents)
        if _file_state(path) != before:
            raise ReleaseError(f"読み込み中に {INFO} が変更されました")
        if versions is not None:
            versions[INFO] = before
        return q, before
    except FileNotFoundError:
        raise ReleaseError(f"{INFO} がありません。配布用ZIPを展開した場所で実行してください") from None
    except OSError as e:
        raise ReleaseError(f"{INFO} を読み取れません（{e}）") from e


def _info(root, *, moving=False):
    return _read_info(root, moving=moving)[0]


def check(root=ROOT):
    root = Path(root)
    q, manifest = _read_info(root)
    lost, changed = [], []
    checked = {}
    for rel, (digest, size) in q["files"].items():
        p = root / rel
        try:
            info = p.lstat()
            if not stat.S_ISREG(info.st_mode):
                lost.append(rel)
            elif info.st_size != size or _file_sha(p, _version(info)) != digest:
                changed.append(rel)
            else:
                checked[rel] = _version(info)
        except FileNotFoundError:
            lost.append(rel)
        except OSError as e:
            raise ReleaseError(f"配布ファイルを読み取れません {rel}（{e}）") from e
    # 後続のファイルを読み終えるまでに保存された変更を拾う。中身は二度読まない。
    _no_links(root, checked)
    for rel, before in checked.items():
        try:
            if _file_state(root / rel) != before:
                changed.append(rel)
        except FileNotFoundError:
            lost.append(rel)
        except OSError as e:
            raise ReleaseError(f"配布ファイルを再確認できません {rel}（{e}）") from e
    try:
        if _file_state(root / INFO) != manifest:
            raise ReleaseError(f"検査中に {INFO} が変更されました")
    except OSError as e:
        raise ReleaseError(f"{INFO} を再確認できません（{e}）") from e
    return dict(ok=not lost and not changed, version=q["version"], target=q["target"], files=len(q["files"]), lost=lost, changed=changed)


def _manifest(z):
    """更新先に書く前に、一覧とZIPの名前・展開後の大きさを照合する。"""
    names = z.namelist()
    _check_zip_layout(z)
    info = z.read(INFO)
    q = _parse_info(info)
    if len(names) != len(set(names)) or set(names) != set(q["files"]) | {INFO}:
        raise ReleaseError("ZIPの中身が一覧と合いません")
    for name, (_, size) in q["files"].items():
        if z.getinfo(name).file_size != size:
            raise ReleaseError(f"ZIPが壊れています {name}（サイズ不一致）")
    return q, info


def _write_new(path, chunks, size, *, executable=False):
    """閉じた時点で別の保存に変わっていたら、配置や片付けの対象に入れない。"""
    h = hashlib.sha256()
    failure = None
    copied = 0
    blocks = iter(chunks)
    # 既に分割済みの入力。失敗後にcloseで未送信の分が書かれると、照合した長さが変わる。
    with ExitStack() as output:
        dst = output.enter_context(path.open("xb", buffering=0))
        while True:
            try:
                chunk = next(blocks)
            except StopIteration:
                break
            except (OSError, EOFError, zipfile.BadZipFile, zlib.error, RuntimeError) as error:
                # CRCエラーは末尾の読み出し時にも起きる。書けた分だけで自分の版か照合する。
                failure, action = error, "ZIPの読み取り"
                break
            try:
                count = dst.write(chunk)
            except OSError as error:
                failure, action = error, "書き込み"
                break
            if count != len(chunk):
                # 短い書き込みでも、返されたバイト数までしか自分の出力とは扱わない。
                if type(count) is int and 0 < count < len(chunk):
                    h.update(chunk[:count])
                    copied += count
                failure, action = OSError("書き込みが途中で止まりました"), "書き込み"
                break
            h.update(chunk)
            copied += count
        try:
            dst.flush()
            if failure is None and executable and os.name != "nt":
                os.fchmod(dst.fileno(), 0o755)
        except OSError as error:
            if failure is None:
                failure, action = error, "書き込みの確定"
        written = os.fstat(dst.fileno())
        if failure is None:
            try:
                os.fsync(dst.fileno())
            except OSError as error:
                failure, action = error, "同期"
        try:
            output.close()
        except OSError as error:
            # 実際に閉じた後のエラーだけ、書き込み時の実体と内容を照合して片付ける。
            if not dst.closed:
                raise
            if failure is None:
                failure, action = error, "書き込み先を閉じる処理"
    if failure is not None:
        size = copied
    current = path.lstat()
    # Windowsでは閉じてから更新時刻が確定する。識別情報と長さは全OSで比べる。
    if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
            or not os.path.samestat(written, current) or written.st_size != size or current.st_size != size
            or (os.name != "nt" and _version(written) != _version(current))):
        raise ReleaseError(f"書き込み中にファイルが変更されました {path}")
    # 入力の指紋だけでは、書き込み中に同じ長さで内容が変わっても正常に見える。
    # 一致するまで片付け用の一覧には登録せず、別の保存かもしれない実体を残す。
    initial, digest = _version(current), h.hexdigest()
    if _file_sha(path, initial) != digest or _file_state(path, moving=True) != initial:
        raise ReleaseError(f"書き込んだ内容を確認できません {path}")
    if failure is not None:
        # 呼び出し元の作成一覧にはまだ入っていない。別保存と区別できる物だけ戻す。
        if not _discard_checked(path, initial, digest):
            raise ReleaseError(f"{action}に失敗しました。作業先を確認してください {path}（{failure}）") from failure
        raise ReleaseError(f"{action}に失敗しました {path}（{failure}）") from failure
    return initial, digest


def _check_folder(folder, before):
    current = folder.lstat()
    if not stat.S_ISDIR(current.st_mode) or not os.path.samestat(before, current):
        raise ReleaseError(f"更新の作業フォルダが変更されました {folder}")


def _make_parent(parent, folders):
    """同じZIPの別の綴りでも、すでに確認した実体である場合だけ共用する。"""
    try:
        parent.mkdir()
    except FileExistsError:
        current = parent.lstat()
        if not stat.S_ISDIR(current.st_mode) or not current.st_ino:
            raise
        for known, before in folders.items():
            if os.path.samestat(current, before) and _name_key(str(known)) == _name_key(str(parent)):
                _check_folder(known, before)
                break
        else:
            raise
        folders[parent] = current
    else:
        folders[parent] = parent.lstat()


def _work_parent(base, name, folders, *, create=True):
    """今回作った展開先・退避先だけに書く。親ごとに同名の入れ替えを確認する。"""
    _check_folder(base, folders[base])
    parent = base
    for part in PurePosixPath(name).parent.parts:
        parent /= part
        if parent not in folders:
            if not create:
                raise ReleaseError(f"退避先のフォルダを確認できません {parent}")
            _make_parent(parent, folders)
        _check_folder(parent, folders[parent])


def _stage(z, fresh, files, info, created, folders):
    """全件を一時領域へ分割して展開・照合する。現行版と退避版はまだ動かさない。"""
    new = {}
    for name, (digest, size) in files.items():
        p = fresh / name
        _no_links(fresh.parent, [f"{fresh.name}/{name}"])
        _work_parent(fresh, name, folders)
        with z.open(name) as src:
            chunks = iter(lambda: src.read(256 * 1024), b"")
            created[name], actual = _write_new(p, chunks, size, executable=name.endswith(".sh"))
        if actual != digest:
            raise ReleaseError(f"ZIPが壊れています {name}")
        new[name] = p
    new[INFO] = fresh / INFO
    _no_links(fresh.parent, [f"{fresh.name}/{INFO}"])
    _check_folder(fresh, folders[fresh])
    created[INFO], _ = _write_new(new[INFO], [info], len(info))
    return new


def _unlisted(root, listed, names):
    # 濁点や大小の表記だけが変わった場合、現行版を退避すれば同じ項目が空く。
    # 区別するボリューム上の別ファイルや、別名のハードリンクは上書きしない。
    current = None
    mine = []
    for name in names:
        if name in listed:
            continue
        if current is None:
            current = {_name_key(n): root / n for n in listed}
        src = current.get(_name_key(name))
        if src is not None:
            try:
                info = src.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and os.path.samestat(info, (root / name).lstat()):
                    continue
            except OSError:
                pass
        mine.append(name)
        if len(mine) == 3:
            break
    return mine


def _protect(root, now, names, *, parents=None):
    _no_links(root, names, parents=parents)
    overlaps = (n for n in names if n not in now["files"] and os.path.lexists(root / n))
    mine = _unlisted(root, now["files"], overlaps)
    if mine:
        raise ReleaseError(f"自分で足したファイルと名前が重なります。先に名前を変えてください {mine}")


def _prepare(root):
    # 前回の途中で終了していたら、手元の変更を含むかもしれない退避先を消さない。
    state = root / STATE
    _no_links(root, [f"{STATE}/{name}" for name in ("old", "old.part", "old.previous", "new")])
    keep, prior = state / "old.part", state / "old.previous"
    try:
        if prior.exists():
            raise ReleaseError(f"前回の退避先が残っています。先に内容を確認してください {prior}")
        keep.mkdir(parents=True, exist_ok=True)
        before = keep.lstat()
        _check_folder(keep, before)
        if any(keep.iterdir()):
            raise ReleaseError(f"退避先に別のファイルがあります。先に内容を確認してください {keep}")
    except OSError as e:
        raise ReleaseError(f"退避先を準備できません。権限と内容を確認してください {keep}（{e}）") from e
    return keep, {keep: before}


def _fingerprints(folder, names, versions):
    """退避時の実物を記録する。配布後に編集・削除した物もその状態で戻す。"""
    return {name: _file_sha(folder / name, versions[name]) for name in names}


def _version(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _same_opened(info, expected):
    """開いた実体 (fstat) が、名前から調べた版 (lstat) と同じか。
    Windowsのctimeは、lstatでは作成時刻、fstatでは変更時刻になる。作成時刻どうしで比べる。"""
    if os.name != "nt":
        return _version(info) == expected
    return _version(info)[:4] == expected[:4] and expected[4] in (info.st_birthtime_ns, info.st_ctime_ns)


@contextmanager
def _open_version(path, expected, label):
    """確認した名前が一瞬だけ別の版を指しても、開いた実体を読む前に止める。"""
    def opener(name, flags):
        # 確認後に名前付きパイプに替わっても書き手を待たない。
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=opener) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not _same_opened(info, expected):
            raise ReleaseError(f"{label}が変更されました。版を確認してやり直してください {path}")
        yield stream
        # Windowsの変更時刻は、fstatどうしでだけ比べられる。
        if os.name == "nt" and _version(os.fstat(stream.fileno())) != _version(info):
            raise ReleaseError(f"{label}が読み込み中に変更されました。版を確認してやり直してください {path}")


def _read_version(path, expected):
    """配布一覧・退避記録は、確認した実体が読み終わるまで同じ版のときだけ使う。"""
    with _open_version(path, expected, path.name) as stream:
        data = stream.read()
        if len(data) != expected[2] or not _same_opened(os.fstat(stream.fileno()), expected):
            raise ReleaseError(f"読み込み中に {path} が変更されました")
    return data


def _file_state(path, *, moving=False):
    info = path.lstat()
    if moving:
        _check_replaceable(path, info)
    return _version(info)


def _backup_state(old, listed):
    """一覧にない作品を検出し、照合中の再保存も全件を二度読まずに見分ける。"""
    def failed(e):
        raise ReleaseError(f"退避先を確認できません（{e}）") from e

    def names():
        for folder, dirs, files in os.walk(old, onerror=failed):
            _no_links(folder, dirs)
            for name in files:
                yield (Path(folder) / name).relative_to(old).as_posix()

    mine = _unlisted(old, listed, names())
    if mine:
        raise ReleaseError(f"退避先に追加されたファイルがあります。先に {STATE}/old の外へ移してください {mine}")
    try:
        return {n: _file_state(old / n, moving=True) for n in listed}
    except OSError as e:
        failed(e)


def _backup_files(old, before, manifest):
    # STATE は配布物の名前には使えない。以前の退避先にはこのフォルダがない。
    _no_links(old, [SAVED])
    files = {n: old / n for n in before["files"] if (old / n).is_file()}
    recorded = (old / STATE).exists()
    listed = {*files, INFO}
    if recorded:
        if not (old / SAVED).is_file():
            raise ReleaseError(f"退避先の記録がないか、通常ファイルではありません {old / SAVED}")
        listed.add(SAVED)
    initial = _backup_state(old, listed)
    if initial[INFO] != manifest:
        raise ReleaseError(f"退避先の確認中に {INFO} が変更されました")
    if not recorded:
        # 旧形式では元からの編集は許し、欠落は安全に判別できないので止める。
        for name in before["files"]:
            if name not in files:
                raise ReleaseError(f"退避先にファイルがありません {name}")
        return files, None, initial
    try:
        saved = _load_list(_read_version(old / SAVED, initial[SAVED]))
        if not isinstance(saved, dict):
            raise ValueError("一覧ではありません")
        actual = _fingerprints(old, [*files, INFO], initial)
    except (OSError, ValueError, RecursionError) as e:
        raise ReleaseError(f"退避先を確認できません（{e}）") from e
    for name in sorted(saved.keys() | actual.keys()):
        if name not in actual or saved.get(name) != actual[name]:
            raise ReleaseError(f"退避時と内容が違います。入れ替えを中止しました {name}")
    return files, actual, initial


def _new_archive(root):
    parent = root / STATE / "edits"
    _no_links(root, [f"{STATE}/edits"])
    parent.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(dir=parent, prefix="saved-"))


def _archive_destination(root, archive, name, folders):
    rel = f"{STATE}/edits/{archive.name}/{name}"
    _no_links(root, [rel])
    dest = archive / name
    _work_parent(archive, name, folders)
    _no_links(root, [rel])
    return dest


def _copy_edit(root, archive, name, src, digest, expected, *, folders=None):
    """写しを照合してから、同名の保存を置換しない方法で移す。"""
    if folders is None:
        folders = {archive: archive.lstat()}
    dest = _archive_destination(root, archive, name, folders)
    fd, path = tempfile.mkstemp(dir=archive, prefix=".copy-")
    part = Path(path)
    identity = os.fstat(fd)
    ready = None
    sync_error = None
    try:
        with os.fdopen(fd, "wb") as output, _open_version(src, expected, name) as source:
            shutil.copyfileobj(source, output)
            output.flush()
            try:
                os.fsync(output.fileno())
            except OSError as error:
                sync_error = error
        current = part.lstat()
        if not os.path.samestat(identity, current) or current.st_nlink != 1:
            raise OSError(f"コピーの作業先が変わりました {name}")
        _check_replaceable(part, current)
        if _file_sha(part, _version(current)) != digest or _file_state(part) != _version(current):
            raise OSError(f"コピーの内容が違います {name}")
        if sync_error is not None:
            # 自分の写しと確認できた物だけを finally で片付ける。
            ready = _version(current)
            raise sync_error
        # 別保存に元ファイルの属性を付けない。属性の反映後にもう一度実体を照合する。
        shutil.copystat(src, part, follow_symlinks=False)
        initial = _file_state(part)
        if initial[:3] != _version(current)[:3] or _file_sha(part, initial) != digest or _file_state(part) != initial:
            raise OSError(f"コピーの属性設定中に内容が変わりました {name}")
        ready = initial
        _no_links(root, [f"{STATE}/edits/{archive.name}/{name}"])
        _work_parent(archive, name, folders)
        _move_file(part, dest)
        # 改名でctimeが変わるため、同じ長さと更新時刻の別保存は内容で検出する。
        # 原本の片付けまで待つと、旧版への復旧を妨げる old.previous が残る。
        placed = _file_state(dest, moving=True)
        if (placed[:-1] != initial[:-1] or _file_sha(dest, placed) != digest
                or _file_state(dest, moving=True) != placed):
            raise OSError(f"コピー先の内容が変わりました {name}")
        return placed
    finally:
        _discard_part(part, identity, ready, digest)


def _read_backup(root, target, prior):
    old = root / STATE / "old"
    if _prior_state(root) != prior:
        raise ReleaseError(f"準備中に退避先が変わりました。内容を確認してください {old}")
    if prior is None:
        raise ReleaseError("戻す版がありません。退避先を確認してください")
    before, manifest = _read_info(old, moving=True)
    if before["target"] != target:
        raise ReleaseError(f"戻す版は {before['target']} 用です。ここには {target} 用を使ってください")
    files, actual, initial = _backup_files(old, before, manifest)
    if _prior_state(root) != prior or (manifest, initial.get(SAVED)) != prior[2:]:
        raise ReleaseError(f"確認中に退避先が変わりました。内容を確認してください {old}")
    return before, files, actual, initial


def _prior_state(root):
    """展開前からあった退避版か、フォルダの実体と新旧形式の記録で見分ける。"""
    def inspect(path):
        try:
            return path.lstat()
        except FileNotFoundError:
            return None
        except OSError as e:
            raise ReleaseError(f"退避先を確認できません {path}（{e}）") from e

    old = root / STATE / "old"
    _no_links(root, [f"{STATE}/old/{name}" for name in (INFO, SAVED)])
    info = inspect(old)
    if info is None:
        return None
    if not stat.S_ISDIR(info.st_mode):
        raise ReleaseError(f"退避先がフォルダではありません {old}")
    records = []
    for name in (INFO, SAVED):
        record = inspect(old / name)
        records.append(_version(record) if record is not None else None)
    return info.st_dev, info.st_ino, *records


def _archive_edits(root, target, prior):
    """次の更新で old が入れ替わる前に、利用者が編集した配布物だけを残す。"""
    old = root / STATE / "old"
    if prior is None and _prior_state(root) is None:
        return None, {}, {}, {}
    before, files, actual, initial = _read_backup(root, target, prior)
    archive = None
    folders = {}
    try:
        if actual is None:  # 退避記録がない旧形式
            actual = _fingerprints(old, files, initial)
        changes = [n for n in files if actual[n] != before["files"][n][0]]
        if not changes:
            return None, initial, {}, actual
        archive = _new_archive(root)
        folders[archive] = archive.lstat()
        copied = {name: _copy_edit(root, archive, name, files[name], actual[name], initial[name],
                                   folders=folders) for name in changes}
    except (OSError, ReleaseError) as e:
        note = ""
        if archive is not None:
            # 編集の保存先に別の作品も加わっている場合がある。空のフォルダだけ片付ける。
            _clear_previous(archive, {}, folders=folders)
            if os.path.lexists(archive):
                note = f" 残したファイルを確認してください {archive}"
        raise ReleaseError(f"編集済みの配布ファイルを保存できません。更新を中止しました（{e}）{note}") from e
    rel = f"{STATE}/edits/{archive.name}"
    return rel, initial, {name: (f"{rel}/{name}", version) for name, version in copied.items()}, actual


def _move_file(src, dst):
    # 巻き戻す場合も、移動後の空いた場所へ保存された作品を上書きしない。
    if os.path.lexists(dst):
        raise FileExistsError(f"同名のファイルが追加されました。{dst} と {src} を確認してください")
    _move_new(src, dst)


def _discard_checked(path, initial, digest=None, *, before_remove=None):
    """照合した名前を直接消さず、取り出した実物が同じときだけ片付ける。"""
    if _file_state(path, moving=True) != initial:
        return False
    if digest is None:
        digest = _file_sha(path, initial)
    # 改名でctimeが変わり、同じ長さ・更新時刻の別保存は時刻だけでは分からない。
    aside = path.with_name(f".halo-clean-{os.urandom(12).hex()}.tmp")
    steps = {}
    try:
        _swap_move(path, aside, initial, steps, path)
        moved = _file_state(aside, moving=True)
        if moved[:-1] != initial[:-1] or _file_sha(aside, moved) != digest:
            return False
        if before_remove is not None:
            before_remove()
        if _file_state(aside, moving=True) != moved:
            return False
        aside.unlink()
        steps.clear()
    finally:
        # 元の名前にさらに保存が入ったら両方を残す。呼び出し元は残った場所を知らせる。
        if steps and os.path.lexists(aside):
            _move_file(aside, path)
    return True


def _backup_folders(base, names):
    """退避版の一覧から親を控える。後から見つかった空のフォルダは対象にしない。"""
    folders = {base: base.lstat()}
    for name in names:
        parent = base
        for part in PurePosixPath(name).parent.parts:
            parent /= part
            if parent not in folders:
                folders[parent] = parent.lstat()
    return folders


def _clear_previous(prior, remaining, digests=None, *, folders, check_copy=None):
    # 記録した時点から変わった物は残す。フォルダは空のときだけ消す。
    try:
        _no_links(prior.parent, [prior.name, *(f"{prior.name}/{name}" for name in remaining)])
        for folder, before in folders.items():
            _check_folder(folder, before)
        for name, initial in remaining.items():
            p = prior / name
            guard = (lambda name=name: check_copy(name)) if check_copy else None
            _discard_checked(p, initial, (digests or {}).get(name), before_remove=guard)
        # 同じ実体を複数の名前で参照しても、最初に親を確認した順の逆で一度だけ片付ける。
        unique = {}
        for folder, info in folders.items():
            key = (info.st_dev, info.st_ino) if info.st_ino else folder
            unique.setdefault(key, folder)
        for folder in reversed(unique.values()):
            _check_folder(folder, folders[folder])
            folder.rmdir()
    except (OSError, ReleaseError):
        pass  # 残った場合は結果に保存場所を示し、再試行時に上書きしない。


def _install_parent(root, rel, parents, *, create=False, recover=False):
    """別作品のフォルダへ書かない。巻き戻し時は移動で空いた名前だけ作り直す。"""
    parent = root
    for part in PurePosixPath(rel).parent.parts:
        parent /= part
        if parent not in parents:
            if not create:
                raise ReleaseError(f"配置先のフォルダを確認できません {parent}")
            _make_parent(parent, parents)
        try:
            _check_folder(parent, parents[parent])
        except FileNotFoundError:
            if not recover:
                raise
            parent.mkdir()
            parents[parent] = parent.lstat()
            _check_folder(parent, parents[parent])


def _rollback(root, new, keep, placed, moved, *, keep_folders, pending, pending_folders, parents):
    """戻す先に作品が保存されたら、別に保管してから両方の版を元に戻す。"""
    archive = None
    folders = {}

    def put_back(src, dst, folder, rel):
        nonlocal archive
        def check_paths():
            _no_links(root, [src.relative_to(root).as_posix(), dst.relative_to(root).as_posix()])
            _install_parent(root, rel, parents)
            if folder == "current":
                # 中断後に同じ名前の別フォルダへ保存された作品を元の版として戻さない。
                _work_parent(keep, rel, keep_folders, create=False)
            else:
                # 配置先に届いた別保存を、すり替わった展開先や旧版へ移さない。
                _work_parent(pending, rel, pending_folders, create=False)
            if not stat.S_ISREG(src.lstat().st_mode):
                raise ReleaseError(f"移動元が通常のファイルではありません {src}")

        check_paths()
        try:
            _move_file(src, dst)
        except FileExistsError:
            # 空き確認と改名の間に同名保存が届いた場合も、先に作品を別保管する。
            # 元の版が既に移動されていれば、今の保存を移す必要はない。
            check_paths()
            if not dst.is_file():
                raise
            if archive is None:
                archive = _new_archive(root)
                folders[archive] = archive.lstat()
            dest = _archive_destination(root, archive, f"{folder}/{rel}", folders)
            check_paths()
            _move_file(dst, dest)
            # 再度保存されたら、どの版も上書きせずに止める。
            check_paths()
            try:
                _move_file(src, dst)
            except FileExistsError as e:
                raise ReleaseError(f"同名の保存が続いています。{src}、{dst} と別に残した {dest} を確認してください") from e

    missing, failed = [], {}

    def withdraw(rel):
        src = root / rel
        try:
            put_back(src, new[rel], "backup", rel)
        except FileNotFoundError:
            # 配置直後の見本が別名へ移っていても、現行版の復帰を止めない。
            # 戻し先の親がない場合など、移動元が残っている失敗は従来通り知らせる。
            try:
                src.lstat()
            except FileNotFoundError:
                missing.append(rel)
            else:
                raise
    for rel in reversed(placed):
        try:
            withdraw(rel)
        except (OSError, ReleaseError) as error:
            failed[rel] = error
    # OSやディスクにより、大文字小文字や濁点の表記が違っても同じ場所になる。
    blocked = {_name_key(rel) for rel in failed}
    for rel in reversed(moved):
        if _name_key(rel) in blocked:
            continue  # 配置した版も退避した原本も、その場に残す。
        # 退避中に1件が移動・使用中になっても、ほかの作品と本体は戻す。
        try:
            _no_links(root, [rel, (keep / rel).relative_to(root).as_posix()])
            _install_parent(root, rel, parents, create=True, recover=True)
            put_back(keep / rel, root / rel, "current", rel)
        except (OSError, ReleaseError) as error:
            failed[rel] = error
    if failed:
        notice = "戻せなかったファイルを確認してください " + "、".join(
            f"{rel}（{error}）" for rel, error in failed.items())
        # 配置した版を引き戻せないとき、対応する原本も退避先にとどまる。
        # 親ごと移動された場合もあるので、存在を断定せず、元の表記で確認先を示す。
        unresolved = {_name_key(rel) for rel in failed}
        originals = [str(keep / rel) for rel in moved if _name_key(rel) in unresolved]
        if originals:
            notice += "。入れ替え前の原本の退避先を確認してください " + "、".join(originals)
        if missing:
            notice += "。配置先から移動されたファイル " + "、".join(missing)
        if archive is not None:
            notice += f"。同名の保存は {archive} に残しました"
        raise ReleaseError(notice) from next(iter(failed.values()))
    return archive, missing


def _recover_staging(root, fresh, expected, checked, folders):
    """巻き戻し後の新版から、配布時のままのファイルだけを片付ける。"""
    try:
        _no_links(root, [f"{STATE}/new/{name}" for name in expected])
        unchanged = {}
        for name, digest in expected.items():
            p = fresh / name
            if p.is_file():
                initial = _file_state(p)
                # 別保存が同じ内容でも取り除かない。移動で変わるctimeだけは除く。
                if initial[:-1] == checked[name][:-1] and _file_sha(p, initial) == digest:
                    unchanged[name] = initial
        _clear_previous(fresh, unchanged, expected, folders=folders)
        if fresh.exists():
            _check_folder(fresh, folders[fresh])
            archive = _new_archive(root) / "new"
            _move_new(fresh, archive)
            return archive
    except (OSError, ReleaseError) as e:
        raise ReleaseError(f"更新中の保存を確認してください {fresh}（{e}）") from e


def _changed_after_restore(old, placed, missing, checked, digests):
    """中断した復旧で、配置中に編集されたまま旧版へ戻ったファイルを知らせる。"""
    changed = []
    for rel in placed.keys() - set(missing):
        path = old / rel
        try:
            _no_links(old.parent, [f"{old.name}/{rel}"])
            current = _file_state(path, moving=True)
            # 改名でctimeが変わる。同じ時刻・長さの上書きは退避時の内容と照合する。
            if (current[:-1] == checked[rel][:-1]
                    and (digests is None or _file_sha(path, current) == digests[rel])
                    and _file_state(path, moving=True) == current):
                continue
        except (OSError, ReleaseError):
            pass
        changed.append(str(path))
    return sorted(changed)


def _check_copies(root, copies):
    if copies:
        _no_links(root, [rel for rel, _ in copies.values()])
        for rel, initial in copies.values():
            if _file_state(root / rel) != initial:
                raise ReleaseError(f"編集済みの配布ファイルの写しが変わりました。確認してください {root / rel}")


def _swap_move(src, dst, initial, steps, key):
    """改名後の時刻確認で例外が出ても、実際に移った物を巻き戻しに含める。"""
    try:
        _move_file(src, dst)
    except OSError:
        # 別の画面が作った同名ファイルを「移動済み」として取り込まない。
        try:
            current = _file_state(dst)
        except OSError:
            current = None
        if current and initial[1] and current[:2] == initial[:2]:
            try:
                same_source = _file_state(src)[:2] == initial[:2]
            except FileNotFoundError:
                same_source = False
            if not same_source:
                steps[key] = None
        raise
    steps[key] = None


def _swap(root, new, now, keep, remaining, *, check_install, keep_folders, parents, current, checked, staged=None, copies=None, absent=(),
          prior_digests=None, stage_folders=None):
    """復旧用の版を確定するまで、移したファイルは両方とも戻せるようにする。"""
    old, prior = keep.parent / "old", keep.parent / "old.previous"
    moved, placed, folders = {}, {}, {}
    before_move = {}
    record = {}
    old_folders = {}
    try:
        check_install()
        # 復旧では旧版のファイルを配置先へ移すため、移動前に親フォルダを記録する。
        previous = checked if staged is None else remaining
        old_folders = _backup_folders(old, previous) if previous else {}
        # 展開や再退避に時間がかかっても、準備前に見たフォルダだけへ配置する。
        for parent, before in parents.items():
            _check_folder(parent, before)
        for rel in [*now["files"], INFO]:
            p = root / rel
            try:
                info = p.lstat()
            except FileNotFoundError:
                info = None
            # 展開・復旧準備中の別保存は、以前から編集済みだった配布物と区別する。
            initial = _version(info) if info and stat.S_ISREG(info.st_mode) else None
            if initial != current.get(rel):
                raise ReleaseError(f"準備中にファイルが変更されました。保存内容を確認してください {p}")
            if initial is not None:
                # 改名でctimeが変わる。配布後の編集は許し、退避中の同じ長さ・
                # 更新時刻の別保存だけを見分けるため、移動前の実物と比較する。
                before_move[rel] = _file_sha(p, initial)
                _work_parent(keep, rel, keep_folders)
                _install_parent(root, rel, parents)
                _swap_move(p, keep / rel, initial, moved, rel)
        check_install()
        # 保存側が直前に保護した場合は、保護を外さず元の場所へ戻す。
        versions = {rel: _file_state(keep / rel, moving=True) for rel in moved}
        for rel, actual in versions.items():
            if actual[:-1] != current[rel][:-1]:
                raise ReleaseError(f"退避中にファイルが変更されました。保存内容を確認してください {root / rel}")
        if INFO not in versions or _parse_info(_read_version(keep / INFO, versions[INFO])) != now:
            raise ReleaseError(f"入れ替え中に {INFO} が変更されました")
        saved_files = _fingerprints(keep, moved, versions)
        for rel, digest in saved_files.items():
            if digest != before_move[rel]:
                raise ReleaseError(f"退避中にファイルが変更されました。保存内容を確認してください {root / rel}")
        _work_parent(keep, SAVED, keep_folders)
        data = json.dumps(saved_files, ensure_ascii=False).encode("utf8")
        record[SAVED], _ = _write_new(keep / SAVED, [data], len(data))
        expected_content = staged if staged is not None else prior_digests
        for rel, src in new.items():
            if _file_state(src, moving=True) != checked[rel]:
                raise ReleaseError(f"検査後に内容が変わりました。確認してください {src}")
            _install_parent(root, rel, parents, create=True)
            _swap_move(src, root / rel, checked[rel], placed, rel)
            # 移動直後に照合が失敗しても、このファイルも巻き戻す。改名でctimeは変わり得る。
            placed[rel] = _file_state(root / rel, moving=True)
            # 同じ実体・長さ・更新時刻でも、移動中に上書きされることがある。
            if (placed[rel][:-1] != checked[rel][:-1]
                    or _file_sha(root / rel, placed[rel]) != expected_content[rel]):
                raise ReleaseError(f"移動中に内容が変わりました。確認してください {src}")
        check_install()
        if old_folders:
            for folder, before in old_folders.items():
                _check_folder(folder, before)
            _swap_move(old, prior, _file_state(old), folders, old)
            _check_folder(prior, old_folders[old])
            # 照合やコピーの間に追加された作品も、確定前なら元の場所へ戻せる。
            if _backup_state(prior, remaining) != remaining:
                raise ReleaseError("入れ替え中に退避先の内容が変わりました。退避先を確認してください")
        _check_copies(root, copies)
        # 退避先を改名する間にも見本を移動・保存できる。最後の改名後に両方の版を照合する。
        for folder, before in keep_folders.items():
            _check_folder(folder, before)
        _swap_move(keep, old, _file_state(keep), folders, keep)
        _check_folder(old, keep_folders[keep])
        # 旧版を開いたまま編集した場合は、書き込みが退避先へ届く。
        # 古い指紋で確定すると、次に復旧を求められたときに戻せなくなる。
        expected = versions | record
        if _backup_state(old, expected) != expected:
            raise ReleaseError("退避記録の作成中に内容が変更されました。元の版を確認してください")
        for rel, initial in placed.items():
            _install_parent(root, rel, parents)
            if _file_state(root / rel, moving=True) != initial:
                raise ReleaseError(f"配置後に内容が変わりました。確認してください {new[rel]}")
        # 旧版で削除済みの見本には移動先の照合がない。復旧中に同名で保存された作品も守る。
        _no_links(root, absent)
        for rel in absent:
            if os.path.lexists(root / rel):
                raise ReleaseError(f"復旧中に同名のファイルが作成されました。先に名前を変えてください {root / rel}")
        # 配置先の全件照合中も、開いたままの見本に保存できる。内容の再読込は避ける。
        for folder, before in keep_folders.items():
            _check_folder(old / folder.relative_to(keep), before)
        for rel, initial in expected.items():
            if _file_state(old / rel, moving=True) != initial:
                raise ReleaseError(f"最終確認中に退避先が変更されました。元の場所へ戻した内容を確認してください {root / rel}")
        check_install()
    except (OSError, ReleaseError) as e:
        try:
            if keep in folders:
                _check_folder(old, keep_folders[keep])
                _move_new(old, keep)
            # 退避先ごと移動されていれば、復帰元のない状態で配置済みの本体を取り除かない。
            if moved:
                _check_folder(keep, keep_folders[keep])
            if old in folders:
                _check_folder(prior, old_folders[old])
                _move_new(prior, old)
            if old_folders and placed:
                _check_folder(old, old_folders[old])
            archive, missing = _rollback(root, new, keep, placed, moved, keep_folders=keep_folders, parents=parents,
                                         pending=old if staged is None else keep.parent / "new",
                                         pending_folders=old_folders if staged is None else stage_folders)
        except (OSError, ReleaseError) as rollback:
            raise ReleaseError(f"元の版へ戻せませんでした。入れ替えの中断理由（{e}）。"
                               f"退避先を確認してください {keep.parent}（{rollback}）") from rollback
        _clear_previous(keep, record, folders=keep_folders)
        recovered = _recover_staging(root, keep.parent / "new", staged, checked, stage_folders) if staged else None
        paths = [str(p) for p in (archive, recovered, keep if keep.exists() else None) if p]
        if staged is None:
            changed = _changed_after_restore(old, placed, missing, checked, prior_digests)
            if changed:
                notice = "復旧用の退避先の内容が変わりました。再試行前に保存内容を確認してください " + "、".join(changed)
                if missing:
                    notice += "。移動先も確認してください " + "、".join(missing)
                if paths:
                    notice += "。別に保存した場所 " + "、".join(paths)
                raise ReleaseError(f"元の版へ戻しました。{notice}（{e}）") from e
        if missing:
            notice = "入れ替え中に配置先からなくなりました。移動先を確認してください " + "、".join(missing)
            if not staged:
                notice += f"。復旧用の退避先にも不足があります {old}"
            if paths:
                notice += "。別に保存したファイルも確認してください " + "、".join(paths)
            raise ReleaseError(f"元の版へ戻しました。{notice}（{e}）") from e
        if recovered or keep.exists():
            raise ReleaseError(f"元の版へ戻しました。入れ替え中の保存を確認してください {'、'.join(paths)}（{e}）") from e
        if archive is not None:
            raise ReleaseError(f"元の版へ戻しました。入れ替え中に保存された同名のファイルは {archive} に残しました（{e}）") from e
        if isinstance(e, ReleaseError):
            raise
        raise ReleaseError(f"入れ替えられなかったので、元の版へ戻しました（{e}）。エンジンの窓を閉じてからやり直してください") from e
    copies_ok = True
    def check_copy(name):
        # 全件の確認後にも、前々版を取り出して照合する間に写しが変わり得る。
        nonlocal copies_ok
        if name in copies:
            rel, version = copies[name]
            try:
                _no_links(root, [rel])
                path = root / rel
                if _file_sha(path, version) != prior_digests[name] or _file_state(path) != version:
                    raise ReleaseError(f"編集済みの配布ファイルの写しが変わりました {path}")
            except (OSError, ReleaseError):
                copies_ok = False
                raise

    if old in folders:
        try:
            _check_copies(root, copies)
        except (OSError, ReleaseError):
            copies_ok = False  # 原本を old.previous に残して結果に示す。
        else:
            known = {prior / p.relative_to(old): info for p, info in old_folders.items()}
            _clear_previous(prior, remaining, prior_digests, folders=known,
                            check_copy=check_copy if copies else None)
    mine = [n for n, (digest, _) in now["files"].items() if n in saved_files and saved_files[n] != digest]
    return mine, copies_ok


@contextmanager
def _changing(root):
    """展開から巻き戻し・後片付けまで、同じ配布先での更新と復旧を排他する。"""
    def check_root():
        try:
            if os.path.samestat(before, root.stat()) and os.path.samestat(before, fixed.stat()):
                return
        except OSError as e:
            raise ReleaseError(f"配布先を確認できません {root}（{e}）") from e
        raise ReleaseError(f"配布先が変更されました。場所を確認してください {root}")

    fd = None
    try:
        try:
            if os.name == "nt":
                # 既存の同名ファイルは開かず、最後のハンドルを閉じるとOSが消す。
                before = root.stat()
                fd = os.open(root / UPDATE_LOCK, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_TEMPORARY)
            else:
                import fcntl
                # 退避先と配布一覧は移動するので、配布先のフォルダ自体を使う。
                fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                before = os.fstat(fd)
        except (FileExistsError, BlockingIOError) as e:
            raise ReleaseError(f"同じ場所で更新または復旧が進行中です。完了後にやり直してください {root}") from e
        except OSError as e:
            raise ReleaseError(f"配布先を確保できません {root}（{e}）") from e
        # 入れ替え中に別名が変更されても、巻き戻しでは最初に確保した場所を使う。
        try:
            fixed = root.resolve(strict=True)
        except (OSError, RuntimeError) as e:
            raise ReleaseError(f"配布先を確認できません {root}（{e}）") from e
        check_root()
        yield fixed, check_root
    finally:
        if fd is not None:
            os.close(fd)


def update(path, root=ROOT):
    root = Path(root)
    on_failure = []
    with _changing(root) as (fixed, check_root):
        try:
            return _update(path, fixed, check_root, on_failure)
        except (ReleaseError, OSError) as e:
            if not on_failure:
                raise
            raise ReleaseError("。".join([str(e), *on_failure])) from e


def _update(path, root, check_root, on_failure):
    prior = _prior_state(root)
    current, parents = {}, {}
    now, _ = _read_info(root, moving=True, versions=current, parents=parents)
    fresh = root / STATE / "new"
    source = Path(path)

    def check_install():
        check_root()
        try:
            current_zip = _version(source.stat())
        except OSError as e:
            raise ReleaseError(f"更新元のZIPを確認できません {source}（{e}）") from e
        if current_zip != initial_zip:
            raise ReleaseError(f"更新元のZIPが変更されました。版を確認してやり直してください {source}")

    def check_source():
        check_install()
        # 開いたままの旧ZIPは、同じ名前に別の版が置かれても最後まで読める。
        if not _same_opened(os.fstat(stream.fileno()), initial_zip):
            raise ReleaseError(f"更新元のZIPが変更されました。版を確認してやり直してください {source}")

    try:
        meta = source.stat()
        if not stat.S_ISREG(meta.st_mode):
            raise ReleaseError(f"更新元のZIPは通常ファイルではありません {source}")
        initial_zip = _version(meta)
        with ExitStack() as readers:
            stream = readers.enter_context(_open_version(source, initial_zip, "更新元のZIP"))
            z = readers.enter_context(zipfile.ZipFile(stream))
            check_source()
            q, info = _manifest(z)
            if q["target"] != now["target"]:
                raise ReleaseError(f"{q['target']} 用です。ここには {now['target']} 用を使ってください")
            _protect(root, now, q["files"], parents=parents)
            check_root()
            keep, keep_folders = _prepare(root)
            check_root()
            try:
                fresh.mkdir()
            except FileExistsError as e:
                raise ReleaseError(f"更新の作業先が残っています。内容を確認してください {fresh}") from e
            created = {}
            folders = {fresh: fresh.lstat()}
            try:
                new = _stage(z, fresh, q["files"], info, created, folders)
                check_source()
                # 展開中に利用者が同名の作品を保存していることがある。
                _protect(root, now, q["files"])
                check_root()
                archive, remaining, copies, prior_digests = _archive_edits(root, now["target"], prior)
                if archive:
                    # 以降の照合や入れ替えが失敗しても、編集の写しは消さない。
                    on_failure.append(f"編集済みの配布ファイルの写しも確認してください {root / archive}")
                _no_links(root, [f"{STATE}/new/{name}" for name in created])
                for folder, before in folders.items():
                    _check_folder(folder, before)
                for name, initial in created.items():
                    if _file_state(new[name]) != initial:
                        raise ReleaseError(f"展開後に内容が変わりました {name}")
                check_source()
                # 閉じる時の照合失敗も、展開した今回の版だけを取り下げて再試行できるようにする。
                readers.close()
                check_install()
            except Exception as e:
                _clear_previous(fresh, created, folders=folders)
                if fresh.exists():
                    raise ReleaseError(f"更新の作業先に残したファイルがあります。{fresh} を確認してください（{e}）") from e
                raise
    except ReleaseError:
        raise
    except (zipfile.BadZipFile, KeyError, ValueError, EOFError, RuntimeError, zlib.error) as e:
        raise ReleaseError(f"配布用ZIPとして読めません（{type(e).__name__}）") from e
    except OSError as e:
        raise ReleaseError(f"更新の作業先または配布用ZIPを扱えません（{e}）") from e
    staged = {name: digest for name, (digest, _) in q["files"].items()}
    staged[INFO] = _sha(info)
    mine, copies_ok = _swap(root, new, now, keep, remaining, keep_folders=keep_folders, parents=parents,
                            check_install=check_install, current=current, checked=created,
                            staged=staged, copies=copies, prior_digests=prior_digests, stage_folders=folders)
    _clear_previous(fresh, {}, folders=folders)
    notes = []
    if fresh.exists():
        notes.append(f"更新の作業先に残したファイルがあります。{fresh} を確認してください")
    if mine:
        notes.append("書き換えていた配布ファイルは .halo_update/old に残しました")
    if not copies_ok:
        notes.append(f"更新の確定中に {archive} の写しを確認できなくなりました。原本は {STATE}/old.previous に残しました")
        archive = None
    elif archive:
        notes.append(f"前回退避した編集済みファイルを {archive} に保存しました")
    if copies_ok and (root / STATE / "old.previous").exists():
        notes.append(f"片付けずに残したファイルがあります。{STATE}/old.previous を確認してください")
    missing = sorted(now["files"].keys() - current.keys())
    if missing:
        notes.append("更新前に見つからなかった配布ファイルは退避していません。missing_before を確認してください")
    return dict(ok=True, before=now["version"], after=q["version"], files=len(new), missing_before=missing,
                saved_changes=mine, archived_edits=archive,
                note="。".join(notes))


def restore(root=ROOT):
    root = Path(root)
    with _changing(root) as (fixed, check_root):
        return _restore(fixed, check_root)


def _restore(root, check_root):
    prior = _prior_state(root)
    current, old = {}, root / STATE / "old"
    parents = {}
    now, _ = _read_info(root, moving=True, versions=current, parents=parents)
    before, new, actual, initial = _read_backup(root, now["target"], prior)
    # 実体を戻さない名前も一覧には復活する。新しい作品を次の更新で退避させない。
    _protect(root, now, before["files"], parents=parents)
    absent = before["files"].keys() - new.keys()
    new[INFO] = old / INFO
    # 旧形式でも、復旧開始時から移動後までの変化は確認できる。退避時との一致は未確認。
    digests = actual
    if digests is None:
        try:
            digests = _fingerprints(old, new, initial)
        except OSError as e:
            raise ReleaseError(f"復旧前の内容を読み取れません {old}（{e}）") from e
    check_root()
    keep, keep_folders = _prepare(root)
    check_root()
    remaining = {n: s for n, s in initial.items() if n not in new}
    mine, _ = _swap(root, new, now, keep, remaining, keep_folders=keep_folders, parents=parents, current=current,
                    check_install=check_root, checked=initial, absent=absent, prior_digests=digests)
    # 退避記録との一致と、配布時の内容との一致は別。照合済みの値を使い、作品を開き直さない。
    restored = None if actual is None else [
        n for n, (digest, _) in before["files"].items() if n in actual and actual[n] != digest]
    missing = sorted(now["files"].keys() - current.keys())
    result = dict(ok=True, before=now["version"], after=before["version"], files=len(new),
                  backup_verified=actual is not None, saved_changes=mine, missing_before=missing,
                  restored_changes=restored, restored_missing=sorted(absent))
    notes = []
    if missing:
        notes.append("復旧前に見つからなかった配布ファイルは退避していません。missing_before を確認してください")
    if absent:
        notes.append("退避時になかったファイルは復旧していません。restored_missing を確認してください")
    if mine:
        notes.append(f"書き換えていた配布ファイルは {STATE}/old に残しました")
    if actual is None:
        notes.append("旧形式の退避先です。ファイルの有無は確認しましたが、退避時と同じ内容かは未確認です")
    if (root / STATE / "old.previous").exists():
        notes.append(f"片付けずに残したファイルがあります。{STATE}/old.previous を確認してください")
    if notes:
        result["note"] = "。".join(notes)
    return result


def _make(a):
    if a.worktree:
        return build(a.target, a.out, a.version, shader_cache=a.shader_cache)
    _zip_name(a.target, a.version)  # 全体を書き出す前に版名を確認する。
    with tempfile.TemporaryDirectory(prefix="halo_release_", ignore_cleanup_errors=True) as d:
        name = snapshot(d, a.commit)
        return build(a.target, a.out, a.version, d, name, shader_cache=a.shader_cache)


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m halo.release", description="配布用ZIPの作成・検査・更新・復旧")
    s = a.add_subparsers(dest="do", required=True)
    b = s.add_parser("build")
    b.add_argument("--target", default=here())
    b.add_argument("--shader-cache", help="Windows用に準備した信頼済みの work/cache/shaders を指定して初回コンパイルを省く")
    b.add_argument("--out", default="work/OS10")
    b.add_argument("--version", default="0.0.0-test")
    b.add_argument("--commit", default="HEAD")
    b.add_argument("--worktree", action="store_true", help="コミットでなく、今の作業フォルダから作る")
    for n in ("check", "update", "restore"):
        q = s.add_parser(n)
        if n == "update":
            q.add_argument("zip")
        q.add_argument("--root", default=str(ROOT))
    a = a.parse_args(argv)
    try:
        r = _make(a) if a.do == "build" else check(a.root) if a.do == "check" else update(a.zip, a.root) if a.do == "update" else restore(a.root)
    except ReleaseError as e:
        r = dict(ok=False, error=str(e))
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if r.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
