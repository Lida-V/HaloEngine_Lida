# Copyright (c) 2026 Lida
"""有償・商用配布向けのホワイトリスト検査・クリーンステージ生成ツール（標準ライブラリのみ）。

使い方:
    python -m halo.release_audit
    python -m halo.release_audit --json --out work/release_audit/workspace.json
    python -m halo.release_audit --stage path/to/dist [--require-legal] [--allow-review]
    python -m halo.release_audit --copy-stage path/to/dist [--require-legal] [--include-review]
"""
import argparse
from contextlib import contextmanager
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
import sys
import tempfile
import unicodedata

if __package__:
    from . import audio_spec
    from .file_move import move_new
else:  # python halo/release_audit.py
    import audio_spec
    from file_move import move_new

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "assets" / "release_manifest.json"
REQUIRED_KEYS = ("version", "allow_globs", "review_required_globs", "deny_globs")


def _glob_to_regex(pattern, *, ignore_case=False):
    """POSIX相対パス用 glob を正規表現へ変換（Python 3.12/3.13 互換）。

    `**/` は 0 階層以上のディレクトリ列、`/**` は配下すべてに一致する。
    """
    p = _norm_rel(pattern)
    parts = []
    i = 0
    n = len(p)
    while i < n:
        ch = p[i]
        if ch == "*":
            if i + 1 < n and p[i + 1] == "*":
                if i + 2 < n and p[i + 2] == "/":
                    parts.append("(?:.*/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    flags = re.IGNORECASE if ignore_case else 0
    return re.compile("^" + "".join(parts) + "$", flags)


def _compile_patterns(patterns, *, ignore_case=False):
    return [(pat, _glob_to_regex(pat, ignore_case=ignore_case)) for pat in patterns]


def _read_regular(path, *, expected=None):
    """一覧を作る前に読む検査規則と、棚卸しで直接読むファイルも通常ファイルに限る。"""
    info = path.lstat() if expected is None else expected
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"通常ファイルではありません: {path}")
    return _source_bytes(path.parent, path.name, {path.name: info})


def _read_json(path, blob=None):
    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"{path}: 有限でない数値があります")
        return value

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"{path}: JSONのキーが重複しています: {key!r}")
            obj[key] = value
        return obj
    raw = _read_regular(path) if blob is None else blob
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
        # JSONのエスケープから復元された孤立サロゲートは、検査報告や一覧をUTF-8で出力できない。
        if b"\\ud" in raw or b"\\uD" in raw:
            json.dumps(doc, ensure_ascii=False).encode("utf-8")
        return doc
    except UnicodeEncodeError as exc:
        raise ValueError(f"{path}: UTF-8に変換できない文字があります") from exc
    except RecursionError as exc:
        raise ValueError(f"{path}: JSONの入れ子が深すぎます") from exc


def _document_path(value):
    """同梱物や通知の指定は、配布一覧と同じ区切りの相対パスに限る。"""
    return (isinstance(value, str) and bool(value.strip()) and value == value.strip()
            and not any(c in value for c in ("\\", ":", "\0"))
            and all(part not in ("", ".", "..") for part in value.split("/")))


def load_manifest(path=None):
    """配布マニフェストを読み込み、必須スキーマを検証する。"""
    return _load_manifest(Path(path) if path is not None else DEFAULT_MANIFEST)[0]


def _check_manifest(path, version):
    if _file_changes({path.name: version}, {path.name: path.stat()}):
        raise ValueError(f"検査規則の内容または参照先が変更されました。再検査してください: {path}")


def _load_manifest(manifest_path):
    # 明示指定した規則の別名は使える。配布フォルダ内のリンクは列挙時に別途拒否する。
    version = manifest_path.stat()
    blob = _read_regular(manifest_path.resolve(strict=True), expected=version)
    _check_manifest(manifest_path, version)
    data = _read_json(manifest_path, blob)
    if not isinstance(data, dict):
        raise ValueError(f"{manifest_path}: マニフェストはJSONオブジェクトが必要です")
    for key in REQUIRED_KEYS:
        if key not in data:
            raise ValueError(f"{manifest_path}: 必須キーがありません: {key}")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError(f"{manifest_path}: 未対応の version={data['version']}")
    for key in ("allow_globs", "review_required_globs", "deny_globs"):
        vals = data[key]
        if not isinstance(vals, list) or not all(isinstance(x, str) and x for x in vals):
            raise ValueError(f"{manifest_path}: {key} は空でない文字列配列が必要です")
    notices = data.get("required_notices", {})
    if not isinstance(notices, dict):
        raise ValueError(f"{manifest_path}: required_notices はオブジェクトが必要です")
    for trigger, paths in notices.items():
        if (not _document_path(trigger) or not isinstance(paths, list) or not paths
                or not all(_document_path(p) for p in paths)):
            raise ValueError(f"{manifest_path}: required_notices の指定が不正です: {trigger!r}")
    legal = data.get("required_legal_files", [])
    if not isinstance(legal, list) or not all(_document_path(x) for x in legal):
        raise ValueError(f"{manifest_path}: required_legal_files は文字列配列が必要です")
    return data, version


def _norm_rel(rel_posix):
    return str(rel_posix).replace("\\", "/").removeprefix("./")


def _build_matchers(manifest):
    return (
        _compile_patterns(manifest["deny_globs"], ignore_case=True),
        _compile_patterns(manifest["allow_globs"], ignore_case=False),
        _compile_patterns(manifest["review_required_globs"], ignore_case=False),
    )


def classify_path(rel_posix, manifest, *, _matchers=None):
    """相対POSIXパスを deny > allow > review_required > unclassified の順で分類する。"""
    rel = _norm_rel(rel_posix)
    deny_m, allow_m, review_m = _matchers if _matchers is not None else _build_matchers(manifest)
    for pat, rx in deny_m:
        if rx.fullmatch(rel):
            return "deny", pat
    for pat, rx in allow_m:
        if rx.fullmatch(rel):
            return "allow", pat
    for pat, rx in review_m:
        if rx.fullmatch(rel):
            return "review_required", pat
    return "unclassified", None


def _is_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _collect_files(root, *, aggregate_dirs=None, versions=None, only=None):
    """通常ファイルと検査不能な項目を分ける。作業元だけで集約・キャッシュ省略を行う。"""
    root = Path(root)
    agg = set(aggregate_dirs or ())
    files = []
    aggregated = []
    issues = []
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            entries = sorted(cur.iterdir(), key=lambda x: x.name)
        except OSError as exc:
            issues.append(f"{cur.relative_to(root).as_posix()}: {exc}")
            continue
        for ent in entries:
            rel = ent.relative_to(root).as_posix()
            if only is not None and _portable_name(rel) not in only:
                continue
            try:
                info = ent.lstat()
            except OSError as exc:
                issues.append(f"{rel}: {exc}")
                continue
            if _is_link(info):
                issues.append(f"{rel}: リンクまたは再解析ポイント")
            elif "\\" in ent.name:
                issues.append(f"{rel}: OS間で解釈が異なるファイル名")
            elif stat.S_ISDIR(info.st_mode):
                if (ent.parent == root and ent.name in agg) or (
                    aggregate_dirs is not None and ent.name == "__pycache__"
                ):
                    aggregated.append(rel + "/")
                    continue
                stack.append(ent)
            elif stat.S_ISREG(info.st_mode):
                files.append(rel)
                if versions is not None:
                    versions[rel] = info
            else:
                issues.append(f"{rel}: 通常ファイル以外")
    return sorted(files), sorted(aggregated), sorted(issues)


def _has_non_empty(value):
    if value is None:
        return False
    if isinstance(value, (list, tuple, set, dict, str)):
        return len(value) > 0
    return bool(value)


def _is_project(rel):
    return rel.startswith("projects/") and rel.endswith("/project.json")


def _sample_path(rel, label, target, files, *, within_projects=False):
    """開発機のファイルに触れず、収録先を基準に相対パスを解決する。"""
    parts = rel.split("/")[:-1]
    for part in PurePosixPath(target).parts:
        if part == ".." and len(parts) > (1 if within_projects else 0):
            # 無いフォルダを経由して戻るパスは、実際に開くときに失敗する。
            prefix = "/".join(parts) + "/"
            if not rel.startswith(prefix) and not any(p.startswith(prefix) for p in files):
                raise ValueError(f"{label} の途中のフォルダが収録されていません（{prefix}）")
            parts.pop()
        elif _document_path(part):
            parts.append(part)
        else:
            root = "projects" if within_projects else "配布物"
            raise ValueError(f"{label} は {root} 内の相対パスで指定してください（{target}）")
    return "/".join(parts)


def _portal_scene(rel, index, target, files):
    """play.Game と同じく、設計ファイルかフォルダ内の project.json を探す。"""
    label = f"{rel}: game.portals[{index}].target"
    path = _sample_path(rel, label, target, files, within_projects=True)
    for candidate in (path, f"{path}/project.json"):
        if candidate in files and candidate.endswith(".json"):
            return candidate
    raise ValueError(f"{label} の移動先が収録されていません（{target}）")


def _sample_audio(rel, audio, files, root):
    """ディスクでは列挙した版、ZIPでは収録するバイト列だけを使う。音声は復号しない。"""
    if audio is None:
        return
    tracks = audio if isinstance(audio, list) else [audio]
    for i, track in enumerate(tracks):
        label = f"{rel}: movie.audio[{i}].path"
        try:
            settings = audio_spec.track_settings(track, i)
        except ValueError as exc:
            raise ValueError(f"{rel}: movie.{exc}") from exc
        name = settings["path"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} に音のファイルを指定してください")
        path = _sample_path(rel, label, name, files)
        if path not in files:
            raise ValueError(f"{label} の音声素材が収録されていません（{name}）")
        source = files[path]
        size = source.st_size if isinstance(source, os.stat_result) else len(source)
        if not size:
            raise ValueError(f"{label} の音声素材が空です（{name}）")
        if path.lower().endswith(".wav"):
            try:
                with (_source_stream(root, path, files) if root is not None else io.BytesIO(source)) as stream:
                    rate = audio_spec.wave_rate(stream, size, path, settings.get("start", 0))
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
            try:
                audio_spec.check_length(settings, i, rate, path)
            except ValueError as exc:
                raise ValueError(f"{rel}: movie.{exc}") from exc
        yield path


def _sample_sound(path, read):
    if __package__:
        from .acoustics import check_bus_settings
    else:
        from acoustics import check_bus_settings
    try:
        cfg = _read_json(path, read(path).removeprefix(b"\xef\xbb\xbf"))
        check_bus_settings(cfg)
    except ValueError as exc:
        raise ValueError(f"{path}: 音響の設計を読み取れません（{exc}）") from exc
    return cfg


def _check_sound_name(path, names):
    """省略できるファイルも、表記違いで一部のOSだけが読む状態を避ける。"""
    actual = names.get(_portable_name(path))
    if actual and actual != path:
        raise ValueError(f"{path}: 音響ファイルの表記が収録名と一致しません（{actual}）")


def _sample_sounds(designs, files, read, names=None):
    folders = {rel.rsplit("/", 1)[0] for rel in designs}
    sounds = {}
    for folder in sorted(folders):
        path = f"{folder}/sound.json"
        if names is not None:
            _check_sound_name(path, names)
        if path in files:
            cfg = _sample_sound(path, read)
            # acoustics.load は門の行き先が別名でも、この名前で演出を読む。
            if cfg.get("vfx_audio") and f"{folder}/project.json" not in files:
                raise ValueError(f"{path}: vfx_audio に必要な {folder}/project.json が収録されていません")
            sounds[folder] = cfg
    return sounds


def _check_sample_clips(folder, cfg, files, root, names):
    """候補は未採用なら省ける。イベントで鳴らすものは必ず収録する。"""
    if __package__:
        from .acoustics import check_clip, check_event
    else:
        from acoustics import check_clip, check_event
    path = f"{folder}/sound.json"
    clips, events = cfg.get("clips", {}), cfg.get("events", [])
    if not isinstance(clips, dict) or not isinstance(events, list):
        raise ValueError(f"{path}: sound.clips は辞書、sound.events は配列で指定してください")
    used = set()
    for i, event in enumerate(events):
        try:
            check_event(event, f"sound.events[{i}]", clips)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if "clip" in event:
            used.add(event["clip"])
    for name, clip in clips.items():
        try:
            check_clip(name, clip)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: sound.clips.{name}（{exc}）") from exc
        source = f"{folder}/sounds/cues/{name}.wav"
        _check_sound_name(source, names)
        if source not in files:
            if clip.get("candidate") and name not in used:
                continue
            raise ValueError(f"{path}: 効果音が収録されていません（{source}）")
        info = files[source]
        size = info.st_size if isinstance(info, os.stat_result) else len(info)
        if not size:
            raise ValueError(f"{path}: 効果音が空です（{source}）")
        with (_source_stream(root, source, files) if root is not None else io.BytesIO(info)) as stream:
            samples = audio_spec.wave_info(stream, size, source, cue=True)
        if samples is not None:
            count, rate = samples
            # sound.read は48 kHzへの変換で端数を切り上げ、Synth は変換後に切り出す。
            length = (count * 48000 + rate - 1) // rate - round(clip["trim"] * 48000)
            if not 0 < length <= 180 * 48000:
                raise ValueError(f"{path}: sound.clips.{name} の長さと trim を確認してください（{source}）")


def _check_measured(folder, cfg, files, read):
    """測定材質の参照を収録物だけで解決し、基本情報と時間・帯域の対応を照合する。"""
    if __package__:
        from .acoustics import NOISE_BANDS, check_measurement, measured_path, num
    else:
        from acoustics import NOISE_BANDS, check_measurement, measured_path, num
    label = f"{folder}/sound.json: sound.measured"
    names = cfg.get("measured", [])
    if not isinstance(names, list):
        raise ValueError(f"{label}: 測定材質名の配列が必要です")
    used = set()
    for key in ("materials", "elastic", "resonators"):
        group = cfg.get(key, {})
        if not isinstance(group, dict):
            raise ValueError(f"{folder}/sound.json: sound.{key} は辞書で指定してください")
        used.update(group)
    for i, name in enumerate(names):
        try:
            path = measured_path(folder, name).as_posix()
        except ValueError as exc:
            raise ValueError(f"{label}[{i}]: {exc}") from exc
        if name in used:
            raise ValueError(f"{label}[{i}]: 材質名が重複しています（{name}）")
        used.add(name)
        if path not in files:
            raise ValueError(f"{label}[{i}]: 測定ファイルが収録されていません（{path}）")
        try:
            data = _read_json(path, read(path).removeprefix(b"\xef\xbb\xbf"))
            _, level = check_measurement(data)
            noise = data.get("noise")
            if not isinstance(noise, list) or len(noise) != len(level):
                raise ValueError("noise と level の長さが違います")
            for value, row in zip(level, noise):
                num(value, "level", 0, 8)
                if not isinstance(row, list) or len(row) != len(NOISE_BANDS):
                    raise ValueError("noise の帯域数が違います")
                for band in row:
                    num(band, "noise", 0, 8)
            if not any(level):
                raise ValueError("測定材質が無音です")
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc


def _movie_outputs(sound):
    """cmd_movie が本番・下見で置き換えるファイル。音響の出力は有効な場合だけ。"""
    yield from ("motion.json", "storyboard.png", "movie.mp4", "movie_draft.mp4")
    if sound is None or not sound.get("movie", True):
        return
    if __package__:
        from .acoustics import BUSES
    else:
        from acoustics import BUSES
    for dest in ("movie.audio", "movie_draft.audio"):
        yield f"{dest}/audio.json"
        for bus in (*BUSES, "mix"):
            yield f"{dest}/{bus}.wav"


def _check_movie_inputs(designs, sources, sounds):
    """別の場面で使う設計や素材も、動画の書き出し先に重ねない。"""
    inputs = {_portable_name(path): path for path in sources}
    outputs = {}
    for rel, design in designs.items():
        if not design.get("movie"):
            continue
        folder = rel.rsplit("/", 1)[0]
        for name in _movie_outputs(sounds.get(folder)):
            key = _portable_name(f"{folder}/{name}")
            source = inputs.get(key)
            if source:
                raise ValueError(f"{rel}: 動画の出力先 {name} が作品の入力と重複しています（{source}）")
            outputs[key] = (rel, name)
    return outputs


def _check_movie_folders(outputs, names):
    # 音響の出力先はフォルダとして作るため、同名のファイルは使えない。
    for key, (rel, name) in outputs.items():
        parent = names.get(key.rpartition("/")[0])
        if parent:
            raise ValueError(f"{rel}: 動画の出力先 {name} の親がファイルです（{parent}）")
    if outputs:
        # 既存の報告ファイルは更新できるが、別の場面を含むフォルダは置き換えられない。
        for key, path in names.items():
            parent = key.rpartition("/")[0]
            while parent:
                if parent in outputs:
                    rel, name = outputs[parent]
                    raise ValueError(f"{rel}: 動画の出力先 {name} が収録ファイルのフォルダです（{path}）")
                parent = parent.rpartition("/")[0]


def _sample_models(rel, world, files, names):
    """world.models.asset_path と同じく作品内、配布物の直下の順で探す。"""
    for i, item in enumerate(world.get("items", [])):
        if item["type"] != "asset":
            continue
        label = f"{rel}: world.items[{i}].file"
        target = item.get("file")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{label} に背景モデルの相対パスが必要です")
        path = _sample_path(rel, label, target, files)
        if path not in files:
            # 作品内に表記違いがあると、OSによって別のモデルを読む。
            local = names.get(_portable_name(path))
            if local:
                raise ValueError(f"{label} が収録名と一致しません（{local}）")
            path = _sample_path("project.json", label, target, files)
        if path not in files:
            raise ValueError(f"{label} の背景モデルが収録されていません（{target}）")
        yield path


def _check_model_header(path, files, root):
    """JSON以外は scene._asset が GLB として開く。三角形が使う属性と画像も照合する。"""
    info = files[path]
    size = info.st_size if isinstance(info, os.stat_result) else len(info)
    if not size:
        raise ValueError(f"背景モデルが空です（{path}）")
    if PurePosixPath(path).suffix.lower() == ".json":
        return
    with (io.BytesIO(info) if root is None else _source_stream(root, path, files)) as stream:
        doc, bin_start = _check_glb(path, stream, size)
        _check_glb_scene(path, doc, stream, bin_start)


def _check_glb(path, stream, size):
    header = stream.read(20)
    if len(header) != 20:
        raise ValueError(f"{path}: 背景モデルの GLB ヘッダが不足しています")
    magic, version, total, length, kind = struct.unpack("<4sIII4s", header)
    if (magic != b"glTF" or version != 2 or total != size or kind != b"JSON"
            or not length or length % 4 or 20 + length > size):
        raise ValueError(f"{path}: 背景モデルの GLB ヘッダまたは宣言長が不正です")
    try:
        doc = _read_json(path, stream.read(length))
    except ValueError as exc:
        raise ValueError(f"{path}: GLB の JSON が壊れています（{exc}）") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: GLB の JSON はオブジェクトで指定してください")
    binary = None
    bin_start = 0
    offset = 20 + length
    while offset < size:
        stream.seek(offset)
        chunk = stream.read(8)
        if len(chunk) != 8:
            raise ValueError(f"{path}: GLB のチャンクヘッダが途中で切れています（位置 {offset}）")
        length, kind = struct.unpack("<I4s", chunk)
        if length % 4 or offset + 8 + length > size:
            raise ValueError(f"{path}: GLB のチャンク長が不正です（位置 {offset}）")
        if kind == b"JSON" or (kind == b"BIN\0" and binary is not None):
            raise ValueError(f"{path}: GLB のチャンクが重複しています（位置 {offset}）")
        if kind == b"BIN\0":
            binary = length
            bin_start = offset + 8
        offset += 8 + length
    buffers = doc.get("buffers", [])
    if not isinstance(buffers, list):
        raise ValueError(f"{path}: GLB の buffers は配列で指定してください")
    limit = binary or 0
    if buffers:
        first = buffers[0]
        declared = first.get("byteLength") if isinstance(first, dict) else None
        if type(declared) is not int or not 0 <= declared <= limit:
            raise ValueError(f"{path}: GLB の buffers[0].byteLength と BIN の長さが一致しません")
        limit = declared
    views = _check_glb_views(path, doc, limit)
    _check_glb_accessors(path, doc, views, stream, bin_start)
    return doc, bin_start


def _glb_ref(label, items, index):
    if (not isinstance(items, list) or type(index) is not int or not 0 <= index < len(items)
            or not isinstance(items[index], dict)):
        raise ValueError(f"{label} の参照先が不正です")
    return items[index]


def _glb_vector(label, values, lengths):
    if (not isinstance(values, list) or len(values) not in lengths
            or any(type(v) not in (int, float) or not -sys.float_info.max <= v <= sys.float_info.max
                   for v in values)):
        raise ValueError(f"{label} の要素数または数値が不正です")


def _check_glb_scene(path, doc, stream, bin_start):
    """Glb.globals と scene._asset は選択シーンにかかわらず全ノードを読む。"""
    nodes = doc.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError(f"{path}: GLB に nodes がありません")
    parents, meshes = {}, {}
    for i, node in enumerate(nodes):
        label = f"{path}: GLB nodes[{i}]"
        if not isinstance(node, dict) or not isinstance(node.get("children", []), list):
            raise ValueError(f"{label} または children が不正です")
        for child in node.get("children", []):
            _glb_ref(label + ".children", nodes, child)
            if child in parents:
                raise ValueError(f"{label}.children で子の番号が重複しています")
            parents[child] = i
        fields = (("matrix", 16),) if "matrix" in node else (("rotation", 4), ("scale", 3), ("translation", 3))
        for key, length in fields:
            if key in node:
                _glb_vector(f"{label}.{key}", node[key], (length,))
        if "mesh" in node:
            mesh = _glb_ref(label + ".mesh", doc.get("meshes"), node["mesh"])
            meshes[node["mesh"]] = mesh

    # 親のない点からたどり、深い木でも検査側は再帰しない。
    pending = [i for i in range(len(nodes)) if i not in parents]
    seen = 0
    while pending:
        i = pending.pop()
        seen += 1
        pending.extend(nodes[i].get("children", []))
    if seen != len(nodes):
        raise ValueError(f"{path}: GLB nodes の親子関係が循環しています")

    triangles = False
    limits = {}
    attributes = {}
    images = {}
    for i, mesh in meshes.items():
        label = f"{path}: GLB meshes[{i}].primitives"
        if not isinstance(mesh.get("primitives"), list):
            raise ValueError(f"{label} は配列で指定してください")
        for j, part in enumerate(mesh["primitives"]):
            if not isinstance(part, dict) or type(part.get("mode", 4)) is not int:
                raise ValueError(f"{label}[{j}] または mode が不正です")
            if part.get("mode", 4) == 4:
                at = f"{label}[{j}]"
                size = _check_glb_triangle(at, doc, part, images)
                for name in ("POSITION", "COLOR_0", "TEXCOORD_0"):
                    if name in part["attributes"]:
                        attributes.setdefault(part["attributes"][name], f"{at}.{name}")
                if "indices" in part:
                    # 同じ番号列を使う部品のうち、最少の頂点数で一度だけ調べる。
                    key = part["indices"]
                    if key not in limits or size < limits[key][0]:
                        limits[key] = size, at
                triangles = True
    if not triangles:
        raise ValueError(f"{path}: GLB に背景として読める三角形がありません")
    for (offset, length), (field, mime) in images.items():
        _check_glb_image(field, stream, bin_start + offset, length, mime)
    for key, label in attributes.items():
        item = doc["accessors"][key]
        if item["componentType"] == 5126:
            row = struct.Struct("<" + {"VEC2": "2f", "VEC3": "3f", "VEC4": "4f"}[item["type"]])
            for i, values, _ in _glb_values(label, item, row, doc.get("bufferViews", []), stream, bin_start):
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"{label}[{i}] に有限でない値があります")
    for key, (size, at) in limits.items():
        _check_glb_indices(at + ".indices", doc["accessors"][key], size,
                           doc.get("bufferViews", []), stream, bin_start)


def _check_glb_triangle(label, doc, part, images):
    attrs = part.get("attributes")
    if not isinstance(attrs, dict):
        raise ValueError(f"{label}.attributes がありません")
    items = doc.get("accessors")
    pos = _glb_ref(label + ".POSITION", items, attrs.get("POSITION"))
    count = pos["count"]
    if pos["type"] != "VEC3" or not count:
        raise ValueError(f"{label}.POSITION は空でない VEC3 で指定してください")
    for key, kinds in (("COLOR_0", ("VEC3", "VEC4")), ("TEXCOORD_0", ("VEC2",))):
        if key in attrs:
            item = _glb_ref(f"{label}.{key}", items, attrs[key])
            if item["type"] not in kinds or item["count"] != count:
                raise ValueError(f"{label}.{key} の型または頂点数が不正です")
    if "indices" in part:
        item = _glb_ref(label + ".indices", items, part["indices"])
        if (item["type"] != "SCALAR" or item["componentType"] not in (5121, 5123, 5125)
                or item.get("normalized")):
            raise ValueError(f"{label}.indices は符号なし整数の SCALAR で指定してください")
        count = item["count"]
    if not count or count % 3:
        raise ValueError(f"{label} の三角形の要素数が不正です")
    if "material" in part:
        mat = _glb_ref(label + ".material", doc.get("materials"), part["material"])
        _check_glb_material(f"{label} materials[{part['material']}]", doc, mat, "TEXCOORD_0" in attrs, images)
    return pos["count"]


def _check_glb_material(label, doc, mat, has_uv, images):
    pb = mat.get("pbrMetallicRoughness", {})
    if not isinstance(pb, dict):
        raise ValueError(f"{label}.pbrMetallicRoughness はオブジェクトで指定してください")
    if "baseColorFactor" in pb:
        _glb_vector(label + ".baseColorFactor", pb["baseColorFactor"], (3, 4))
    for key in ("roughnessFactor", "metallicFactor"):
        if key in pb:
            _glb_vector(f"{label}.{key}", [pb[key]], (1,))
    if not has_uv:
        return  # scene._asset は UV がない部品では画像を開かない。
    for obj, key in ((pb, "baseColorTexture"), (pb, "metallicRoughnessTexture"), (mat, "normalTexture")):
        if key not in obj:
            continue
        field = f"{label}.{key}"
        info = obj[key]
        if not isinstance(info, dict):
            raise ValueError(f"{field} はオブジェクトで指定してください")
        tex = _glb_ref(field + ".index", doc.get("textures"), info.get("index"))
        image = _glb_ref(field + ".source", doc.get("images"), tex.get("source"))
        view = _glb_ref(field + ".bufferView", doc.get("bufferViews"), image.get("bufferView"))
        if not view["byteLength"]:
            raise ValueError(f"{field} の画像が空です")
        region = view.get("byteOffset", 0), view["byteLength"]
        mime = image.get("mimeType")
        if mime is not None and not isinstance(mime, str):
            raise ValueError(f"{field} の mimeType が不正です")
        previous = images.get(region)
        if previous and previous[1] and mime and previous[1] != mime:
            raise ValueError(f"{field} の mimeType が {previous[0]} と異なります")
        if not previous or not previous[1]:
            images[region] = field, mime


def _check_glb_image(label, stream, start, size, mime):
    """GLB全体や同じ画像を繰り返し読み込まず、画像の格納範囲だけで確認する。"""
    stream.seek(start)
    header = stream.read(min(size, 8))
    if header == b"\x89PNG\r\n\x1a\n":
        if mime not in (None, "image/png"):
            raise ValueError(f"{label} の mimeType がPNGと一致しません")
        if __package__:
            from .release import _valid_base_png
        else:
            from release import _valid_base_png
        data = io.BytesIO()
        data.write(header)
        while data.tell() < size:
            block = stream.read(min(65536, size - data.tell()))
            if not block:
                raise ValueError(f"{label} のPNGが途中で切れています")
            data.write(block)
        if not _valid_base_png(data.getvalue()):
            raise ValueError(f"{label} のPNGが壊れています")
    elif header.startswith(b"\xff\xd8\xff"):
        if mime not in (None, "image/jpeg"):
            raise ValueError(f"{label} の mimeType がJPEGと一致しません")
        if not _jpeg_layout(stream, start, size):
            raise ValueError(f"{label} のJPEGの寸法・走査データ・末尾を確認できません")
    elif mime in (None, "image/png", "image/jpeg"):
        raise ValueError(f"{label} の画像の先頭がPNG・JPEGではありません")


def _jpeg_layout(stream, start, size):
    """JPEGの最初の走査までを調べる。圧縮した画素の復号は行わない。"""
    if size < 4:
        return False
    stream.seek(start)
    if stream.read(2) != b"\xff\xd8":
        return False
    end = start + size - 2
    stream.seek(end)
    if stream.read(2) != b"\xff\xd9":
        return False
    pos, components = start + 2, 0
    while pos + 4 <= end:
        stream.seek(pos)
        if stream.read(1) != b"\xff":
            return False
        marker = stream.read(1)
        while marker == b"\xff" and stream.tell() < end:
            marker = stream.read(1)
        if not marker or stream.tell() + 2 > end:
            return False
        length = int.from_bytes(stream.read(2), "big")
        pos = stream.tell() + length - 2
        if length < 2 or pos > end:
            return False
        if marker[0] in (0xc0, 0xc1, 0xc2):
            frame = stream.read(6) if length >= 8 else b""
            if len(frame) != 6 or components:
                return False
            _, height, width, components = struct.unpack(">BHHB", frame)
            if not width or not height or not components or length != 8 + 3 * components:
                return False
        elif marker == b"\xda":
            scan = stream.read(1) if length >= 3 else b""
            return bool(scan and 0 < scan[0] <= components and length == 6 + 2 * scan[0] and pos < end)
    return False


def _check_glb_views(path, doc, limit):
    """core.glb.Glb と同じく、末尾の余白は頂点や画像のデータに含めない。"""
    required = doc.get("extensionsRequired", [])
    if not isinstance(required, list) or any(not isinstance(ext, str) for ext in required):
        raise ValueError(f"{path}: GLB の extensionsRequired は文字列の配列で指定してください")
    unsupported = set(required) & {"EXT_meshopt_compression", "KHR_draco_mesh_compression", "KHR_mesh_quantization"}
    if unsupported:
        raise ValueError(f"{path}: GLB に未対応の必須拡張があります（{', '.join(sorted(unsupported))}）")
    views = doc.get("bufferViews", [])
    if not isinstance(views, list):
        raise ValueError(f"{path}: GLB の bufferViews は配列で指定してください")
    for i, view in enumerate(views):
        label = f"{path}: GLB の bufferViews[{i}]"
        if not isinstance(view, dict):
            raise ValueError(f"{label} はオブジェクトで指定してください")
        buffer = view.get("buffer", 0)
        if type(buffer) is not int or buffer != 0:
            raise ValueError(f"{label}.buffer は 0 だけに対応しています")
        offset, size = view.get("byteOffset", 0), view.get("byteLength")
        if (type(offset) is not int or type(size) is not int
                or offset < 0 or size < 0 or offset + size > limit):
            raise ValueError(f"{label} の範囲が不正です（BIN 上限 {limit} バイト）")
        if "byteStride" in view and (type(view["byteStride"]) is not int or view["byteStride"] <= 0):
            raise ValueError(f"{label}.byteStride は正の整数で指定してください")
    return views


def _glb_span(label, views, item, count, width, *, sparse=False):
    index = item.get("bufferView")
    if type(index) is not int or not 0 <= index < len(views):
        raise ValueError(f"{label}.bufferView の参照先がありません")
    view = views[index]
    if sparse and "byteStride" in view:
        raise ValueError(f"{label}: 差分の bufferViews[{index}] に byteStride は使えません")
    offset = item.get("byteOffset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError(f"{label}.byteOffset は0以上の整数で指定してください")
    stride = view.get("byteStride", width)
    if stride < width:
        raise ValueError(f"{label}: bufferViews[{index}].byteStride が要素の幅 {width} より小さいです")
    end = offset + (count - 1) * stride + width if count else offset
    if end > view["byteLength"]:
        raise ValueError(f"{label} の末尾が bufferViews[{index}] の範囲を超えています（{end} バイト）")
    return view.get("byteOffset", 0) + offset


def _check_glb_accessors(path, doc, views, stream, bin_start):
    """core.glb.Glb.acc と同じ読み取り範囲を、配列を作らずに照合する。"""
    sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    accessors = doc.get("accessors", [])
    if not isinstance(accessors, list):
        raise ValueError(f"{path}: GLB の accessors は配列で指定してください")
    for i, item in enumerate(accessors):
        label = f"{path}: GLB の accessors[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} はオブジェクトで指定してください")
        component, kind, count = item.get("componentType"), item.get("type"), item.get("count")
        if type(component) is not int or component not in sizes:
            raise ValueError(f"{label}.componentType は未対応です")
        if not isinstance(kind, str) or kind not in components:
            raise ValueError(f"{label}.type は未対応です")
        if type(count) is not int or count < 0:
            raise ValueError(f"{label}.count は0以上の整数で指定してください")
        normalized = item.get("normalized", False)
        if type(normalized) is not bool or (normalized and component == 5126):
            raise ValueError(f"{label}.normalized の指定が不正です")
        width = sizes[component] * components[kind]
        if "bufferView" in item:
            _glb_span(label, views, item, count, width)
        if "sparse" in item:
            _check_glb_sparse(label + ".sparse", item["sparse"], count, width, views, stream, bin_start)


_GLB_UNSIGNED = {5121: struct.Struct("<B"), 5123: struct.Struct("<H"), 5125: struct.Struct("<I")}


def _glb_rows(label, stream, start, count, row, stride=None):
    """頂点の各属性と番号列を、各回最大64 KiBで読む。"""
    stride = stride or row.size
    per_block = 1 + (65536 - row.size) // stride
    while count:
        n = min(count, per_block)
        size = (n - 1) * stride + row.size
        stream.seek(start)
        block = stream.read(size)
        if len(block) != size:
            raise ValueError(f"{label} が途中で切れています")
        if stride == row.size:
            yield from row.iter_unpack(block)
        else:
            for offset in range(0, size, stride):
                yield row.unpack_from(block, offset)
        start += n * stride
        count -= n


def _glb_values(label, item, row, views, stream, bin_start):
    """差し替え後に使う要素だけを返す。元の配列が省略された部分は全て0で検査不要。"""
    def rows(source, n, fmt):
        view = views[source["bufferView"]]
        start = bin_start + view.get("byteOffset", 0) + source.get("byteOffset", 0)
        return _glb_rows(label, stream, start, n, fmt, view.get("byteStride"))

    replaced = iter(())
    if "sparse" in item:
        data = item["sparse"]
        idx = data["indices"]
        positions = rows(idx, data["count"], _GLB_UNSIGNED[idx["componentType"]])
        replaced = zip((i for i, in positions), rows(data["values"], data["count"], row))
    if "bufferView" in item:
        change = next(replaced, None)
        for i, values in enumerate(rows(item, item["count"], row)):
            if change is not None and i == change[0]:
                yield i, change[1], True
                change = next(replaced, None)
            else:
                yield i, values, False
    else:
        for i, values in replaced:
            yield i, values, True


def _check_glb_indices(label, item, limit, views, stream, bin_start):
    row = _GLB_UNSIGNED[item["componentType"]]
    for i, (value,), changed in _glb_values(label, item, row, views, stream, bin_start):
        if value >= limit:
            where = "差し替え後の" if changed else ""
            raise ValueError(f"{label}[{i}] の{where}頂点番号 {value} が範囲外です（頂点数 {limit}）")


def _check_glb_sparse(label, data, count, width, views, stream, bin_start):
    if not isinstance(data, dict):
        raise ValueError(f"{label} はオブジェクトで指定してください")
    n = data.get("count")
    if type(n) is not int or not 0 <= n <= count:
        raise ValueError(f"{label}.count は0から{count}までの整数で指定してください")
    indices, values = data.get("indices"), data.get("values")
    if not isinstance(indices, dict) or not isinstance(values, dict):
        raise ValueError(f"{label} に indices と values が必要です")
    component = indices.get("componentType")
    if type(component) is not int or component not in (5121, 5123, 5125):
        raise ValueError(f"{label}.indices.componentType は符号なし整数で指定してください")
    size = _GLB_UNSIGNED[component].size
    start = _glb_span(label + ".indices", views, indices, n, size, sparse=True)
    _glb_span(label + ".values", views, values, n, width, sparse=True)
    previous = -1
    for value, in _glb_rows(label + ".indices", stream, bin_start + start, n, _GLB_UNSIGNED[component]):
        if not previous < value < count:
            raise ValueError(f"{label}.indices の番号 {value} が昇順でないか範囲外です")
        previous = value


def _model_steps(label, steps):
    """poly.run が別の形を組む add・boolean の内側も、形を作らずにたどる。"""
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{label} に形を作る手順が必要です")
    for i, step in enumerate(steps):
        at = f"{label}[{i}]"
        options = {}
        if isinstance(step, list) and (len(step) == 1 or len(step) == 2 and isinstance(step[1], dict)):
            if len(step) == 2:
                options = step[1]
            step = step[0]
        if not isinstance(step, str) or not step.strip():
            raise ValueError(f"{at} に操作名か [操作名, 設定] が必要です")
        if step == "wrap":
            raise ValueError(f"{at}: 人物に沿わせる wrap は背景に使えません")
        if step == "boolean":
            if i == 0 or options.keys() - {"steps", "mode"}:
                raise ValueError(f"{at}: boolean は立体の後に steps と必要に応じて mode を指定してください")
            if options.get("mode", "difference") not in ("difference", "union", "intersection"):
                raise ValueError(f"{at}.mode は difference / union / intersection です")
        if step in ("add", "boolean"):
            _model_steps(f"{at}.steps", options.get("steps"))


def _model_parts(path, read):
    """poly.build の入口だけを調べる。メッシュの組み立てや描画はしない。"""
    try:
        model = _read_json(path, read(path))
    except ValueError as exc:
        raise ValueError(f"背景モデル {path} を読み取れません（{exc}）") from exc
    parts = model.get("parts") if isinstance(model, dict) else None
    if not isinstance(parts, list) or not parts:
        raise ValueError(f"{path}: parts に背景モデルの部品が必要です")
    for i, part in enumerate(parts):
        label = f"{path}: parts[{i}]"
        if not isinstance(part, dict) or not isinstance(part.get("name"), str) or not part["name"].strip():
            raise ValueError(f"{label}.name に部品名が必要です")
        materials = part.get("materials", [])
        if not isinstance(materials, list) or not all(isinstance(m, dict) for m in materials):
            raise ValueError(f"{label}.materials は材質の配列で指定してください")
        if not materials and not isinstance(part.get("material", {}), dict):
            raise ValueError(f"{label}.material はオブジェクトで指定してください")
        if "cloth" in part or "petals" in part:
            if "lod_ratio" in part:
                raise ValueError(f"{label}.lod_ratio は独立した静止物にのみ指定できます")
            continue
        if any(key in part for key in ("shell", "pleats", "flat", "cape", "relief")):
            raise ValueError(f"{label}: 人物専用の部品は背景に使えません")
        if "carve" in part or "plumes" in part:
            continue
        if "zori" in part or "shoe" in part:
            raise ValueError(f"{label}: 人物専用の部品は背景に使えません")
        if "lod_ratio" in part:
            ratio = part["lod_ratio"]
            if type(ratio) not in (int, float) or not 0 < ratio < 1:
                raise ValueError(f"{label}.lod_ratio は0より大きく1未満です")
        if part.get("wrinkles"):
            raise ValueError(f"{label}.wrinkles は人物に着せるときだけ使えます")
        _model_steps(f"{label}.steps", part.get("steps"))
    return parts


def _paint_array(label, image):
    """paint.Canvas が画像として扱う H×W または H×W×1〜4 の数値配列。"""
    if not isinstance(image, list) or not image or not isinstance(image[0], list) or not image[0]:
        raise ValueError(f"{label} に画像のパスか空でない画素の配列が必要です")
    width, first = len(image[0]), image[0][0]
    channels = len(first) if isinstance(first, list) else None
    if channels is not None and not 1 <= channels <= 4:
        raise ValueError(f"{label} の画素は1〜4成分で指定してください")
    for y, row in enumerate(image):
        if not isinstance(row, list) or len(row) != width:
            raise ValueError(f"{label}[{y}] の幅が先頭の行と異なります")
        for x, pixel in enumerate(row):
            if channels is None:
                pixel = (pixel,)
            elif not isinstance(pixel, list) or len(pixel) != channels:
                raise ValueError(f"{label}[{y}][{x}] の成分数が一致しません")
            # 塗りでは float32 へ変換してから色を正規化する。
            if any(type(v) not in (int, float) or not abs(v) <= 3.4028234663852886e38 for v in pixel):
                raise ValueError(f"{label}[{y}][{x}] を有限の画素値に変換できません")


def _paint_settings(paint, label):
    """shade.surface._ops と同じ範囲。画像や描画用の配列は作らない。"""
    if isinstance(paint, list):
        return paint
    if not isinstance(paint, dict) or set(paint) - {"ops", "size", "seed"}:
        raise ValueError(f"{label} は操作一覧か、ops・size・seed の設定で指定してください")
    for key, low, high in (("size", 32, 4096), ("seed", 0, 999999)):
        if key in paint and (type(paint[key]) is not int or not low <= paint[key] <= high):
            raise ValueError(f"{label}.{key} は{low}〜{high}の整数で指定してください")
    return paint.get("ops")


# 配布前検査では NumPy・SciPy に依存する paint を読み込まない。
_PAINT_OPS = ("fill", "brush_uv", "brush_3d", "stripe", "decal", "bake_ao", "bake_edge", "noise", "layer")
_PAINT_CHANNELS = ("color", "rough", "metal", "ao")
_PAINT_BLENDS = ("normal", "multiply", "overlay", "screen", "add")
_PAINT_DECAL_SHAPES = ("circle", "rect", "diamond", "star", "ring", "cross", "image")


def _paint_images(ops, label):
    if not isinstance(ops, list) or not ops:
        raise ValueError(f"{label} に塗りの操作が必要です")
    for i, op in enumerate(ops):
        if not isinstance(op, dict):
            raise ValueError(f"{label}[{i}]: 塗りの操作はオブジェクトで指定してください")
        at = f"{label}[{i}]"
        kind = op.get("op")
        if kind not in _PAINT_OPS:
            raise ValueError(f"{at}.op に未対応の塗り操作があります")
        for key, choices in (("channel", _PAINT_CHANNELS), ("blend", _PAINT_BLENDS)):
            if key in op and op[key] not in choices:
                raise ValueError(f"{at}.{key} の指定が不正です")
        opacity = op.get("opacity", 1)
        if type(opacity) not in (float, int) or not 0 <= opacity <= 1:
            raise ValueError(f"{at}.opacity は0〜1の数値で指定してください")
        if kind == "layer" and not {"ops", "color", "value", "source"}.intersection(op):
            raise ValueError(f"{at}.layer の内容がありません")
        if kind == "decal" and op.get("shape", "circle") not in _PAINT_DECAL_SHAPES:
            raise ValueError(f"{at}.shape に未対応の形があります")
        if kind == "decal" and op.get("shape") == "image":
            image = op.get("image")
            if isinstance(image, str) and image.strip():
                yield image
            else:
                _paint_array(f"{label}[{i}].image", image)
        if "ops" in op:
            yield from _paint_images(op["ops"], f"{label}[{i}].ops")


def _model_images(path, parts, files, read, sizes):
    """shade.bake.material と shade.surface の画像をモデルの場所から解決する。"""
    if __package__:
        from .release import _valid_base_png
    else:
        from release import _valid_base_png

    def image(name, label, optional=False):
        source = _sample_path(path, label, name, files)
        if source not in files:
            if optional:
                return None
            raise ValueError(f"{label} の画像が収録されていません（{source}）")
        if source not in sizes:
            data = read(source)
            png = source.lower().endswith(".png")
            jpeg = source.lower().endswith((".jpg", ".jpeg"))
            if (not data or (png and not _valid_base_png(data))
                    or (jpeg and not _jpeg_layout(io.BytesIO(data), 0, len(data)))):
                raise ValueError(f"{label} の画像が壊れています（{source}）")
            sizes[source] = (int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")) if png else None
        return sizes[source]

    for i, part in enumerate(parts):
        label = f"{path}: parts[{i}]"
        if "paint" in part:
            ops = _paint_settings(part["paint"], label + ".paint")
            for name in _paint_images(ops, label + ".paint"):
                image(name, label + ".paint")
        for j, material in enumerate(part.get("materials") or [part.get("material", {})]):
            if "baked" not in material:
                continue
            folder = material["baked"]
            where = f"{label}.materials[{j}].baked"
            if len(material) != 1 or not isinstance(folder, str) or not folder.strip():
                raise ValueError(f"{where} に画像のフォルダだけを指定してください")
            size = None
            for channel in ("albedo", "normal", "roughness", "metallic", "ao"):
                dim = image(f"{folder}/{channel}.png", where, optional=channel == "ao")
                if dim is None:
                    continue
                if not 32 <= dim[0] <= 4096 or dim[0] != dim[1] or (size and size != dim):
                    raise ValueError(f"{where} の画像の寸法が不正です（{channel}.png {dim}）")
                size = dim


_GRAPH_FIELDS = {
    "alpha", "behind", "both", "color", "cutout", "double", "emit", "fuzz", "gloss", "graph",
    "ink", "ink_color", "metal", "noise", "project", "receive", "repeat", "rim", "role", "rough",
    "seed", "set", "shade", "shadow", "size", "sphere", "through", "tile", "turn", "visible", "world",
}
_GRAPH_SIZES = (64, 128, 256, 512, 1024, 2048)


def _graph_settings(material, label):
    """shade.surface.material の貼り方は、組み込みの見本にも自作のグラフにも共通。"""
    bad = material.keys() - _GRAPH_FIELDS
    if bad:
        raise ValueError(f"{label}: graph と一緒には書けない項目 {sorted(bad)}")
    project = material.get("project", "box")
    if project not in ("box", "uv"):
        raise ValueError(f"{label}: project は box か uv です")
    wrong = "repeat" if project == "box" else "tile"
    if wrong in material:
        raise ValueError(f"{label}: project が {project} のとき {wrong} は使えません")
    size = material.get("size", 512)
    if type(size) is not int or size not in _GRAPH_SIZES:
        raise ValueError(f"{label}: size は {_GRAPH_SIZES} から選んでください")
    seed = material.get("seed", 0)
    if type(seed) is not int or not 0 <= seed <= 999999:
        raise ValueError(f"{label}: seed は0〜999999の整数です")
    repeat = material.get("repeat", [1, 1])
    if not isinstance(repeat, list) or len(repeat) != 2:
        raise ValueError(f"{label}: repeat は [横, 縦] です")
    for key, value, low, high in (("repeat[0]", repeat[0], .01, 1000), ("repeat[1]", repeat[1], .01, 1000),
                                  ("tile", material.get("tile", .5), .001, 1000),
                                  ("turn", material.get("turn", 0), -360, 360)):
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{label}: {key} は{low}〜{high}の数です")
    changes = material.get("set", {})
    if not isinstance(changes, dict) or not all(isinstance(v, dict) for v in changes.values()):
        raise ValueError(f"{label}: set にノードごとの設定が必要です")
    return changes


# shade.graph の出力名だけを照合する。検査に NumPy・SciPy を必要としない。
_GRAPH_OUTPUTS = {
    "const": ("value",), "uv": ("uv", "u", "v"), "checker": ("color", "mask"),
    "corrosion": ("mask", "height", "roughness", "metallic"), "noise": ("value",), "fbm": ("value",),
    "voronoi": ("dist", "f2", "edge", "id", "cell"), "stripe": ("value",), "gradient": ("value",),
    "wood": ("value", "rings"), "brick": ("height", "mask", "id"), "weave": ("height", "warp", "weft", "id"),
    "math": ("value",), "mix": ("value",), "ramp": ("color",), "invert": ("value",), "hsv": ("color",),
    "level": ("value",), "height_to_normal": ("normal",), "ao_from_height": ("ao",), "surface": ("surface",),
}


def _graph_links(nodes, label):
    """上書き後のIDで参照を解く。後に書いたノードへの参照も許す。"""
    from graphlib import CycleError, TopologicalSorter
    order = TopologicalSorter()
    for key, node in nodes.items():
        for field, value in node.items():
            if not isinstance(value, dict) or "ref" not in value:
                continue
            at = f"{label}: {key}.{field}"
            target = value["ref"]
            if not isinstance(target, str) or target not in nodes:
                raise ValueError(f"{at} の参照先ノードがありません（{target!r}）")
            if value.keys() - {"ref", "port", "out"} or ("port" in value and "out" in value):
                raise ValueError(f"{at} の参照には ref と port または out を指定してください")
            port = value.get("port", value.get("out"))
            if port is not None and port not in _GRAPH_OUTPUTS[nodes[target]["type"]]:
                raise ValueError(f"{at} の参照先 {target} に出力 {port!r} はありません")
            order.add(key, target)
    try:
        order.prepare()
    except CycleError as error:
        raise ValueError(f"{label}: ノードの参照が循環しています（{' → '.join(error.args[1])}）") from error


# 組み込みの見本は画像を作らず、名前と set の宛先だけを調べる。
_GRAPH_PRESETS = {
    "brushed_metal": "uv_brush streak streak2 fine macro h albedo rough nrm ao out",
    "painted_wood": "planks grain wear_n wear_m raw_col paint_col mix_col col_final h_wood h_chip h_sum h h_cl rough nrm ao out",
    "worn_brick": "br grit chip b_hue b_var col h1 h2 h3 h_a h h_cl rough nrm ao out",
    "woven_cloth": "wv dye c_base c_dye col rough nrm ao out",
    "glazed_ceramic": "tile crackle cr_line pool glaze glaze_cr col h_cr h h_all h_cl rough nrm ao out",
    "wet_cobble": "cell grain dome h_g h h_cl wet stone_c stone_g col rough nrm ao out",
    "crystal_gem": "fac shim edge_m gem_c col h rough emit_m emit_c nrm ao out",
    "weathered_steel": ("rust stain tone speck peel chip paint stain_f paint_st rust_mix rust_c metal_c rust_f "
                        "under col paint_r0 paint_r rough metal paint_h film base_h h nrm ao out"),
}


def _model_graphs(path, parts, files, read, graphs):
    """材質グラフのファイルとノードの指定を調べる。見本名の展開・画像生成は行わない。"""
    for i, part in enumerate(parts):
        for j, material in enumerate(part.get("materials") or [part.get("material", {})]):
            if "graph" not in material:
                continue
            label = f"{path}: parts[{i}].materials[{j}].graph"
            changes = _graph_settings(material, label)
            graph = material["graph"]
            if isinstance(graph, str) and graph.strip():
                if not graph.lower().endswith(".json"):
                    if "/" in graph or not _document_path(graph):
                        raise ValueError(f"{label}: 材質グラフのファイルには .json を指定してください")
                    if graph not in _GRAPH_PRESETS:
                        raise ValueError(f"{label}: 材質グラフの見本 {graph!r} がありません")
                    missing = changes.keys() - set(_GRAPH_PRESETS[graph].split())
                    if missing:
                        raise ValueError(f"{label}: 見本 {graph} に set のノードがありません（{sorted(missing)}）")
                    continue
                source = _sample_path(path, label, graph, files)
                if source not in files:
                    raise ValueError(f"{label} の材質グラフが収録されていません（{source}）")
                if source not in graphs:
                    try:
                        graphs[source] = _read_json(source, read(source).removeprefix(b"\xef\xbb\xbf"))
                    except ValueError as exc:
                        raise ValueError(f"{label}: {source} を読み取れません（{exc}）") from exc
                graph = graphs[source]
                label += f"（{source}）"
            nodes = graph.get("nodes") if isinstance(graph, dict) else None
            if not isinstance(nodes, list) or not nodes:
                raise ValueError(f"{label}: nodes に材質のノードが必要です")
            if graph.keys() - {"name", "nodes", "output", "description", "version"}:
                raise ValueError(f"{label}: 材質グラフに未知の項目があります")
            if "name" in graph and (not isinstance(graph["name"], str) or not graph["name"]):
                raise ValueError(f"{label}: name に材質グラフの名前が必要です")
            ids = set()
            effective = {}
            for k, node in enumerate(nodes):
                key = node.get("id") if isinstance(node, dict) else None
                if not isinstance(key, str) or not key or key in ids:
                    raise ValueError(f"{label}: nodes[{k}].id が空か重複しています")
                ids.add(key)
                updated = {**node, **changes.get(key, {})}
                name = updated["id"]
                if not isinstance(name, str) or not name or name in effective:
                    raise ValueError(f"{label}: 上書き後の nodes[{k}].id が空か重複しています")
                kind = updated.get("type")
                if not isinstance(kind, str) or kind not in _GRAPH_OUTPUTS:
                    raise ValueError(f"{label}: nodes[{k}].type が不正です（{kind!r}）")
                effective[name] = updated
            missing = changes.keys() - ids
            if missing:
                raise ValueError(f"{label}: set のノードがありません（{sorted(missing)}）")
            _graph_links(effective, label)
            surfaces = {name for name, node in effective.items() if node["type"] == "surface"}
            output = graph.get("output")
            if (output is None and len(surfaces) != 1) or (output is not None and
                    (not isinstance(output, str) or output not in surfaces)):
                raise ValueError(f"{label}: surface の出力ノードを一つ指定してください")


def _project_designs(files, read=None, *, root=None):
    """収録する設計だけで人物と門の行き先を解決する。往復する場面も一度ずつ調べる。"""
    if __package__:
        from . import game_spec, spec
    else:  # python halo/release_audit.py
        import game_spec, spec
    if read is None:
        read = files.__getitem__
    designs = {}
    sources = set()
    models = set()
    names = {_portable_name(path): path for path in files}
    pending = [rel for rel in files if _is_project(rel)]
    for rel in pending:
        if rel in designs:
            continue
        raw = read(rel)
        try:
            q = _read_json(rel, raw)
        except ValueError as exc:
            reason = str(exc).removeprefix(f"{rel}: ")
            raise ValueError(f"見本の設計を読み取れません {rel}（{reason}）") from exc
        if not isinstance(q, dict):
            raise ValueError(f"見本の設計はオブジェクトで指定してください {rel}")
        try:
            spec.check_sample(q)
            models.update(_sample_models(rel, q.get("world") or {}, files, names))
            sources.update(_sample_audio(rel, (q.get("movie") or {}).get("audio"), files, root))
            if q.get("game") is not None:
                game = game_spec.check(q["game"])
                for i, portal in enumerate(game.get("portals", [])):
                    if portal["target"] is not None:
                        pending.append(_portal_scene(rel, i, portal["target"], files))
        except spec.SpecError as exc:
            raise ValueError(f"{rel}: {exc}") from exc
        designs[rel] = q
        c = q.get("character")
        if c is None:
            continue
        if "base" in c and (not isinstance(c["base"], str) or not c["base"].strip()):
            raise ValueError(f"character.base は空でない文字列で指定してください {rel}")

    sounds = _sample_sounds(designs, files, read, names)
    for folder, cfg in sounds.items():
        _check_sample_clips(folder, cfg, files, root, names)
        _check_measured(folder, cfg, files, read)
    images = {}
    graphs = {}
    for path in sorted(models):
        _check_model_header(path, files, root)
        if PurePosixPath(path).suffix.lower() == ".json":
            parts = _model_parts(path, read)
            _model_images(path, parts, files, read, images)
            _model_graphs(path, parts, files, read, graphs)
    outputs = _check_movie_inputs(designs, sources.union(designs, models, images, graphs), sounds)
    _check_movie_folders(outputs, names)
    for rel, q in designs.items():
        c = q.get("character") or {}
        if "from" not in c:
            continue
        who = c["from"]
        if len(c) != 1 or not _document_path(who) or "/" in who:
            raise ValueError(f"{rel}: character.from には配布物内の作品名だけを指定してください")
        source = f"projects/{who}/project.json"
        if source not in designs:
            raise ValueError(f"{rel}: character.from の参照先が収録されていません（{source}）")
        actor = designs[source].get("character")
        if actor is None or "from" in actor:
            raise ValueError(f"{rel}: character.from の参照先に直接の人物指定がありません（{source}）")
    return designs


def _effect_nodes(path, nodes):
    """演出の開始順を決められるか、展開や描画の前に調べる。"""
    from graphlib import CycleError, TopologicalSorter
    names = set()
    for i, node in enumerate(nodes):
        name = node.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name) or name in names:
            raise ValueError(f"{path}: nodes[{i}].id に重ならない名前を指定してください")
        names.add(name)
    order = TopologicalSorter()
    for i, node in enumerate(nodes):
        if "after" in node:
            previous = node["after"]
            if not isinstance(previous, str) or previous not in names:
                raise ValueError(f"{path}: nodes[{i}].after の接続元がありません")
            order.add(node["id"], previous)
    try:
        order.prepare()
    except CycleError as exc:
        raise ValueError(f"{path}: after が循環しています: {' → '.join(exc.args[1])}") from exc


def _effect_sources(designs):
    if __package__:
        from .vfx import check_cue
    else:
        from vfx import check_cue

    for rel, design in designs.items():
        groups = [("vfx", design.get("vfx", []))]
        for key, shots in (("movie.shots", (design.get("movie") or {}).get("shots", [])),
                           ("stills", design.get("stills", []))):
            groups.extend((f"{key}[{i}].vfx", shot["vfx"])
                          for i, shot in enumerate(shots) if "vfx" in shot)
        for field, cues in groups:
            if not isinstance(cues, list):
                raise ValueError(f"{rel}: {field} は配列で指定してください")
            for i, cue in enumerate(cues):
                try:
                    check_cue(cue)
                except ValueError as exc:
                    raise ValueError(f"{rel}: {field}[{i}]: {exc}") from exc
                source = cue["source"]
                label = f"{rel}: {field}[{i}].source"
                if not _document_path(source):
                    raise ValueError(f"{label} にプリセット名か作品内の相対パスを指定してください")
                yield label, source, rel.rsplit("/", 1)[0]


def _check_effects(designs, files, read):
    """描画を起動せず、収録する見本の演出と組み合わせ元を収録一覧からたどる。"""
    pending = list(_effect_sources(designs))
    if not pending:
        return
    from graphlib import CycleError, TopologicalSorter
    if __package__:
        from .vfx import CLASSIC, PRESETS, TOP, check_layer, fields, sheet_fits
    else:
        from vfx import CLASSIC, PRESETS, TOP, check_layer, fields, sheet_fits

    def preset(name):
        location = "halo/vfx" if name in CLASSIC else "halo/vfx/presets/art"
        return f"{location}/{name}.json"

    checked = set()
    dependencies = TopologicalSorter()

    while pending:
        label, source, folder = pending.pop()
        path = preset(source) if source in PRESETS else f"{folder}/{source}"
        if path in checked:
            continue
        if path not in files:
            raise ValueError(f"{label} の演出が収録されていません（{path}）")
        raw = read(path)
        doc = _read_json(path, raw.removeprefix(b"\xef\xbb\xbf"))
        if not isinstance(doc, dict):
            raise ValueError(f"{path}: 演出の設計はオブジェクトで指定してください")
        if missing := TOP.keys() - doc.keys():
            raise ValueError(f"{path}: 演出の必須項目がありません {sorted(missing)}")
        fields({key: doc[key] for key in TOP}, TOP, (), path)
        if not sheet_fits(doc["frames"], doc["columns"], doc["size"]):
            raise ValueError(f"{path}: コマ数・列数・画像寸法がシートに収まりません")
        checked.add(path)
        key = "nodes" if "nodes" in doc else "layers"
        parts = doc.get(key)
        if (not isinstance(parts, list) or not 1 <= len(parts) <= 64
                or not all(isinstance(item, dict) for item in parts)):
            raise ValueError(f"{path}: {key} は1〜64件のオブジェクトで指定してください")
        names = set()
        if key == "layers":
            for i, layer in enumerate(parts):
                check_layer(layer, f"{path}: layers[{i}]", names)
        else:
            if doc.get("format") != "halo.vfx/1":
                raise ValueError(f"{path}: 演出の format は halo.vfx/1 です")
            _effect_nodes(path, parts)
            for i, node in enumerate(parts):
                if isinstance(node.get("layer"), dict) and not {"source", "pick", "adjust"}.intersection(node):
                    layer = dict(node["layer"], name=node["id"])
                    if "palette" in node:
                        layer["colors"] = node["palette"]
                    check_layer(layer, f"{path}: nodes[{i}].layer", names)
                    continue
                name = node.get("source")
                if "layer" in node or name not in PRESETS:
                    raise ValueError(f"{path}: nodes[{i}] は layer か登録済みの source を指定してください")
                dependencies.add(path, preset(name))
                pending.append((f"{path}: nodes[{i}].source", name, folder))
    _check_movie_inputs(designs, checked, _sample_sounds(designs, files, read))
    try:
        dependencies.prepare()
    except CycleError as exc:
        raise ValueError(f"演出の参照が循環しています: {' → '.join(exc.args[1])}") from exc


def _is_motion_json(rel):
    # acted/**・joined/** には .JSON も含まれる。分類規則とは別に中身を検査する。
    folded = rel.casefold()
    return folded.startswith("assets/motions/") and folded.endswith(".json")


def _inspect_motion_json(path, blob=None):
    """モーションJSONの non_commercial 記載を検査する。"""
    try:
        doc = _read_json(path, blob)
    except (OSError, ValueError) as e:
        return dict(error=f"JSON読込失敗: {e}")
    if not isinstance(doc, dict):
        return dict(error="モーションJSONはオブジェクトが必要です")
    if "id" in doc and (not isinstance(doc["id"], str) or
                           unicodedata.normalize("NFC", doc["id"]) != unicodedata.normalize("NFC", path.stem)):
        return dict(error="モーションのIDとファイル名が一致しません")
    hits = []
    if _has_non_empty(doc.get("non_commercial")):
        hits.append(("non_commercial", doc["non_commercial"]))
    recipe = doc.get("recipe")
    if isinstance(recipe, dict) and _has_non_empty(recipe.get("non_commercial")):
        hits.append(("recipe.non_commercial", recipe["non_commercial"]))
    if hits:
        return dict(reasons=[dict(field=k, value=v) for k, v in hits])
    return None


def _motion_paths(mid):
    """move.clips.path と同じ順で候補を返す。配布前検査には描画・計算用の依存を持ち込まない。"""
    return (f"assets/motions/{mid}.json", f"assets/motions/acted/{mid}.json", f"assets/motions/joined/{mid}.json")


def _portable_name(name):
    return unicodedata.normalize("NFC", name).casefold()


def _motion_lookup(files):
    """大文字小文字・濁点の表記を区別しない保存先でも、再生候補を照合する。"""
    lookup = {}
    for rel in files:
        if _is_motion_json(rel):
            lookup.setdefault(_portable_name(rel), []).append(rel)
    return lookup


def _motion_conflict(mid, expected, lookup):
    for candidate in _motion_paths(mid):
        for actual in lookup.get(_portable_name(candidate), ()):
            if actual != expected:
                return actual
        if candidate == expected:
            return None


def _read_motion_index(path, blob=None):
    doc = _read_json(path, blob)
    if not isinstance(doc, dict) or not isinstance(doc.get("motions"), list):
        raise ValueError("index.json に motions 配列がありません")
    entries = []
    seen = set()
    for i, entry in enumerate(doc["motions"]):
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"].strip():
            raise ValueError(f"index.json の motions[{i}] のIDが不正です")
        mid = entry["id"]
        if "/" in mid or "\\" in mid:
            raise ValueError(f"index.json の motions[{i}] のIDにフォルダ名は指定できません")
        key = _portable_name(mid)
        if key in seen:
            raise ValueError(f"index.json のモーションIDが重複しています: {mid}")
        seen.add(key)
        name = entry.get("file")
        if (not isinstance(name, str) or "\\" in name or ":" in name
                or any(part in ("", ".", "..") for part in name.split("/"))
                or not name.endswith(".json") or name == "index.json"):
            raise ValueError(f"index.json の motions[{i}] の参照先が不正です")
        # 再生時は move.clips.path がIDからファイル名を決める。
        rel = f"assets/motions/{name}"
        if rel not in _motion_paths(mid):
            raise ValueError(f"index.json のIDと参照先が一致しません: {mid} / {name}")
        entries.append((entry, rel))
    return doc, entries


def _has_text(blob):
    """通知・必須文書がUTF-8で読めるかを検査する。文面の承認は扱わない。"""
    try:
        text = blob.decode("utf-8-sig")
    except UnicodeDecodeError:
        return False
    # 旧版で文書の場所に保存された検査レポートは、名前が正しくても文書に数えない。
    if text.lstrip().startswith("{") and '"legal_files_present"' in text:
        try:
            record = json.loads(text)
        except (ValueError, RecursionError):
            pass  # 一般の文書にJSONの構文は求めない。
        else:
            if (isinstance(record, dict) and record.get("mode") in ("stage", "workspace")
                    and {"ok", "legal_files_present", "missing_legal_files", "missing_notices",
                         "index_references_denied", "counts", "target"} <= record.keys()):
                return False
    return "\0" not in text and any(c.isprintable() and not c.isspace() for c in text)


def _required_notices(manifest, files):
    """同梱物はMacの濁点・英字の大小も照合する。通知文書自体は指定どおりの名前が必要。"""
    included = {_portable_name(name) for name in files}
    for trigger, notices in manifest.get("required_notices", {}).items():
        if _portable_name(trigger) in included:
            for notice in notices:
                yield trigger, notice


def inspect_contents(root, files, manifest, *, _matchers=None, require_legal=False, _read=None):
    """ファイル内容・通知同梱・index.json 参照・法的ファイルを検査する。"""
    root = Path(root)
    file_set = set(files)
    non_commercial_content = []
    index_references_denied = []
    missing_notices = []
    missing_legal_files = []
    matchers = _matchers if _matchers is not None else _build_matchers(manifest)

    for rel in files:
        if _is_motion_json(rel) and rel != "assets/motions/index.json":
            found = _inspect_motion_json(root / rel, _read(rel) if _read else None)
            if found:
                non_commercial_content.append(dict(path=rel, **found))

    index_rel = "assets/motions/index.json"
    if index_rel in file_set:
        try:
            _, entries = _read_motion_index(root / index_rel, _read(index_rel) if _read else None)
            lookup = _motion_lookup(files)
            for entry, mrel in entries:
                mid = entry["id"]
                cat, pat = classify_path(mrel, manifest, _matchers=matchers)
                if cat == "deny" or mid.startswith("M"):
                    index_references_denied.append(
                        dict(id=mid, file=mrel, category=cat, pattern=pat)
                    )
                elif mrel not in file_set:
                    index_references_denied.append(dict(id=mid, file=mrel, error="参照先なし"))
                elif conflict := _motion_conflict(mid, mrel, lookup):
                    index_references_denied.append(dict(id=mid, file=mrel, error=f"再生時の参照先が {conflict} と競合します"))
        except (OSError, ValueError) as e:
            index_references_denied.append(dict(id="", file=index_rel, error=str(e)))

    def has_document(rel):
        try:
            return rel in file_set and _has_text(_read(rel) if _read else _read_regular(root / rel))
        except (OSError, ValueError):
            return False

    for trigger, req in _required_notices(manifest, file_set):
        if not has_document(req):
            missing_notices.append(dict(trigger=trigger, notice=req))

    if require_legal:
        for lf in manifest.get("required_legal_files", []):
            if not has_document(lf):
                missing_legal_files.append(lf)

    return dict(
        non_commercial_content=non_commercial_content,
        index_references_denied=index_references_denied,
        missing_notices=missing_notices,
        missing_legal_files=missing_legal_files,
    )


def _sample_list(items, limit=40):
    return items[:limit]


def _stage_changes(root, original, before):
    """内容の検査中に変わった配布物に、検査開始時の判定を出さない。"""
    try:
        current = root.lstat()
    except OSError as exc:
        return [f"配布ステージを再確認できません: {exc}"]
    if _is_link(current) or not os.path.samestat(current, original):
        return ["検査中に配布ステージが変更されました"]
    after = {}
    _, _, issues = _collect_files(root, versions=after)
    # 配布用のコピーは原本から独立させる。作業元の棚卸しでは別名を許す。
    issues.extend(f"{name}: ハードリンクで別のファイル名と実体を共有しています"
                  for name, info in after.items() if info.st_nlink > 1)
    return issues + _file_changes(before, after)


def _document_names(manifest):
    names = set(manifest.get("required_legal_files", ()))
    for trigger, notices in manifest.get("required_notices", {}).items():
        names.add(trigger)
        names.update(notices)
    return names


def _document_paths(manifest):
    # 棚卸し全体を繰り返さず、通知が必要な同梱物の追加も見つける。
    paths = set()
    for name in _document_names(manifest):
        parts = _portable_name(name).split("/")
        paths.update("/".join(parts[:i]) for i in range(1, len(parts) + 1))
    return paths


def _document_changes(root, manifest, before):
    after = {}
    _, _, issues = _collect_files(root, versions=after, only=_document_paths(manifest),
                                  aggregate_dirs=manifest.get("aggregate_workspace_dirs", ()))
    return issues + _file_changes(before, after)


def _file_changes(before, after):
    issues = []
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            issues.append(f"{name}: 検査中に追加されました")
        elif name not in after:
            issues.append(f"{name}: 検査中に見つからなくなりました")
        else:
            old, new = before[name], after[name]
            if (not os.path.samestat(old, new) or old.st_size != new.st_size
                    or old.st_mtime_ns != new.st_mtime_ns or old.st_ctime_ns != new.st_ctime_ns):
                issues.append(f"{name}: 検査中に変更されました")
    return issues


def audit_directory(
    target_dir,
    *,
    mode="workspace",
    manifest=None,
    require_legal=False,
    allow_review=False,
    _copied=None,
    _checked_files=None,
):
    """対象ディレクトリを検査する。

    mode="workspace": 棚卸しレポート（deny/review/unclassified の把握用）
    mode="stage": 有償配布ステージに対する厳格検査（fail-closed）
    """
    if mode not in ("workspace", "stage"):
        raise ValueError(f"不明な mode です: {mode}")
    target = Path(target_dir)
    if not target.is_dir():
        raise ValueError(f"対象ディレクトリが存在しません: {target}")
    original = target.lstat() if mode == "stage" else None
    if original is not None and _is_link(original):
        raise ValueError(f"検査先にリンクは使えません: {target}")
    target = target.resolve()
    rules_version = None
    if manifest is None:
        manifest, rules_version = _load_manifest(DEFAULT_MANIFEST)
    matchers = _build_matchers(manifest)
    agg_dirs = manifest.get("aggregate_workspace_dirs", ()) if mode == "workspace" else None
    versions = {} if mode == "stage" or require_legal else None
    files, aggregated, issues = _collect_files(target, aggregate_dirs=agg_dirs, versions=versions)
    checked = versions
    if mode == "workspace" and require_legal:
        watched = _document_paths(manifest)
        checked = {rel: info for rel, info in versions.items() if _portable_name(rel) in watched}
    if _checked_files is not None and checked is not None:
        _checked_files.update(checked)
    if _copied is not None:
        # コピーと厳格検査の間の変更も拾う。検査開始時の一覧を使い、余分な走査をしない。
        root, written = _copied
        if not os.path.samestat(original, root):
            raise ValueError("コピー先の配布ステージが変更されました")
        issues.extend(_file_changes(written, versions))

    buckets = dict(allow=[], review_required=[], deny=[], unclassified=[])
    for rel in files:
        cat, pat = classify_path(rel, manifest, _matchers=matchers)
        buckets[cat].append(rel)

    if mode == "workspace":
        for d in aggregated:
            sample_rel = d + "_entry"
            cat, _ = classify_path(sample_rel, manifest, _matchers=matchers)
            buckets[cat].append(d)

    def read_checked(rel):
        # 検査中だけ別のフォルダに替わると、終了時の再走査だけでは見分けられない。
        try:
            return _source_bytes(target, rel, versions)
        except (OSError, ValueError) as exc:
            issues.append(f"{rel}: {exc}")
            # None だとJSON検査がパスを再度開く。読めなかったものは空として扱う。
            return b""

    contents = inspect_contents(
        target,
        files,
        manifest,
        _matchers=matchers,
        require_legal=require_legal,
        _read=read_checked if versions is not None else None,
    )
    legal_status = {
        lf: (lf in set(files)) for lf in manifest.get("required_legal_files", [])
    }

    errors = []
    if mode == "stage":
        try:
            def read(rel):
                return _source_bytes(target, rel, versions)
            designs = _project_designs(versions, read, root=target)
            _check_effects(designs, versions, read)
        except (OSError, ValueError) as exc:
            errors.append(f"見本の検査に失敗しました: {exc}")
        if not issues:
            issues = _stage_changes(target, original, versions)
        if not files:
            errors.append("配布ステージに通常ファイルがありません")
        if issues:
            errors.append(f"検査不能: {len(issues)}件（先頭: {issues[0]}）")
        if buckets["deny"]:
            errors.append(f"禁止ファイル混入: {len(buckets['deny'])}件")
        if buckets["unclassified"]:
            errors.append(f"未分類ファイル混入（fail-closed）: {len(buckets['unclassified'])}件")
        if buckets["review_required"] and not allow_review:
            errors.append(f"要確認ファイル混入: {len(buckets['review_required'])}件")
        if contents["non_commercial_content"]:
            errors.append(f"非商用または検査不能なモーション: {len(contents['non_commercial_content'])}件")
        if contents["index_references_denied"]:
            errors.append(f"index.json の形式または参照先に問題あり: {len(contents['index_references_denied'])}件")
    # 棚卸しでも明示的に求められた書類の検査結果は終了値に反映する。
    if (mode == "stage" or require_legal) and contents["missing_notices"]:
        errors.append(f"必須ライセンス通知が欠落・空・読取不能・検査記録との取り違え: {len(contents['missing_notices'])}件")
    if require_legal and not manifest.get("required_legal_files"):
        errors.append("必須法的ファイルの指定がありません（required_legal_files）")
    if require_legal and contents["missing_legal_files"]:
        errors.append(f"必須法的ファイルが欠落・空・読取不能・検査記録との取り違え: {', '.join(contents['missing_legal_files'])}")
    if mode == "workspace" and require_legal and not errors:
        changes = _document_changes(target, manifest, checked)
        if changes:
            issues.extend(changes)
            errors.append(f"検査中に必須文書・通知または同梱物が変更されました: {changes[0]}")

    if rules_version is not None:
        _check_manifest(DEFAULT_MANIFEST, rules_version)
    return dict(
        ok=not errors,
        mode=mode,
        os=platform.system(),
        python=platform.python_version(),
        target=str(target),
        require_legal=require_legal,
        allow_review=allow_review,
        counts={k: len(v) for k, v in buckets.items()},
        aggregated_dirs=aggregated,
        scan_errors=issues,
        samples={k: _sample_list(v) for k, v in buckets.items()},
        deny_list=buckets["deny"] if mode == "stage" else _sample_list(buckets["deny"], 80),
        unclassified_list=buckets["unclassified"],
        review_required_list=buckets["review_required"] if mode == "stage" else _sample_list(buckets["review_required"], 80),
        legal_files_present=legal_status,
        errors=errors,
        **contents,
    )


def _filter_motions_index(index_data, dest_index, kept_motion_files):
    """出力先の assets/motions/index.json のみ商用クリーン版へ書き換える（原本不変更）。"""
    doc, entries = index_data
    doc["motions"] = [
        entry for entry, rel in entries
        if rel in kept_motion_files and not entry["id"].startswith("M")
    ]
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    data = text.replace("\n", os.linesep).encode("utf-8")
    return _write_stage_file(dest_index, data)


def _stage_path(dest, rel, original, folders):
    current = dest.lstat()
    if _is_link(current) or not os.path.samestat(current, original):
        raise ValueError(f"コピー先の配布ステージが変更されました: {dest}")
    out = dest / rel
    parent = dest
    for part in Path(rel).parent.parts:
        parent = parent / part
        # 空のステージから開始したので、今回作ったフォルダだけを再利用する。
        if parent not in folders:
            try:
                parent.mkdir()
            except FileExistsError as exc:
                raise ValueError(f"コピー先に別のフォルダまたはリンクがあります: {parent}") from exc
        info = parent.lstat()
        if _is_link(info):
            raise ValueError(f"コピー先にリンクは使えません: {parent}")
        expected = folders.setdefault(parent, info)
        if not stat.S_ISDIR(info.st_mode) or not os.path.samestat(expected, info):
            raise ValueError(f"コピー先のフォルダが変更されました: {parent}")
    return out


def _source_files(src, manifest):
    versions = {}
    files, _, issues = _collect_files(src, aggregate_dirs=manifest.get("aggregate_workspace_dirs", ()),
                                      versions=versions)
    if issues:
        raise ValueError(f"コピー元に検査不能な項目が{len(issues)}件あります: {issues[0]}")
    return {rel: versions[rel] for rel in files}


@contextmanager
def _source_stream(src, rel, files):
    """列挙時の通常ファイルを読めた場合だけ、その内容を配布物へ渡す。"""
    path = src / rel
    expected = files.get(rel)
    if expected is None:
        raise ValueError(f"コピー元の一覧にありません: {rel}")

    def check(info, reference, *, mixed=False):
        # Windowsではlstatとfstatの照合だけ作成時刻、読み取り前後は同じ取得法でctimeを比較。
        stamp = "st_ctime_ns"
        if mixed and os.name == "nt" and hasattr(reference, "st_birthtime_ns"):
            stamp = "st_birthtime_ns"
        if (_is_link(info) or not stat.S_ISREG(info.st_mode) or not os.path.samestat(info, reference)
                or info.st_size != reference.st_size or info.st_mtime_ns != reference.st_mtime_ns
                or getattr(info, stamp) != getattr(reference, stamp)):
            raise ValueError(f"コピー元が検査中に変更されました: {rel}")

    def check_path():
        parent = src
        for part in Path(rel).parent.parts:
            parent /= part
            if _is_link(parent.lstat()):
                raise ValueError(f"コピー元にリンクは使えません: {rel}")
        check(path.lstat(), expected)

    def opener(name, flags):
        # 最後の確認後に名前付きパイプへ替わっても、書き手を待たず実体を判定する。
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    check_path()
    with open(path, "rb", opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        check(opened, expected, mixed=True)
        yield stream
        check(os.fstat(stream.fileno()), opened)
        check_path()


def _source_bytes(src, rel, files):
    with _source_stream(src, rel, files) as stream:
        return stream.read()


class _DigestReader:
    """一時ファイルへ渡す前の原本を、コピーと同じ一巡で記録する。"""
    def __init__(self, source):
        self.source = source
        self.checksum = hashlib.sha256()

    def read(self, size=-1):
        chunk = self.source.read(size)
        self.checksum.update(chunk)
        return chunk


class _SyncError(OSError):
    """同期だけが失敗し、書き込んだ内容と実体を確認できた場合。"""
    def __init__(self, path, saved, error):
        super().__init__(f"書き込みを同期できません: {path}（{error}）")
        self.saved = saved


def _write_stage_file(path, data, info=None, *, expected=None):
    # 列挙後に替わった原本から時刻や権限を再取得しない。
    sync_error = None
    with path.open("x+b") as output:
        if isinstance(data, bytes):
            expected = hashlib.sha256(data).digest()
            output.write(data)
            size = len(data)
        else:
            shutil.copyfileobj(data, output)
            size = info.st_size
        output.flush()
        fd = output.fileno()
        # パスを開き直さず、書いたファイル自身を読む。時刻と権限は照合後に戻す。
        before = os.fstat(fd)
        if before.st_size != size:
            raise ValueError(f"コピー先が書き込み中に変更されました: {path}")
        output.seek(0)
        actual = hashlib.sha256()
        block = 1024 ** 2
        for offset in range(0, size, block):
            actual.update(output.read(min(block, size - offset)))
        after = os.fstat(fd)
        if (before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns
                or after.st_size != size):
            raise ValueError(f"コピー先が読み戻し中に変更されました: {path}")
        if actual.digest() != expected:
            raise ValueError(f"書き込み後の内容が一致しません: {path}")
        if after.st_nlink > 1:
            raise ValueError(f"ハードリンクで別名が付いたコピー先の属性は変更できません: {path}")
        if info is not None and os.utime in os.supports_fd:
            os.utime(fd, ns=(info.st_atime_ns, info.st_mtime_ns))
        if info is not None and os.chmod in os.supports_fd:
            os.chmod(fd, stat.S_IMODE(info.st_mode))
        written = os.fstat(fd)
        try:
            os.fsync(fd)
        except OSError as error:
            sync_error = error
    # Windowsでは閉じてから更新時刻が確定する。以後の比較はlstat同士で行う。
    current = path.lstat()
    if (_is_link(current) or current.st_nlink > 1 or not os.path.samestat(written, current)
            or written.st_size != size or current.st_size != size
            or (os.name != "nt" and (current.st_mtime_ns != written.st_mtime_ns
                                     or current.st_ctime_ns != written.st_ctime_ns))):
        raise ValueError(f"コピー先が書き込み中に変更されました: {path}")
    if sync_error is not None:
        raise _SyncError(path, current, sync_error) from sync_error
    return current


def _source_index(src, files, manifest, matchers, allowed_cats):
    index = "assets/motions/index.json"
    index_data = _read_motion_index(src / index, _source_bytes(src, index, files))
    lookup = _motion_lookup(rel for rel in files if rel.casefold().startswith("assets/motions/")
                            and classify_path(rel, manifest, _matchers=matchers)[0] in allowed_cats)
    for entry, rel in index_data[1]:
        mid = entry["id"]
        if mid.startswith("M") or classify_path(rel, manifest, _matchers=matchers)[0] not in allowed_cats:
            continue
        if rel not in files:
            raise ValueError(f"index.json の参照先がありません: {rel}")
        if conflict := _motion_conflict(mid, rel, lookup):
            raise ValueError(f"index.json の参照先 {rel} は再生時に {conflict} と競合します")
    return index_data


def build_stage(src_root, dest_dir, *, manifest=None, include_review=False):
    """allow（および任意で review_required）のみを dest_dir へクリーンコピーする。"""
    rules_version = None
    if manifest is None:
        manifest, rules_version = _load_manifest(DEFAULT_MANIFEST)
    report, copied = _copy_stage(src_root, dest_dir, manifest=manifest, include_review=include_review)
    issues = _stage_changes(Path(dest_dir), *copied)
    if issues:
        raise ValueError(f"コピー先を確認できません: {issues[0]}")
    if rules_version is not None:
        _check_manifest(DEFAULT_MANIFEST, rules_version)
    return report


def _copy_stage(src_root, dest_dir, *, manifest, include_review):
    src = Path(src_root).resolve()
    dest = Path(dest_dir)
    if not src.is_dir():
        raise ValueError(f"コピー元が存在しません: {src}")
    location = dest.resolve()
    if location == src:
        raise ValueError("コピー元とコピー先が同じディレクトリです")
    anchor, parent_info = _output_parent(location)
    original = dest.lstat() if os.path.lexists(dest) else None
    if original is not None and (_is_link(original) or not stat.S_ISDIR(original.st_mode) or any(dest.iterdir())):
        raise ValueError(f"コピー先には新規または空の通常フォルダを指定してください: {dest}")
    matchers = _build_matchers(manifest)
    files = _source_files(src, manifest)
    allowed_cats = {"allow", "review_required"} if include_review else {"allow"}
    allowed = {rel: info for rel, info in files.items()
               if classify_path(rel, manifest, _matchers=matchers)[0] in allowed_cats}
    # 作品内へ配布物のJSONやPythonが入ると、設計の版が変わって保存を再開できない。
    has_design = any(rel.casefold().endswith((".json", ".py")) for rel in allowed)
    if has_design:
        _check_project_output(location, "配布ステージ")
    if dest.resolve() != location or not os.path.samestat(anchor.lstat(), parent_info):
        raise ValueError(f"コピー先の親フォルダが変更されました: {dest}")
    if original is None:
        _check_new_folders(location, "配布ステージ")
        location.mkdir(parents=True)
        original = location.lstat()
    if _is_link(original) or not os.path.samestat(original, dest.lstat()):
        raise ValueError(f"コピー先の配布ステージが変更されました: {dest}")
    if any(location.iterdir()):
        raise FileExistsError(f"検査中にコピー先に別の保存がありました: {dest}")
    dest = location

    index = "assets/motions/index.json"
    index_data = None
    if index in allowed:
        index_data = _source_index(src, files, manifest, matchers, allowed_cats)
    # 収録対象外の作品が手元にあっても参照を通さない。検査したバイト列をそのままコピーする。
    verified = {}

    def read(rel):
        verified[rel] = _source_bytes(src, rel, files)
        return verified[rel]

    designs = _project_designs(allowed, read, root=src)
    _check_effects(designs, allowed, read)
    if has_design:
        _check_project_output(dest, "配布ステージ")
    folders = {}
    def destination(rel):
        return _stage_path(dest, rel, original, folders)

    copied = {}
    skipped_non_commercial = []
    kept_motion_files = set()

    for rel in files:
        if rel not in allowed:
            continue
        if rel == index:
            continue
        if rel in verified:
            copied[rel] = _write_stage_file(destination(rel), verified[rel], files[rel])
            continue
        motion = None
        if _is_motion_json(rel):
            # 検査後に再度開くと、別の保存が検査を通らずに混ざる。
            motion = _source_bytes(src, rel, files)
            found = _inspect_motion_json(src / rel, motion)
            if found and "error" in found:
                raise ValueError(f"{rel}: {found['error']}")
            if found:
                skipped_non_commercial.append(rel)
                continue
            kept_motion_files.add(rel)
        if motion is not None:
            copied[rel] = _write_stage_file(destination(rel), motion, files[rel])
        else:
            # 読取中の変更を確認するまで出力先を作らない。大きな素材はメモリに抱えない。
            with tempfile.SpooledTemporaryFile(max_size=4 * 1024**2) as staged:
                with _source_stream(src, rel, files) as source:
                    reader = _DigestReader(source)
                    shutil.copyfileobj(reader, staged)
                staged.seek(0)
                copied[rel] = _write_stage_file(destination(rel), staged, files[rel],
                                                expected=reader.checksum.digest())

    if index_data is not None:
        copied[index] = _filter_motions_index(index_data, destination(index), kept_motion_files)

    return dict(
        src=str(src),
        dest=str(dest),
        include_review=include_review,
        copied_count=len(copied),
        skipped_non_commercial=skipped_non_commercial,
    ), (original, copied)


def _format_summary(report):
    c = report["counts"]
    lines = [
        f"[release_audit] mode={report['mode']} ok={report['ok']} os={report['os']} python={report['python']}",
        f"  対象: {report['target']}",
        f"  分類: allow={c['allow']} / review_required={c['review_required']} / deny={c['deny']} / unclassified={c['unclassified']}",
        f"  内容: non_commercial_content={len(report['non_commercial_content'])} / "
        f"index_references_denied={len(report['index_references_denied'])} / "
        f"missing_notices={len(report['missing_notices'])}",
        f"  法的ファイル: {report['legal_files_present']}",
    ]
    if report["errors"]:
        lines.append("  エラー:")
        for e in report["errors"]:
            lines.append(f"    - {e}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="有償・商用配布ホワイトリスト検査ツール")
    parser.add_argument("--root", type=Path, default=ROOT, help="検査元ルート（既定: リポジトリルート）")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="配布マニフェストJSON")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--stage", type=Path, help="配布ステージディレクトリを厳格検査")
    target.add_argument("--copy-stage", type=Path, help="新規または空の配布ステージを作成し厳格検査")
    parser.add_argument("--include-review", action="store_true", help="--copy-stage 時に review_required も同梱")
    parser.add_argument("--allow-review", action="store_true", help="--stage 検査時に review_required を許容")
    parser.add_argument("--require-legal", action="store_true", help="棚卸し・配布検査の両方で必須文書・通知の欠落・空欄・読取不能・検査記録との取り違えをエラーにする")
    parser.add_argument("--json", action="store_true", help="JSON形式で標準出力へ返す")
    parser.add_argument("--out", type=Path, help="検査レポートJSONの新規保存先（上書き不可）")
    args = parser.parse_args(argv)
    try:
        report = _run(args)
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps(dict(ok=False, errors=[str(exc)]), ensure_ascii=False))
        else:
            print(f"[release_audit] {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else _format_summary(report))
    return 0 if report["ok"] else 1


# control.edits.design_files の除外先。検査単体ではNumPyを使うcontrolを読み込まない。
_REVIEW_DIRS = {"renders", "review", "check", "export", "parts", "motion", "match", "__pycache__"}


def _review_dir(folder):
    name = folder.name.casefold()
    if name not in _REVIEW_DIRS:
        return False
    if not folder.exists():
        return folder.name == name
    # Macで review と指定しても、設計の走査が見る実名は Review の場合がある。
    return name in os.listdir(folder.parent) and folder.samefile(folder.with_name(name))


def _check_project_output(folder, label):
    """新規ファイルでも作品の設計に加わると、保存済みの進行を再開できなくなる。"""
    for parent in (folder, *folder.parents):
        if (parent / "project.json").is_file():
            raise ValueError(f"{label}が作品の設計に混ざります。作品の外か check フォルダに保存してください（{folder}）")
        if _review_dir(parent):
            break


def _check_project_name(path, label):
    if path.name.casefold() == "project.json":
        raise ValueError(f"{label}に作品の設定名は使えません（{path}）")
    if path.suffix.casefold() in (".json", ".py"):
        _check_project_output(path.parent, label)


def _check_new_folders(folder, label):
    # 設定名でフォルダを作ると、後からその設定を保存できなくなる。
    for parent in (folder, *folder.parents):
        if parent.exists():
            break
        _check_project_name(parent, label)


def _report_path(path, stage):
    dest = path.resolve()
    if stage is not None:
        # Macでは英字の大小や濁点の表現が違っても、同じフォルダを指すことがある。
        if dest.is_relative_to(stage.resolve()) or (stage.exists() and any(
                parent.exists() and parent.samefile(stage) for parent in dest.parents)):
            raise ValueError("検査レポートは配布ステージの外に保存してください")
    # models が別フォルダへのリンクの場合も、作品側の名前と実際の保存先を調べる。
    for target in dict.fromkeys((dest, path.absolute())):
        _check_project_name(target, "検査レポート")
        _check_new_folders(target.parent, "検査レポート")
    return dest


def _check_report_name(dest, root, manifest):
    """失敗の記録自体が次回の必須文書や通知として数えられるのを防ぐ。"""
    root = root.resolve()
    report = Path(_portable_name(str(dest)))
    for name in _document_names(manifest):
        required = Path(_portable_name(str(root / name)))
        # ファイルの位置にフォルダを作る場合と、その逆も避ける。
        if report.is_relative_to(required) or required.is_relative_to(report):
            raise ValueError(f"検査レポートが必須文書・通知または同梱物と重なります（{name}）。別の保存先を指定してください")


def _output_parent(dest):
    """検査中に同じ名前で作り直された保存先と区別する。"""
    for parent in dest.parents:
        try:
            return parent, parent.lstat()
        except FileNotFoundError:
            continue
    raise ValueError(f"保存先を確認できません: {dest}")


def _save_report(dest, data, check_dest):
    """検査の終わった記録だけを新規名へ移す。保存中に変わった別の版は残す。"""
    folder = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".halo-audit-"))
    owner = folder.lstat()
    tmp = folder / dest.name
    saved = None
    removed = False

    def check_folder():
        current = folder.lstat()
        if _is_link(current) or not stat.S_ISDIR(current.st_mode) or not os.path.samestat(current, owner):
            raise ValueError(f"検査レポートの作業先が変更されました: {folder}")

    def matches(path, *, moved=False):
        current = path.lstat()
        # 移動でctimeが変わるため、移動後は内容も照合する。
        return (not _is_link(current) and os.path.samestat(current, saved)
                and current.st_nlink == 1 and current.st_mode == saved.st_mode
                and current.st_mtime_ns == saved.st_mtime_ns and current.st_size == len(data)
                and (moved or current.st_ctime_ns == saved.st_ctime_ns)
                and _read_regular(path, expected=current) == data)

    try:
        check_folder()
        try:
            saved = _write_stage_file(tmp, data)
        except _SyncError as error:
            # 失敗したレポートも、自分が書いた版だけは finally で取り下げる。
            saved = error.saved
            raise
        check_dest(contents=True)
        check_folder()
        if not matches(tmp):
            raise ValueError(f"保存中に検査レポートが変更されました: {tmp}")
        if os.path.lexists(dest):
            raise ValueError(f"検査レポートの保存先が使用されています: {dest}")
        try:
            move_new(tmp, dest)
            check_dest(contents=False)
            check_folder()
            # 配布内容の再走査は増やさず、作業先を片付ける間の変更まで含める。
            folder.rmdir()
            removed = True
            check_dest(contents=True)
            if not matches(dest, moved=True):
                raise ValueError(f"保存後に検査レポートが変更されました: {dest}")
        except (OSError, ValueError):
            # 移動の直後に配布内容や規則が変わった場合、合格記録を取り下げる。
            if dest.exists() and matches(dest, moved=True):
                # 作業先が別のフォルダになったり、同名の別保存が入ったりしても使い直さない。
                from uuid import uuid4
                aside = dest.with_name(f".halo-withdraw-{uuid4().hex}")
                move_new(dest, aside)
                if matches(aside, moved=True):
                    aside.unlink()
                else:
                    move_new(aside, dest)
            raise
    finally:
        # 検査中に追加・差し替えされたファイルのある作業先は消さない。
        failure = sys.exception()
        try:
            if not removed:
                check_folder()
                if saved is not None and tmp.exists() and matches(tmp):
                    check_folder()
                    tmp.unlink()
                check_folder()
                folder.rmdir()
        except (OSError, ValueError) as exc:
            reason = f"{failure}。 " if failure else ""
            raise OSError(f"{reason}検査レポートの一時保存先を確認してください: {folder}") from exc


def _run(args):
    stage = args.copy_stage or args.stage
    checked_files = {} if args.out is not None and (stage is not None or args.require_legal) else None
    if args.out is not None:
        if args.out.exists() or args.out.is_symlink():
            raise ValueError(f"検査レポートには新しい保存名を指定してください: {args.out}")
        dest = _report_path(args.out, stage)
        anchor, parent_info = _output_parent(dest)
        original = args.stage.lstat() if args.stage is not None else None

    rules = args.manifest or DEFAULT_MANIFEST
    manifest, version = _load_manifest(rules)
    if args.out is not None:
        _check_report_name(dest, args.root, manifest)
    stage_info = None
    if args.copy_stage is not None:
        stage_info, copied = _copy_stage(args.root, args.copy_stage, manifest=manifest,
                                         include_review=args.include_review)
        report = audit_directory(
            args.copy_stage,
            mode="stage",
            _copied=copied,
            _checked_files=checked_files,
            manifest=manifest,
            require_legal=args.require_legal,
            allow_review=args.allow_review or args.include_review,
        )
        report["stage_build"] = stage_info
    elif args.stage is not None:
        report = audit_directory(
            args.stage,
            mode="stage",
            _checked_files=checked_files,
            manifest=manifest,
            require_legal=args.require_legal,
            allow_review=args.allow_review,
        )
    else:
        report = audit_directory(
            args.root,
            mode="workspace",
            manifest=manifest,
            require_legal=args.require_legal,
            _checked_files=checked_files,
        )

    _check_manifest(rules, version)
    if args.out is not None:
        def check_dest(*, contents=False):
            if stage is not None:
                expected = copied[0] if args.copy_stage is not None else original
                if not os.path.samestat(stage.lstat(), expected):
                    raise ValueError(f"レポートの保存前後に配布ステージが変更されました: {stage}")
                if contents and report["ok"]:
                    # フォルダが同じでも、検査後に中の作品や通知が保存され直すことがある。
                    changes = _stage_changes(stage, expected, checked_files)
                    if changes:
                        raise ValueError(f"レポートの保存前後に配布内容が変更されました: {changes[0]}")
            elif contents and args.require_legal and report["ok"]:
                changes = _document_changes(args.root, manifest, checked_files)
                if changes:
                    raise ValueError(f"レポート保存時に必須文書・通知または同梱物が変更されました: {changes[0]}")
            if (_report_path(args.out, stage) != dest
                    or not os.path.samestat(anchor.lstat(), parent_info)):
                raise ValueError(f"検査中にレポートの保存先が変更されました: {args.out}")
            _check_report_name(dest, args.root, manifest)
            if contents:
                _check_manifest(rules, version)

        text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        check_dest()
        dest.parent.mkdir(parents=True, exist_ok=True)
        check_dest(contents=True)
        _save_report(dest, text.replace("\n", os.linesep).encode("utf-8"), check_dest)
    return report


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
