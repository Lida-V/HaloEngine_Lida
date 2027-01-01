# Copyright (c) 2026 Lida
"""リリース版のプロジェクト保存先ポリシー（エンジン内部への新規作成防止）。

リリース版（エンジンルートに ``release.json`` または ``release_edition.json`` が存在するか ``HALO_RELEASE_MODE=1``）では、
ユーザーの新規プロジェクトをエンジン本体フォルダの外側に保存させることで、
更新・再配布・キャッシュ整理時に自作データとエンジン本体が混在しないようにする。

- 開発版（いずれの印もなし）では従来の ``projects/`` 基準の挙動を維持する。
- 環境変数:
  - ``HALO_PROJECTS_DIR``: ユーザープロジェクトの保存先フォルダを明示指定
  - ``HALO_RELEASE_MODE``: ``1/true/yes/on`` でリリース版判定を強制、``0/false/no/off`` で開発版扱い
  - ``HALO_ALLOW_INTERNAL_PROJECTS``: ``1/true/yes/on`` で内部作成ガードを一時解除（テスト・保守用）
"""
import os
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[2]
RELEASE_MARKER = "release.json"
ENV_PROJECTS_DIR = "HALO_PROJECTS_DIR"
ENV_RELEASE_MODE = "HALO_RELEASE_MODE"
ENV_ALLOW_INTERNAL = "HALO_ALLOW_INTERNAL_PROJECTS"
DEFAULT_FOLDER_NAME = "LidaHaloProjects"

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _parse_bool_env(name):
    raw = os.environ.get(name, "").strip().lower()
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    return None


def _norm(path):
    return Path(os.path.normcase(os.path.abspath(str(Path(path).expanduser()))))


def _root_path(root=None):
    return Path(root).expanduser() if root is not None else ENGINE_ROOT


def is_release_mode(root=None):
    """現在の実行環境がリリース版かどうかを返す。"""
    forced = _parse_bool_env(ENV_RELEASE_MODE)
    if forced is not None:
        return forced
    eng = _root_path(root)
    return (eng / RELEASE_MARKER).is_file() or (eng / "release_edition.json").is_file()


def is_inside_engine(path, root=None):
    """指定パスがエンジンフォルダ自身またはその配下なら True。"""
    target = _norm(path)
    base = _norm(_root_path(root))
    if target == base or target.is_relative_to(base):
        return True
    # 別の書き方（リンク経由、大文字・小文字を区別しないディスクでの表記違い）でも、同じフォルダなら内側とみなす。
    real = Path(os.path.realpath(target))
    for folder in (real, *real.parents):
        try:
            if os.path.samefile(folder, base):
                return True
        except OSError:
            continue  # まだ無いフォルダ
    return False


def allow_internal(allow_inside_engine=False):
    """エンジン内部への新規作成ガードを明示解除してよいか。"""
    return bool(allow_inside_engine) or (_parse_bool_env(ENV_ALLOW_INTERNAL) is True)


def _default_external_dir(root=None):
    home = Path.home()
    if os.name == "nt" or os.uname().sysname == "Darwin":
        docs = home / "Documents"
        candidate = (docs / DEFAULT_FOLDER_NAME) if docs.is_dir() else (home / DEFAULT_FOLDER_NAME)
    else:
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        candidate = (Path(xdg).expanduser() / DEFAULT_FOLDER_NAME) if xdg else (home / DEFAULT_FOLDER_NAME)
    if is_inside_engine(candidate, root):
        candidate = _root_path(root).resolve(strict=False).parent / DEFAULT_FOLDER_NAME
    return candidate.resolve(strict=False)


def user_projects_dir(root=None):
    """ユーザーの新規プロジェクト既定保存先フォルダを返す。"""
    explicit = os.environ.get(ENV_PROJECTS_DIR, "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve(strict=False)
    if is_release_mode(root):
        return _default_external_dir(root)
    return _root_path(root) / "projects"


def guard_new_project_path(target, *, root=None, allow_inside_engine=False):
    """新規プロジェクト作成先を検査し、リリース版でエンジン内部なら ValueError。"""
    p = Path(target).expanduser()
    resolved = p.resolve(strict=False)
    eng = _root_path(root).resolve(strict=False)
    if is_release_mode(root) and not allow_internal(allow_inside_engine) and is_inside_engine(resolved, eng):
        default_dir = _default_external_dir(eng)
        raise ValueError(
            f"リリース版ではエンジンフォルダ内部（{eng}）にプロジェクトを作成できません。"
            f"外部フォルダを指定してください（既定の保存先: {default_dir} / "
            f"環境変数 {ENV_PROJECTS_DIR} で変更可）。"
        )
    return resolved if is_release_mode(root) else p


def _is_bare_name(raw):
    if not raw or raw in (".", ".."):
        return False
    if "/" in raw or "\\" in raw:
        return False
    p = Path(raw)
    if p.is_absolute() or p.drive:
        return False
    return p.name == raw


def resolve_new_project_dir(target, *, root=None, allow_inside_engine=False):
    """新規プロジェクト作成先のパスを解決し、リリース版ではエンジン外へ誘導・検査する。"""
    raw = str(target).strip()
    if not raw:
        raise ValueError("プロジェクトの保存先フォルダを指定してください。")
    if not is_release_mode(root):
        return Path(raw)
    if _is_bare_name(raw):
        candidate = user_projects_dir(root) / raw
        return guard_new_project_path(candidate, root=root, allow_inside_engine=allow_inside_engine)
    return guard_new_project_path(Path(raw), root=root, allow_inside_engine=allow_inside_engine)


def dialog_initial_dir(root=None, *, for_new=False):
    """ファイルダイアログの初期フォルダを返す。"""
    if is_release_mode(root):
        d = user_projects_dir(root)
        if for_new:
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                return d.parent if d.parent.is_dir() else Path.home()
            return d
        if d.is_dir():
            return d
        if d.parent.is_dir():
            return d.parent
        return Path.home()
    eng = _root_path(root)
    sample_root = eng / "projects"
    return sample_root if sample_root.is_dir() else eng


def _collect_project_dirs(base):
    out = []
    if base.is_dir():
        for p in sorted(base.iterdir()):
            if p.is_dir() and (p / "project.json").is_file():
                out.append(p)
    return out


def discover_projects(root=None):
    """作品一覧を返す。リリース版では外部ユーザー作品を先に、同梱見本を後ろに並べる。"""
    eng = _root_path(root)
    bundled = eng / "projects"
    user_dir = user_projects_dir(root)
    has_explicit_env = bool(os.environ.get(ENV_PROJECTS_DIR, "").strip())

    candidates = []
    if is_release_mode(root):
        candidates.extend(_collect_project_dirs(user_dir))
        candidates.extend(_collect_project_dirs(bundled))
    else:
        if has_explicit_env and not is_inside_engine(user_dir, eng):
            candidates.extend(_collect_project_dirs(user_dir))
        candidates.extend(_collect_project_dirs(bundled))

    seen = set()
    found = []
    for p in candidates:
        key = _norm(p)
        if key in seen:
            continue
        seen.add(key)
        found.append(p)
    return found


def find_named_project(name, root=None):
    """短い作品名からフォルダを解決する（外部ユーザー作品を優先、無ければ同梱 projects/）。"""
    eng = _root_path(root)
    user_candidate = user_projects_dir(root) / name
    if (user_candidate / "project.json").is_file():
        return user_candidate
    return eng / "projects" / name


def describe(root=None):
    """診断・ゲート表示用の現在ポリシー情報。"""
    eng = _root_path(root).resolve(strict=False)
    rel = is_release_mode(root)
    return dict(
        release_mode=rel,
        engine_root=str(eng),
        user_projects_dir=str(user_projects_dir(root)),
        internal_creation_blocked=rel and not allow_internal(),
        env_projects_dir=os.environ.get(ENV_PROJECTS_DIR, "").strip() or None,
    )
