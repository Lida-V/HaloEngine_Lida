# Copyright (c) 2026 Lida
"""完全自動化しない領域をフォーマット化し、柔軟に切り替えるプロンプトテンプレート基盤。

標準ライブラリのみで動作（runtime_min 互換）。
組み込みテンプレート: assets/prompts/*.json
作品別の上書き: <project>/prompts/*.json（同名IDは作品側が優先）

CLI:
  python -m halo prompt list [--project DIR]
  python -m halo prompt show <id> [--project DIR] [--template FILE]
  python -m halo prompt render <id> [--preset P] [--vars JSON | --vars-file PATH] [--only KEY] [--emit-json KEY] [--check] [--out PATH] [--text]
  python -m halo prompt from-project <project> <id> [--preset P] [--vars JSON | --vars-file PATH] [--only KEY] [--emit-json KEY] [--check] [--out PATH] [--text]
  python -m halo prompt diff <id> <preset_a> <preset_b> [--vars JSON | --vars-file PATH] [--project DIR] [--from-project] [--template FILE] [--out PATH] [--text]
  python -m halo prompt matrix <id> [--vars JSON | --vars-file PATH] [--project DIR] [--from-project] [--template FILE] [--check] [--out PATH] [--text]
  python -m halo prompt bundle <project> --out-dir DIR [--templates ID ...] [--preset-map JSON] [--vars JSON | --vars-file PATH] [--check] [--force]
  python -m halo prompt verify-draft <template_id> <json_file> [--key OUTPUT_KEY]
  python -m halo prompt apply-draft <project> <template_id> <draft_file> [--key OUTPUT_KEY] [--dry-run] [--backup-dir DIR] [--force]
  python -m halo prompt catalog --out PATH [--project DIR]
  python -m halo prompt init <project> [ids...] [--force]
  python -m halo prompt validate [<file> | --all [--project DIR]]
"""
import argparse, copy, datetime, difflib, json, math, os, re, shutil, string, sys, tempfile
from pathlib import Path
from .core.geom import ROOT

DIR = ROOT / "assets/prompts"
DEFAULT_BUNDLE_TEMPLATES = (
    "lighting_design",
    "audio_design",
    "vfx_design",
    "film_direction",
    "sakuga_fx",
    "acting_psychology",
    "visual_review",
)
VERIFIABLE_OUTPUTS = {
    ("motion_act", "recipe_json"): "halo.ai.act.tidy",
    ("lighting_design", "lighting_draft_json"): "halo.lighting.validate",
    ("sakuga_fx", "fx_draft_json"): "halo.film.sakuga.check",
    ("audio_design", "sound_draft_json"): "halo.acoustics.load(plan=True)",
    ("acting_psychology", "intent_json"): "acting_psychology.intent_check",
    ("vfx_design", "vfx_graph_json"): "halo.vfx.compose.assemble",
    ("poly_faces", "faces_draft_json"): "halo.carry.instructions",
    ("retopo_branch", "retopo_draft_json"): "retopo_branch.spec_check",
    ("visual_review", "report_schema"): "visual_review.schema_check",
    ("motion_studio", "studio_plan_json"): "halo.motion_studio.design.check",
    ("creature_rig", "creature_spec_json"): "halo.creature.spec.read",
    ("game_display", "display_draft_json"): "halo.graphics.Display",
}
APPLY_TARGETS = {
    "lighting_design": "lighting.json",
    "audio_design": "sound.json",
    "poly_faces": "faces.json",
    "game_display": "display.json",
    "motion_studio": "motion_studio_plan.json",
}
ALLOWED_TYPES = ("str", "int", "float", "bool", "list", "dict")
TOP_KEYS = frozenset((
    "schema", "id", "title", "category", "why_not_full_auto",
    "cost_tradeoff", "tool_bridge", "variables", "presets", "outputs",
))
VAR_KEYS = frozenset((
    "type", "required", "default", "description",
    "choices", "min", "max", "color_map", "ascii", "hex_color",
))
PRESET_KEYS = frozenset(("label", "defaults", "overrides"))
COST_KEYS = frozenset(("enables", "reduces", "increases"))
ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
_FMT = string.Formatter()
_TPL_CACHE_LIMIT = 256
# (解決済みパス, mtime_ns, size) → 検証済みテンプレート辞書（返却時は deepcopy でミューテーション耐性確保）
_TPL_CACHE = {}


def clear_template_cache():
    """検証済みテンプレートキャッシュを空にする。"""
    _TPL_CACHE.clear()


class PromptError(ValueError):
    """プロンプトテンプレート・入力変数の検証エラー"""


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _check_value(name, val, spec, where):
    vt = spec["type"]
    if vt == "str":
        if not isinstance(val, str):
            raise PromptError(f"{where}.{name}: 文字列(str)が必要です（現在 {type(val).__name__}）")
        if spec.get("ascii") and not val.isascii():
            raise PromptError(f"{where}.{name}: ASCII英語のみで指定してください")
        if spec.get("hex_color") and not HEX_COLOR.fullmatch(val):
            raise PromptError(f"{where}.{name}: #RRGGBB 形式で指定してください（現在 {val!r}）")
    elif vt == "int":
        if not (isinstance(val, int) and not isinstance(val, bool)):
            raise PromptError(f"{where}.{name}: 整数(int)が必要です（現在 {type(val).__name__}）")
        if "min" in spec and val < spec["min"]:
            raise PromptError(f"{where}.{name}: {spec['min']} 以上で指定してください（現在 {val}）")
        if "max" in spec and val > spec["max"]:
            raise PromptError(f"{where}.{name}: {spec['max']} 以下で指定してください（現在 {val}）")
    elif vt == "float":
        if not _is_num(val):
            raise PromptError(f"{where}.{name}: 有限数値(float)が必要です（現在 {type(val).__name__}）")
        fv = float(val)
        if "min" in spec and fv < spec["min"]:
            raise PromptError(f"{where}.{name}: {spec['min']} 以上で指定してください（現在 {val}）")
        if "max" in spec and fv > spec["max"]:
            raise PromptError(f"{where}.{name}: {spec['max']} 以下で指定してください（現在 {val}）")
    elif vt == "bool":
        if not isinstance(val, bool):
            raise PromptError(f"{where}.{name}: 真偽値(bool)が必要です（現在 {type(val).__name__}）")
    elif vt == "list":
        if not isinstance(val, list):
            raise PromptError(f"{where}.{name}: 配列(list)が必要です（現在 {type(val).__name__}）")
    elif vt == "dict":
        if not isinstance(val, dict):
            raise PromptError(f"{where}.{name}: 辞書(dict)が必要です（現在 {type(val).__name__}）")
        if spec.get("color_map"):
            if not val:
                raise PromptError(f"{where}.{name}: 1件以上の 部品名: #RRGGBB を指定してください")
            for k, c in val.items():
                if not isinstance(k, str) or not k.strip():
                    raise PromptError(f"{where}.{name}: 部品名は空でない文字列が必要です")
                if not isinstance(c, str) or not HEX_COLOR.fullmatch(c):
                    raise PromptError(f"{where}.{name}.{k}: #RRGGBB 形式で指定してください（現在 {c!r}）")
    if "choices" in spec and val not in spec["choices"]:
        raise PromptError(f"{where}.{name}: {', '.join(map(str, spec['choices']))} のいずれかで指定してください（現在 {val!r}）")


def _allowed_fields(variables):
    fields = set()
    for k, spec in variables.items():
        fields.add(k)
        fields.add(f"{k}_json")
        vt = spec["type"]
        if vt == "dict":
            fields.add(f"{k}_legend")
        elif vt == "list":
            fields.add(f"{k}_bullets")
            fields.add(f"{k}_csv")
        elif vt == "str":
            fields.add(f"{k}_lead")
    return fields


def _check_format_str(text, allowed, where):
    if not isinstance(text, str) or not text.strip():
        raise PromptError(f"{where}: 空でないテンプレート文字列が必要です")
    try:
        parsed = list(_FMT.parse(text))
    except ValueError as e:
        raise PromptError(f"{where}: 書式文字列が不正です（{e}）") from e
    for _, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if conversion is not None or format_spec:
            raise PromptError(f"{where}: 変換指定や書式指定子付き {{{field_name}}} は使えません")
        if field_name not in allowed:
            raise PromptError(f"{where}: 未定義のプレースホルダ {{{field_name}}} を参照しています（使用可: {', '.join(sorted(allowed))}）")


def validate_template(raw, where="template"):
    """テンプレート辞書を厳密検証して返す。不正時は PromptError。"""
    if not isinstance(raw, dict):
        raise PromptError(f"{where}: JSONオブジェクトである必要があります")
    extra = set(raw) - TOP_KEYS
    if extra:
        raise PromptError(f"{where}: 未知のキーがあります: {', '.join(sorted(extra))}")
    missing = TOP_KEYS - set(raw)
    if missing:
        raise PromptError(f"{where}: 必須キーが不足しています: {', '.join(sorted(missing))}")
    if raw["schema"] != 1 or isinstance(raw["schema"], bool):
        raise PromptError(f"{where}.schema: 1 である必要があります（現在 {raw['schema']!r}）")
    if not isinstance(raw["id"], str) or not ID_RE.fullmatch(raw["id"]):
        raise PromptError(f"{where}.id: 英小文字始まり・英小文字/数字/_（2〜64文字）で指定してください")
    for k in ("title", "category", "why_not_full_auto"):
        if not isinstance(raw[k], str) or not raw[k].strip():
            raise PromptError(f"{where}.{k}: 空でない文字列が必要です")
    ct = raw["cost_tradeoff"]
    if not isinstance(ct, dict) or set(ct) != COST_KEYS or not all(isinstance(ct[k], str) and ct[k].strip() for k in COST_KEYS):
        raise PromptError(f"{where}.cost_tradeoff: enables / reduces / increases の非空文字列が必須です")
    if not isinstance(raw["tool_bridge"], dict):
        raise PromptError(f"{where}.tool_bridge: 辞書(dict)である必要があります")
    variables = raw["variables"]
    if not isinstance(variables, dict) or not variables:
        raise PromptError(f"{where}.variables: 1件以上の変数定義が必要です")
    for vn, spec in variables.items():
        vw = f"{where}.variables.{vn}"
        if not isinstance(vn, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", vn):
            raise PromptError(f"{vw}: 変数名は英小文字/数字/_（先頭英小文字）で指定してください")
        if not isinstance(spec, dict):
            raise PromptError(f"{vw}: 変数定義は辞書である必要があります")
        v_extra = set(spec) - VAR_KEYS
        if v_extra:
            raise PromptError(f"{vw}: 未知のキーがあります: {', '.join(sorted(v_extra))}")
        if spec.get("type") not in ALLOWED_TYPES:
            raise PromptError(f"{vw}.type: {', '.join(ALLOWED_TYPES)} のいずれかが必要です")
        if not isinstance(spec.get("required"), bool):
            raise PromptError(f"{vw}.required: 真偽値(bool)が必要です")
        if not isinstance(spec.get("description"), str) or not spec["description"].strip():
            raise PromptError(f"{vw}.description: 空でない説明文が必要です")
        if "choices" in spec and (not isinstance(spec["choices"], list) or not spec["choices"]):
            raise PromptError(f"{vw}.choices: 1件以上の配列が必要です")
        if "min" in spec and not _is_num(spec["min"]):
            raise PromptError(f"{vw}.min: 有限数値が必要です")
        if "max" in spec and not _is_num(spec["max"]):
            raise PromptError(f"{vw}.max: 有限数値が必要です")
        if "min" in spec and "max" in spec and float(spec["min"]) > float(spec["max"]):
            raise PromptError(f"{vw}: min が max を超えています")
        if "color_map" in spec and not isinstance(spec["color_map"], bool):
            raise PromptError(f"{vw}.color_map: 真偽値(bool)が必要です")
        if "ascii" in spec and not isinstance(spec["ascii"], bool):
            raise PromptError(f"{vw}.ascii: 真偽値(bool)が必要です")
        if "hex_color" in spec and not isinstance(spec["hex_color"], bool):
            raise PromptError(f"{vw}.hex_color: 真偽値(bool)が必要です")
        if "default" in spec:
            _check_value(vn, spec["default"], spec, f"{where}.variables")
    outputs = raw["outputs"]
    if not isinstance(outputs, dict) or not outputs:
        raise PromptError(f"{where}.outputs: 1件以上の出力テンプレートが必要です")
    allowed = _allowed_fields(variables)
    for ok_key, text in outputs.items():
        _check_format_str(text, allowed, f"{where}.outputs.{ok_key}")
    presets = raw["presets"]
    if not isinstance(presets, dict) or not presets:
        raise PromptError(f"{where}.presets: 1件以上のプリセットが必要です")
    for pn, pspec in presets.items():
        pw = f"{where}.presets.{pn}"
        if not isinstance(pspec, dict):
            raise PromptError(f"{pw}: プリセット定義は辞書である必要があります")
        p_extra = set(pspec) - PRESET_KEYS
        if p_extra:
            raise PromptError(f"{pw}: 未知のキーがあります: {', '.join(sorted(p_extra))}")
        if not isinstance(pspec.get("label"), str) or not pspec["label"].strip():
            raise PromptError(f"{pw}.label: 空でない文字列が必要です")
        defaults = pspec.get("defaults", {})
        if not isinstance(defaults, dict):
            raise PromptError(f"{pw}.defaults: 辞書である必要があります")
        for dk, dv in defaults.items():
            if dk not in variables:
                raise PromptError(f"{pw}.defaults: 未定義の変数 {dk} です（使用可: {', '.join(sorted(variables))}）")
            _check_value(dk, dv, variables[dk], f"{pw}.defaults")
        overrides = pspec.get("overrides", {})
        if not isinstance(overrides, dict):
            raise PromptError(f"{pw}.overrides: 辞書である必要があります")
        for ok_key, otext in overrides.items():
            if ok_key not in outputs:
                raise PromptError(f"{pw}.overrides: 未定義の出力キー {ok_key} です（使用可: {', '.join(sorted(outputs))}）")
            _check_format_str(otext, allowed, f"{pw}.overrides.{ok_key}")
    return raw


def _read_json(path):
    p = Path(path)
    if not p.is_file():
        raise PromptError(f"ファイルが見つかりません: {p}")
    try:
        return json.loads(p.read_text("utf8"))
    except json.JSONDecodeError as e:
        raise PromptError(f"JSONの形式が不正です（{p}）: {e}") from e


def _load_validated_template(path):
    p = Path(path).resolve()
    if not p.is_file():
        raise PromptError(f"ファイルが見つかりません: {p}")
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    cached = _TPL_CACHE.get(key)
    if cached is not None:
        return copy.deepcopy(cached)
    raw = validate_template(_read_json(p), where=str(p))
    _TPL_CACHE[key] = copy.deepcopy(raw)
    while len(_TPL_CACHE) > _TPL_CACHE_LIMIT:
        _TPL_CACHE.pop(next(iter(_TPL_CACHE)))
    return raw


def _scan_dir(folder, source):
    out = {}
    if not folder.is_dir():
        return out
    for p in sorted(folder.glob("*.json")):
        raw = _load_validated_template(p)
        out[raw["id"]] = (raw, source, p)
    return out


def list_templates(project=None):
    """組み込み（＋指定時は作品別上書き）テンプレートの一覧を返す。"""
    found = _scan_dir(DIR, "builtin")
    if project is not None:
        proj_dir = Path(project).resolve()
        if proj_dir.is_file():
            proj_dir = proj_dir.parent
        found.update(_scan_dir(proj_dir / "prompts", "project"))
    items = []
    for tid in sorted(found):
        raw, source, path = found[tid]
        items.append(dict(
            id=tid,
            title=raw["title"],
            category=raw["category"],
            source=source,
            path=str(path),
            presets=list(raw["presets"].keys()),
            outputs=list(raw["outputs"].keys()),
            required_vars=[k for k, v in raw["variables"].items() if v["required"]],
            why_not_full_auto=raw["why_not_full_auto"],
            cost_tradeoff=raw["cost_tradeoff"],
        ))
    return items


def load_template(template_id=None, *, project=None, file=None):
    """テンプレートを読み込み検証して (辞書, source, Path) を返す。"""
    if file is not None:
        p = Path(file).resolve()
        raw = _load_validated_template(p)
        if template_id is not None and raw["id"] != template_id:
            raise PromptError(f"テンプレートID不一致: 指定={template_id}, ファイル内={raw['id']}")
        return raw, "file", p
    if not template_id:
        raise PromptError("テンプレートIDまたは --template が必要です")
    candidates = []
    if project is not None:
        proj_dir = Path(project).resolve()
        if proj_dir.is_file():
            proj_dir = proj_dir.parent
        candidates.append((proj_dir / "prompts" / f"{template_id}.json", "project"))
    candidates.append((DIR / f"{template_id}.json", "builtin"))
    for p, src in candidates:
        if p.is_file():
            return _load_validated_template(p), src, p
    avail = [x["id"] for x in list_templates(project)]
    raise PromptError(f"テンプレート '{template_id}' が見つかりません（使用可: {', '.join(avail)}）")


def _build_context(resolved, variables):
    ctx = {}
    for k, v in resolved.items():
        vt = variables[k]["type"]
        ctx[f"{k}_json"] = json.dumps(v, ensure_ascii=False)
        if vt == "dict":
            ctx[k] = ctx[f"{k}_json"]
            ctx[f"{k}_legend"] = "; ".join(f"{pk} = {pv}" for pk, pv in v.items())
        elif vt == "list":
            ctx[k] = ", ".join(str(x) for x in v)
            ctx[f"{k}_bullets"] = "\n".join(f"- {x}" for x in v) if v else "- （なし）"
            ctx[f"{k}_csv"] = ", ".join(str(x) for x in v) if v else "（なし）"
        elif vt == "str":
            ctx[k] = v
            ctx[f"{k}_lead"] = f" {v.strip()}" if v.strip() else ""
        else:
            ctx[k] = str(v)
    return ctx


def _render_loaded(tpl, source, path, preset=None, vars=None, *, only=None):
    presets = tpl["presets"]
    preset_name = next(iter(presets)) if preset is None else preset
    if preset_name not in presets:
        raise PromptError(f"プリセット '{preset_name}' が見つかりません（使用可: {', '.join(presets)}）")
    pspec = presets[preset_name]
    user_vars = {} if vars is None else vars
    if not isinstance(user_vars, dict):
        raise PromptError("vars は JSON オブジェクト(dict)で指定してください")
    variables = tpl["variables"]
    unknown = set(user_vars) - set(variables)
    if unknown:
        raise PromptError(f"未知の変数があります: {', '.join(sorted(unknown))}（使用可: {', '.join(sorted(variables))}）")
    resolved = {}
    p_defaults = pspec.get("defaults", {})
    for vn, spec in variables.items():
        if vn in user_vars:
            val = user_vars[vn]
        elif vn in p_defaults:
            val = p_defaults[vn]
        elif "default" in spec:
            val = spec["default"]
        elif spec["required"]:
            raise PromptError(f"必須変数 '{vn}' が不足しています（説明: {spec['description']}）")
        else:
            val = "" if spec["type"] == "str" else ([] if spec["type"] == "list" else ({} if spec["type"] == "dict" else None))
        _check_value(vn, val, spec, f"{tpl['id']}.vars")
        resolved[vn] = val
    outputs_tpl = {**tpl["outputs"], **pspec.get("overrides", {})}
    if only is not None:
        if only not in outputs_tpl:
            raise PromptError(f"出力キー '{only}' は存在しません（使用可: {', '.join(outputs_tpl)}）")
        outputs_tpl = {only: outputs_tpl[only]}
    ctx = _build_context(resolved, variables)
    rendered = {ok_key: text.format_map(ctx) for ok_key, text in outputs_tpl.items()}
    return dict(
        template_id=tpl["id"],
        title=tpl["title"],
        category=tpl["category"],
        preset=preset_name,
        preset_label=pspec["label"],
        source=source,
        template_path=str(path),
        tool_bridge=tpl["tool_bridge"],
        why_not_full_auto=tpl["why_not_full_auto"],
        cost_tradeoff=tpl["cost_tradeoff"],
        variables=resolved,
        outputs=rendered,
    )


def render(template_id, preset=None, vars=None, *, project=None, file=None, only=None):
    """指定テンプレート・プリセット・変数からプロンプトを生成する。"""
    tpl, source, path = load_template(template_id, project=project, file=file)
    return _render_loaded(tpl, source, path, preset=preset, vars=vars, only=only)


def _format_text(res):
    lines = [f"# {res['title']} [{res['template_id']} / {res['preset']}: {res['preset_label']}]"]
    for k, v in res["outputs"].items():
        lines.append(f"\n## {k}\n{v}")
    return "\n".join(lines) + "\n"


def _dummy_required(tpl_raw):
    out = {}
    for k, spec in tpl_raw["variables"].items():
        if not spec["required"]:
            continue
        vt = spec["type"]
        if spec.get("color_map"):
            out[k] = {"part_a": "#ff0000", "part_b": "#00ff00"}
        elif "choices" in spec:
            out[k] = spec["choices"][0]
        elif vt == "str":
            if spec.get("hex_color"):
                out[k] = "#ffffff"
            elif spec.get("ascii"):
                out[k] = "sample"
            else:
                out[k] = "テスト対象"
        elif vt == "int":
            out[k] = int(spec.get("min", 1))
        elif vt == "float":
            out[k] = float(spec.get("min", 1.0))
        elif vt == "bool":
            out[k] = True
        elif vt == "list":
            out[k] = ["a", "b"]
        elif vt == "dict":
            out[k] = {"k": "v"}
    return out


def validate_all(project=None):
    """組み込み（＋指定時は作品別上書き）テンプレートを全件・全プリセット展開込みで検証する。"""
    found = _scan_dir(DIR, "builtin")
    if project is not None:
        proj_dir = Path(project).resolve()
        if proj_dir.is_file():
            proj_dir = proj_dir.parent
        found.update(_scan_dir(proj_dir / "prompts", "project"))
    checked = []
    for tid in sorted(found):
        tpl, source, path = found[tid]
        req = _dummy_required(tpl)
        for p_name in tpl["presets"]:
            _render_loaded(tpl, source, path, preset=p_name, vars=req)
        checked.append(dict(
            id=tid,
            source=source,
            path=str(path),
            presets=list(tpl["presets"]),
            outputs=list(tpl["outputs"]),
        ))
    return dict(valid=True, count=len(checked), templates=checked)


def init_project(project, ids=None, *, force=False):
    """作品フォルダに <project>/prompts/<id>.json の雛形を非破壊で配置する。"""
    proj_dir = Path(project).resolve()
    if proj_dir.exists() and proj_dir.is_file():
        raise PromptError(f"作品パスがファイルです（フォルダを指定してください）: {proj_dir}")
    builtins = _scan_dir(DIR, "builtin")
    if ids:
        target_ids = []
        seen = set()
        for tid in ids:
            if tid not in builtins:
                raise PromptError(f"未知のテンプレートID '{tid}' です（使用可: {', '.join(sorted(builtins))}）")
            if tid not in seen:
                target_ids.append(tid)
                seen.add(tid)
    else:
        target_ids = sorted(builtins)
    dest_dir = proj_dir / "prompts"
    conflicts = [tid for tid in target_ids if (dest_dir / f"{tid}.json").exists()]
    if conflicts and not force:
        raise PromptError(f"既存テンプレートがあります（上書きする場合は --force）: {', '.join(conflicts)}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    created, overwritten = [], []
    for tid in target_ids:
        raw = builtins[tid][0]
        dst = dest_dir / f"{tid}.json"
        existed = dst.exists()
        dst.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", "utf8")
        if existed:
            overwritten.append(tid)
        else:
            created.append(tid)
    return dict(
        project=str(proj_dir),
        prompts_dir=str(dest_dir),
        created=created,
        overwritten=overwritten,
    )


def _read_optional_project_files(proj_dir):
    if proj_dir.is_file():
        proj_dir = proj_dir.parent
    proj_json = proj_dir / "project.json"
    if not proj_json.is_file():
        raise PromptError(f"作品ファイルが見つかりません: {proj_json}")
    files_read = [str(proj_json)]
    proj = _read_json(proj_json)
    if not isinstance(proj, dict):
        raise PromptError(f"project.json は JSON オブジェクトである必要があります: {proj_json}")
    lighting = None
    lighting_json = proj_dir / "lighting.json"
    if lighting_json.is_file():
        lighting = _read_json(lighting_json)
        if not isinstance(lighting, dict):
            raise PromptError(f"lighting.json は JSON オブジェクトである必要があります: {lighting_json}")
        files_read.append(str(lighting_json))
    sound = None
    sound_json = proj_dir / "sound.json"
    if sound_json.is_file():
        sound = _read_json(sound_json)
        if not isinstance(sound, dict):
            raise PromptError(f"sound.json は JSON オブジェクトである必要があります: {sound_json}")
        files_read.append(str(sound_json))
    return proj_dir, proj, lighting, sound, files_read


def _build_project_candidates(proj_dir, proj, lighting, sound=None):
    name = proj.get("name") or proj_dir.name
    if not isinstance(name, str) or not name.strip():
        name = proj_dir.name
    movie = proj.get("movie") if isinstance(proj.get("movie"), dict) else {}
    shots = [s for s in (movie.get("shots") or []) if isinstance(s, dict)]
    stills = [s for s in (proj.get("stills") or []) if isinstance(s, dict)]
    cut_names = [s["name"] for s in shots if isinstance(s.get("name"), str) and s["name"].strip()]
    first_cut = cut_names[0] if cut_names else (
        stills[0]["name"] if stills and isinstance(stills[0].get("name"), str) and stills[0]["name"].strip() else "key"
    )
    look = proj.get("look") if isinstance(proj.get("look"), dict) else {}
    style = "real" if look.get("preset") == "real" else "toon"
    world = proj.get("world") if isinstance(proj.get("world"), dict) else {}
    items = [it for it in (world.get("items") or []) if isinstance(it, dict)]
    place_names = [
        str(it.get("name") or it.get("type")).strip()
        for it in items
        if (it.get("name") or it.get("type"))
    ]
    scene_summary = " / ".join(place_names) if place_names else ""
    subject = f"{name} ({', '.join(place_names)})" if place_names else name
    cands = {
        "target_name": name,
        "project_name": name,
        "cut_name": first_cut,
        "target_cut": first_cut,
        "style": style,
        "cut_count": len(shots) if shots else len(stills),
        "cuts": cut_names,
        "subject": subject,
    }
    if scene_summary:
        cands["scene_summary"] = scene_summary
        cands["environment"] = scene_summary
    fps = movie.get("fps")
    if isinstance(fps, int) and not isinstance(fps, bool):
        cands["fps"] = fps
    dur_vals = [float(s["seconds"]) for s in shots if _is_num(s.get("seconds"))]
    if dur_vals:
        cands["duration_s"] = round(sum(dur_vals), 2)
    if lighting:
        lights = lighting.get("lights") if isinstance(lighting.get("lights"), list) else []
        sun = next((l for l in lights if isinstance(l, dict) and l.get("id") == "sun"), None)
        if sun:
            for src_k, dst_k in (
                ("yaw", "sun_yaw"),
                ("pitch", "sun_pitch"),
                ("intensity", "sun_intensity"),
                ("temperature", "sun_temperature"),
            ):
                if src_k in sun:
                    cands[dst_k] = sun[src_k]
        bloom = lighting.get("bloom") if isinstance(lighting.get("bloom"), dict) else {}
        for src_k, dst_k in (
            ("threshold", "bloom_threshold"),
            ("intensity", "bloom_intensity"),
            ("source", "bloom_source"),
        ):
            if src_k in bloom:
                cands[dst_k] = bloom[src_k]
    if sound:
        mix = sound.get("mix") if isinstance(sound.get("mix"), dict) else {}
        for k in ("master", "physics", "actor", "environment", "effects"):
            if k in mix:
                cands[f"mix_{k}"] = mix[k]
        space = sound.get("space") if isinstance(sound.get("space"), dict) else {}
        for k in ("room", "decay", "wet", "hrtf", "paths", "bounces"):
            if k in space:
                cands[k] = space[k]
        for k in ("water_detail", "bubble_energy", "weak_hits"):
            if k in sound:
                cands[k] = sound[k]
    return cands


def _extract_from_cands(tpl, cands):
    extracted = {}
    for vn, spec in tpl["variables"].items():
        if vn == "cuts" and spec["type"] == "int" and "cut_count" in cands:
            val = cands["cut_count"]
        elif vn not in cands:
            continue
        else:
            val = cands[vn]
        try:
            _check_value(vn, val, spec, f"{tpl['id']}.project")
        except PromptError:
            continue
        extracted[vn] = val
    return extracted


def extract_project_vars(project, template_id=None, *, file=None):
    """作品フォルダの project.json（および任意の lighting.json / sound.json）から読取専用で事実変数を抽出する。"""
    proj_dir, proj, lighting, sound, files_read = _read_optional_project_files(Path(project).resolve())
    tpl, _source, _path = load_template(template_id, project=proj_dir, file=file)
    cands = _build_project_candidates(proj_dir, proj, lighting, sound)
    return _extract_from_cands(tpl, cands), proj_dir, files_read


def render_from_project(project, template_id, preset=None, vars=None, *, file=None, only=None):
    """作品設定から事実変数を自動抽出し、明示 vars を優先上書きしてプロンプトを生成する。"""
    if vars is not None and not isinstance(vars, dict):
        raise PromptError("vars は JSON オブジェクト(dict)で指定してください")
    extracted, proj_dir, files_read = extract_project_vars(project, template_id, file=file)
    merged = {**extracted, **(vars or {})}
    res = render(template_id, preset=preset, vars=merged, project=proj_dir, file=file, only=only)
    res["project_dir"] = str(proj_dir)
    res["project_files_read"] = files_read
    res["extracted_vars"] = extracted
    return res


def diff_presets(template_id, preset_a, preset_b, vars=None, *, project=None, file=None, use_project_vars=False):
    """同一テンプレートの2プリセット間の変数差分と出力差分を unified diff で返す。"""
    if use_project_vars:
        if project is None:
            raise PromptError("--from-project を使うには --project が必要です")
        ra = render_from_project(project, template_id, preset=preset_a, vars=vars, file=file)
        rb = render_from_project(project, template_id, preset=preset_b, vars=vars, file=file)
    else:
        ra = render(template_id, preset=preset_a, vars=vars, project=project, file=file)
        rb = render(template_id, preset=preset_b, vars=vars, project=project, file=file)
    var_diff = {}
    unchanged_vars = []
    for k in sorted(set(ra["variables"]) | set(rb["variables"])):
        va = ra["variables"].get(k)
        vb = rb["variables"].get(k)
        if va != vb:
            var_diff[k] = {"a": va, "b": vb}
        else:
            unchanged_vars.append(k)
    output_diffs = {}
    unchanged_outputs = []
    for ok_key in sorted(set(ra["outputs"]) | set(rb["outputs"])):
        ta = ra["outputs"].get(ok_key, "")
        tb = rb["outputs"].get(ok_key, "")
        if ta == tb:
            unchanged_outputs.append(ok_key)
            continue
        lines = list(difflib.unified_diff(
            ta.splitlines(),
            tb.splitlines(),
            fromfile=f"{ok_key}@{preset_a}",
            tofile=f"{ok_key}@{preset_b}",
            lineterm="",
        ))
        output_diffs[ok_key] = "\n".join(lines)
    return dict(
        template_id=ra["template_id"],
        title=ra["title"],
        preset_a=preset_a,
        preset_b=preset_b,
        preset_a_label=ra["preset_label"],
        preset_b_label=rb["preset_label"],
        source=ra["source"],
        var_diff=var_diff,
        unchanged_vars=unchanged_vars,
        output_diffs=output_diffs,
        unchanged_outputs=unchanged_outputs,
    )


def _format_diff_text(d):
    lines = [
        f"# プリセット差分 [{d['template_id']}] {d['preset_a']} ({d['preset_a_label']}) -> {d['preset_b']} ({d['preset_b_label']})"
    ]
    lines.append("\n## 変数差分")
    if d["var_diff"]:
        for k, pair in d["var_diff"].items():
            lines.append(f"- {k}: {json.dumps(pair['a'], ensure_ascii=False)} -> {json.dumps(pair['b'], ensure_ascii=False)}")
    else:
        lines.append("- （差なし）")
    lines.append(f"- 固定変数: {', '.join(d['unchanged_vars']) if d['unchanged_vars'] else '（なし）'}")
    lines.append("\n## 出力差分")
    if d["output_diffs"]:
        for k, udiff in d["output_diffs"].items():
            lines.append(f"\n### {k}\n{udiff}")
    else:
        lines.append("- （差なし）")
    return "\n".join(lines) + "\n"


def _verify_intent_payload(payload):
    if not isinstance(payload, dict):
        raise PromptError("intent_json: JSONオブジェクトが必要です")
    need = ("狙い", "強さ", "合図秒", "反応秒", "注目先", "先読み秒", "決めで瞬きを抑える", "相手")
    missing = [k for k in need if k not in payload]
    if missing:
        raise PromptError(f"intent_json: 必須キーが不足しています: {', '.join(missing)}")
    if payload["狙い"] not in ("ためらう", "確かめる", "決めて動く"):
        raise PromptError(f"intent_json.狙い: 不正な値です ({payload['狙い']!r})")
    if not (_is_num(payload["強さ"]) and 0.0 <= float(payload["強さ"]) <= 1.0):
        raise PromptError("intent_json.強さ: 0〜1 の数値が必要です")
    if not (_is_num(payload["合図秒"]) and 0.0 <= float(payload["合図秒"]) <= 30.0):
        raise PromptError("intent_json.合図秒: 0〜30 の数値が必要です")
    if not (_is_num(payload["反応秒"]) and 0.0 <= float(payload["反応秒"]) <= 5.0):
        raise PromptError("intent_json.反応秒: 0〜5 の数値が必要です")
    if payload["注目先"] not in ("手元", "置き先"):
        raise PromptError(f"intent_json.注目先: 不正な値です ({payload['注目先']!r})")
    if not (_is_num(payload["先読み秒"]) and 0.09 <= float(payload["先読み秒"]) <= 3.0):
        raise PromptError("intent_json.先読み秒: 0.09〜3.0 の数値が必要です")
    if type(payload["決めで瞬きを抑える"]) is not bool:
        raise PromptError("intent_json.決めで瞬きを抑える: 真偽値(bool)が必要です")
    partner = payload["相手"]
    if not isinstance(partner, dict):
        raise PromptError("intent_json.相手: JSONオブジェクトが必要です")
    pos = partner.get("位置m")
    if not isinstance(pos, list) or len(pos) != 3 or not all(_is_num(x) for x in pos):
        raise PromptError("intent_json.相手.位置m: 有限数値3要素の配列が必要です")
    st, ed = partner.get("開始秒"), partner.get("終了秒")
    if not (_is_num(st) and _is_num(ed)) or (float(ed) - float(st)) < 11 / 24:
        raise PromptError("intent_json.相手: 終了秒 - 開始秒 は 24fps で 11 コマ（約0.458秒）以上必要です")


def _verify_retopo_payload(payload):
    if not isinstance(payload, dict):
        raise PromptError("retopo_draft_json: JSONオブジェクトが必要です")
    src = payload.get("source")
    if not isinstance(src, str) or not src.strip():
        raise PromptError("retopo_draft_json.source: 空でない文字列が必要です")
    tubes = payload.get("tubes")
    if not isinstance(tubes, list) or not tubes:
        raise PromptError("retopo_draft_json.tubes: 1件以上の配列が必要です")
    tube_names = set()
    for i, t in enumerate(tubes):
        if not isinstance(t, dict):
            raise PromptError(f"retopo_draft_json.tubes[{i}]: オブジェクトが必要です")
        name = t.get("name")
        if not isinstance(name, str) or not name.strip() or name in tube_names:
            raise PromptError(f"retopo_draft_json.tubes[{i}].name: 一意な非空文字列が必要です")
        tube_names.add(name)
        rings = t.get("rings")
        if not isinstance(rings, list) or len(rings) < 2:
            raise PromptError(f"retopo_draft_json.tubes[{i}].rings: 2件以上の輪が必要です")
        n = t.get("n")
        if type(n) is not int or n < 4:
            raise PromptError(f"retopo_draft_json.tubes[{i}].n: 4以上の整数が必要です")
        if t.get("cap") and n % 2 != 0:
            raise PromptError(f"retopo_draft_json.tubes[{i}].n: cap 使用時は偶数が必要です")
        look = t.get("look", "外")
        if look not in ("外", "内"):
            raise PromptError(f"retopo_draft_json.tubes[{i}].look: 外 または 内 を指定してください")
    branches = payload.get("branches", [])
    if not isinstance(branches, list):
        raise PromptError("retopo_draft_json.branches: 配列が必要です")
    for i, b in enumerate(branches):
        if not isinstance(b, dict):
            raise PromptError(f"retopo_draft_json.branches[{i}]: オブジェクトが必要です")
        frm = b.get("from")
        to = b.get("to")
        if frm not in tube_names:
            raise PromptError(f"retopo_draft_json.branches[{i}].from: 未定義の筒名 {frm!r}")
        if not isinstance(to, list) or len(to) < 2 or any(x not in tube_names for x in to):
            raise PromptError(f"retopo_draft_json.branches[{i}].to: tubes 内の筒名を2件以上指定してください")


def _verify_visual_review_schema(payload):
    if not isinstance(payload, dict):
        raise PromptError("report_schema: JSONオブジェクトが必要です")
    tgt = payload.get("target")
    if not isinstance(tgt, str) or not tgt.strip():
        raise PromptError("report_schema.target: 空でない文字列が必要です")
    views = payload.get("checked_views")
    if not isinstance(views, list) or not views:
        raise PromptError("report_schema.checked_views: 1件以上の配列が必要です")


def _resolve_verifiable_key(template_id, output_key=None):
    cands = [ok for (tid, ok) in VERIFIABLE_OUTPUTS if tid == template_id]
    if output_key is not None:
        if (template_id, output_key) not in VERIFIABLE_OUTPUTS:
            raise PromptError(
                f"検証対象外の出力キーです: {template_id}.{output_key}"
                + (f"（対応キー: {', '.join(cands)}）" if cands else "（このテンプレートには検証器未登録）")
            )
        return output_key
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise PromptError(f"テンプレート '{template_id}' に対応する実エンジン検証器は未登録です")
    raise PromptError(f"--key を指定してください（対応キー: {', '.join(cands)}）")


def verify_draft(template_id, output_key, payload):
    """出力JSONドラフトを実エンジン検証器（遅延インポート）で検査する。"""
    key = _resolve_verifiable_key(template_id, output_key)
    validator = VERIFIABLE_OUTPUTS[(template_id, key)]
    pair = (template_id, key)
    try:
        if pair == ("motion_act", "recipe_json"):
            from .ai import act
            act.tidy(payload)
        elif pair == ("lighting_design", "lighting_draft_json"):
            from . import lighting
            lighting.validate(payload)
        elif pair == ("sakuga_fx", "fx_draft_json"):
            from .film import sakuga
            if sakuga.check(payload) is not True:
                raise PromptError("sakuga.check が True を返しませんでした（作画種別または項目を確認）")
        elif pair == ("audio_design", "sound_draft_json"):
            from . import acoustics
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "sound.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")
                acoustics.load(td, plan=True)
        elif pair == ("acting_psychology", "intent_json"):
            _verify_intent_payload(payload)
        elif pair == ("vfx_design", "vfx_graph_json"):
            from .vfx import compose
            compose.assemble(payload)
        elif pair == ("poly_faces", "faces_draft_json"):
            from . import carry
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "faces.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")
                carry.instructions(td)
        elif pair == ("retopo_branch", "retopo_draft_json"):
            _verify_retopo_payload(payload)
        elif pair == ("visual_review", "report_schema"):
            _verify_visual_review_schema(payload)
        elif pair == ("motion_studio", "studio_plan_json"):
            from .motion_studio import design
            design.check(ROOT / "projects/sample", payload)
        elif pair == ("creature_rig", "creature_spec_json"):
            from .creature import spec
            with tempfile.TemporaryDirectory() as td:
                cp = Path(td) / "creature.json"
                cp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")
                spec.read(cp)
        elif pair == ("game_display", "display_draft_json"):
            from .graphics import Display
            Display(**payload)
    except PromptError:
        raise
    except Exception as e:
        raise PromptError(f"{template_id}.{key} の実エンジン検証に失敗しました（{validator}）: {e}") from e
    return dict(verified=True, template_id=template_id, output_key=key, validator=validator)


def verify_rendered_outputs(res, only_key=None):
    """render 結果辞書に含まれる検証対象キーのみ実エンジン検証器で検査する。"""
    tid = res["template_id"]
    checks = {}
    keys = [only_key] if only_key is not None else list(res["outputs"])
    for ok_key in keys:
        if (tid, ok_key) not in VERIFIABLE_OUTPUTS:
            continue
        try:
            payload = json.loads(res["outputs"][ok_key])
        except json.JSONDecodeError as e:
            raise PromptError(f"出力 '{ok_key}' は有効な JSON ではありません: {e}") from e
        checks[ok_key] = verify_draft(tid, ok_key, payload)
    return checks


def apply_draft(project, template_id, draft_file, *, key=None, dry_run=False, backup_dir=None, force=False):
    """検証済みドラフト JSON を作品フォルダの対応設定ファイルへ安全・原子的に適用する。"""
    if template_id not in APPLY_TARGETS:
        raise PromptError(
            f"適用対象外のテンプレートIDです: {template_id!r}（対応: {', '.join(sorted(APPLY_TARGETS))}）"
        )
    proj_dir = Path(project).resolve()
    if proj_dir.is_file():
        proj_dir = proj_dir.parent
    if not (proj_dir / "project.json").is_file():
        raise PromptError(f"作品フォルダに project.json がありません: {proj_dir}")

    draft_p = Path(draft_file).resolve()
    payload = _read_json(draft_p)
    # 必ず実エンジン検証を先に通し、失敗時は一切書き込まない
    ver = verify_draft(template_id, key, payload)

    target_path = (proj_dir / APPLY_TARGETS[template_id]).resolve()
    if draft_p == target_path:
        raise PromptError(f"入力ドラフトと適用先が同じファイルです: {target_path}")

    new_text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    exists = target_path.is_file()
    old_text = target_path.read_text("utf8") if exists else ""
    diff_text = "\n".join(difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        fromfile=f"current:{target_path.name}" if exists else "(none)",
        tofile=f"draft:{draft_p.name}",
        lineterm="",
    ))

    if dry_run:
        return dict(
            applied=False,
            dry_run=True,
            target_path=str(target_path),
            exists=exists,
            diff=diff_text,
            verification=ver,
        )

    if exists and not force:
        raise PromptError(f"既存ファイルがあります（上書きする場合は --force を指定してください）: {target_path}")

    backup_path = None
    if exists and force:
        bdir = Path(backup_dir).resolve() if backup_dir is not None else (proj_dir / ".prompt_backups")
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = bdir / f"{target_path.name}.{stamp}.bak"
        seq = 1
        while candidate.exists():
            candidate = bdir / f"{target_path.name}.{stamp}_{seq}.bak"
            seq += 1
        shutil.copy2(target_path, candidate)
        backup_path = str(candidate)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target_path.parent, delete=False, mode="w", encoding="utf8", prefix=f".{target_path.name}.", suffix=".tmp"
        ) as f:
            tmp_path = Path(f.name)
            f.write(new_text)
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return dict(
        applied=True,
        dry_run=False,
        target_path=str(target_path),
        existed=exists,
        backup=backup_path,
        diff=diff_text,
        verification=ver,
    )


def matrix_presets(template_id, vars=None, *, project=None, file=None, use_project_vars=False, check=False):
    """対象テンプレートの全プリセットを一括展開し、変数差異の一覧比較表を返す。"""
    tpl, source, path = load_template(template_id, project=project, file=file)
    if use_project_vars and project is None:
        raise PromptError("--from-project を使うには --project が必要です")

    base_vars = vars or {}
    if not isinstance(base_vars, dict):
        raise PromptError("vars は JSON オブジェクト(dict)で指定してください")
    if use_project_vars:
        proj_dir, proj, lighting, sound, _files_read = _read_optional_project_files(Path(project).resolve())
        cands = _build_project_candidates(proj_dir, proj, lighting, sound)
        extracted = _extract_from_cands(tpl, cands)
        merged_vars = {**extracted, **base_vars}
    else:
        merged_vars = base_vars

    rows = []
    preset_names = list(tpl["presets"].keys())
    for preset_name in preset_names:
        res = _render_loaded(tpl, source, path, preset=preset_name, vars=merged_vars)
        row = dict(
            preset=preset_name,
            label=res["preset_label"],
            variables=res["variables"],
        )
        if check:
            row["engine_checks"] = verify_rendered_outputs(res)
        rows.append(row)

    all_var_names = sorted({k for r in rows for k in r["variables"]})
    varying_vars, unchanged_vars = [], []
    for vn in all_var_names:
        sigs = {json.dumps(r["variables"].get(vn), sort_keys=True, ensure_ascii=False) for r in rows}
        if len(sigs) > 1:
            varying_vars.append(vn)
        else:
            unchanged_vars.append(vn)

    return dict(
        template_id=tpl["id"],
        title=tpl["title"],
        category=tpl["category"],
        source=source,
        presets=preset_names,
        varying_vars=varying_vars,
        unchanged_vars=unchanged_vars,
        rows=rows,
        checked=bool(check),
    )


def _format_matrix_text(m):
    def _cell(val):
        return json.dumps(val, ensure_ascii=False).replace("|", r"\|").replace("\n", " ")

    lines = [f"# プリセット比較表 [{m['template_id']}] {m['title']} ({m['category']})"]
    fixed = ", ".join(m["unchanged_vars"]) if m["unchanged_vars"] else "（なし）"
    lines.append(f"\n固定変数: {fixed}")
    if m["varying_vars"]:
        cols = ["プリセット", "ラベル", *m["varying_vars"]]
    else:
        cols = ["プリセット", "ラベル"]
    if m.get("checked"):
        cols.append("検証")
    lines.append("\n| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for row in m["rows"]:
        vals = [row["preset"], row["label"].replace("|", r"\|").replace("\n", " ")]
        for vn in m["varying_vars"]:
            vals.append(_cell(row["variables"].get(vn)))
        if m.get("checked"):
            checks = row.get("engine_checks") or {}
            if not checks:
                vals.append("-")
            elif all(v.get("verified") for v in checks.values()):
                vals.append("OK (" + ",".join(checks.keys()) + ")")
            else:
                vals.append("NG")
        lines.append("| " + " | ".join(vals) + " |")
    if not m["varying_vars"]:
        lines.append("\n※ 全プリセットで変数デフォルトに差はありません。")
    return "\n".join(lines) + "\n"


def build_catalog_html(project=None, out_path=None):
    """全テンプレートを検証済みデータとして埋め込んだ自己完結の対話型HTMLカタログを生成する。"""
    found = _scan_dir(DIR, "builtin")
    if project is not None:
        proj_dir = Path(project).resolve()
        if proj_dir.is_file():
            proj_dir = proj_dir.parent
        found.update(_scan_dir(proj_dir / "prompts", "project"))
    entries = []
    for tid in sorted(found):
        tpl, source, path = found[tid]
        req = _dummy_required(tpl)
        for p_name in tpl["presets"]:
            _render_loaded(tpl, source, path, preset=p_name, vars=req)
        verifiable = [ok for (t, ok) in VERIFIABLE_OUTPUTS if t == tid]
        entries.append(dict(template=tpl, source=source, verifiable_keys=verifiable))
    total_presets = sum(len(e["template"]["presets"]) for e in entries)
    payload_json = json.dumps(
        dict(templates=entries, total_templates=len(entries), total_presets=total_presets),
        ensure_ascii=False,
    ).replace("</", "<\\/")
    html = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LidaHaloEngine プロンプトテンプレート カタログ</title>
<style>
:root{--void:#090A0D;--bg:#0F1115;--panel:#161920;--raised:#1E222C;--line:#2A2F3B;--line-hi:#3D4454;--gold:#E2B86B;--gold-hi:#F2CE88;--gold-deep:#8F7035;--gold-tint:#252016;--accent:#8FB8F8;--accent-hi:#C6DCFF;--accent-bg:#161F30;--ink:#EDF0F5;--muted:#969EAD;--dim:#626A7A;--on-gold:#0D0E12;--ok:#72C49A;--warn:#E59A54;--bad:#E06464;--mono:"Cascadia Mono",Consolas,ui-monospace,monospace;}
*{box-sizing:border-box}
body{margin:0;font-family:"Yu Gothic UI","Hiragino Sans","Segoe UI",sans-serif;background-color:var(--bg);background-image:radial-gradient(circle at 1px 1px,rgba(143,184,248,.07) 1px,transparent 0);background-size:22px 22px;color:var(--ink);line-height:1.55}
header{background:linear-gradient(180deg,#1B1F29 0%,var(--panel) 100%);color:var(--ink);padding:13px 22px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;border-bottom:1px solid var(--line);box-shadow:inset 0 1px 0 rgba(198,220,255,.14);position:relative}
header::after{content:"";position:absolute;left:0;bottom:-1px;width:240px;height:1px;background:linear-gradient(90deg,var(--gold),var(--accent),transparent)}
.brand{display:inline-flex;align-items:center;gap:10px}
.halo-mark{flex:0 0 24px;width:24px;height:24px;display:block}
header h1{margin:0;font-size:17px;letter-spacing:.03em;color:var(--ink)}
header h1 span{color:var(--gold);letter-spacing:.12em;margin-right:8px}
header .meta{font-family:var(--mono);font-size:12px;color:var(--accent-hi);background:var(--void);border:1px solid var(--line-hi);padding:3px 10px}
.layout{display:grid;grid-template-columns:304px 1fr;min-height:calc(100vh - 56px)}
aside{background:var(--panel);border-right:1px solid var(--line);padding:14px;overflow:auto}
.filters{display:flex;flex-direction:column;gap:8px;margin-bottom:12px}
input[type=text],input[type=number],select,textarea{width:100%;padding:7px 9px;border:1px solid var(--line);border-radius:3px;font:inherit;font-size:13px;background:var(--void);color:var(--ink)}
input:focus,select:focus,textarea:focus{outline:1px solid var(--accent);border-color:var(--accent)}
textarea{font-family:var(--mono);min-height:64px;resize:vertical}
.tpl-item{padding:10px 11px;border:1px solid var(--line);border-left:2px solid var(--line-hi);margin-bottom:7px;cursor:pointer;background:rgba(9,10,13,.45);transition:border-color .12s,background .12s}
.tpl-item:hover{border-color:var(--line-hi);background:var(--raised)}
.tpl-item.active{border-color:var(--accent);border-left:3px solid var(--gold);background:var(--accent-bg)}
.tpl-item .tid{font-family:var(--mono);font-size:12px;color:var(--gold-hi);font-weight:700}
.tpl-item .ttitle{font-size:13px;font-weight:600;margin:2px 0;color:var(--ink)}
.tpl-item .tcat{font-size:11px;color:var(--muted)}
main{padding:18px 22px;overflow:auto}
.card{background:var(--panel);border:1px solid var(--line);border-top-color:var(--line-hi);box-shadow:inset 0 1px 0 rgba(198,220,255,.1);padding:16px 18px;margin-bottom:14px}
.card h2,.card h3{margin:0 0 8px 0;color:var(--ink);display:flex;align-items:center;gap:7px}
.card h2::before,.card h3::before{content:"◆";color:var(--accent);font-size:10px}
.cost-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:10px}
.cost-box{border:1px solid var(--line);border-top-color:var(--line-hi);padding:10px 12px;background:var(--void);font-size:13px;color:var(--muted)}
.cost-box strong{display:block;font-size:12px;margin-bottom:4px;color:var(--muted)}
.cost-box.en strong{color:var(--accent-hi)}
.cost-box.rd strong{color:var(--ok)}
.cost-box.in strong{color:var(--warn)}
.controls-bar{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end;margin-bottom:12px}
.controls-bar > div{min-width:200px;flex:1}
.var-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.var-field label{display:block;font-size:12px;font-weight:600;margin-bottom:3px;color:var(--ink)}
.var-field .desc{font-size:11px;color:var(--muted);margin-bottom:3px}
.color-row{display:flex;gap:8px;align-items:center}
.color-row input[type=color]{width:42px;height:34px;border:1px solid var(--line-hi);border-radius:3px;padding:2px;background:var(--void)}
.cli-box{background:var(--void);color:var(--accent-hi);border:1px solid var(--line-hi);border-left:3px solid var(--gold-deep);padding:10px 12px;font-family:var(--mono);font-size:12px;white-space:pre-wrap;word-break:break-all;position:relative;margin-bottom:8px}
button{padding:6px 13px;border:1px solid var(--gold-hi);background:linear-gradient(180deg,#EBC67D 0%,#C89B4D 100%);color:var(--on-gold);font-weight:700;border-radius:3px;cursor:pointer;font-size:12px;clip-path:polygon(4px 0,calc(100% - 4px) 0,100% 4px,100% calc(100% - 4px),calc(100% - 4px) 100%,4px 100%,0 calc(100% - 4px),0 4px)}
button:hover{background:linear-gradient(180deg,#F6D89B 0%,#D9AC5B 100%)}
button.ghost{background:linear-gradient(180deg,#242937 0%,#191D26 100%);border-color:var(--line-hi);color:var(--ink);font-weight:500}
button.ghost:hover{border-color:var(--accent);color:#fff}
.out-box{background:var(--void);border:1px solid var(--line);color:var(--ink);padding:10px 12px;font-family:var(--mono);font-size:12px;white-space:pre-wrap;word-break:break-word;margin:6px 0 12px}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums;background:rgba(9,10,13,.45)}
th,td{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{background:rgba(9,10,13,.75);color:var(--muted);font-weight:600}
.badge{display:inline-block;padding:2px 8px;border:1px solid var(--line-hi);font-size:11px;background:var(--void);color:var(--accent-hi);margin-right:4px}
.badge.chk{border-color:rgba(114,196,154,.45);background:#15251E;color:var(--ok)}
.err{color:var(--bad);font-size:12px;margin-top:4px}
.matrix-wrap{overflow-x:auto}
.matrix-row{cursor:pointer}
.matrix-row:hover{background:rgba(143,184,248,.07)}
.matrix-row.active{background:var(--accent-bg);font-weight:600;color:var(--gold-hi)}
@media (max-width:900px){.layout{grid-template-columns:1fr}.cost-grid,.var-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div class="brand">
    <svg class="halo-mark" width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="12" cy="12" r="9.5" stroke="#E2B86B" stroke-width="1.35"/><circle cx="12" cy="12" r="6.2" stroke="#8F7035" stroke-width="0.9" stroke-dasharray="2.2 1.8"/><path d="M12 7.2L13.1 10.9L16.8 12L13.1 13.1L12 16.8L10.9 13.1L7.2 12L10.9 10.9Z" fill="#B8D0F5"/><circle cx="12" cy="12" r="1.25" fill="#EDF0F5"/></svg>
    <h1><span>LIDA HALO</span>プロンプトテンプレート カタログ</h1>
  </div>
  <div class="meta" id="headerMeta">読み込み中...</div>
</header>
<div class="layout">
  <aside>
    <div class="filters">
      <input type="text" id="searchInput" placeholder="キーワード検索（ID・名前・説明）">
      <select id="catSelect"><option value="">すべてのカテゴリ</option></select>
    </div>
    <div id="tplList"></div>
  </aside>
  <main id="detail"></main>
</div>
<script id="catalog-data" type="application/json">__CATALOG_JSON__</script>
<script>
(function(){
  const DATA = JSON.parse(document.getElementById("catalog-data").textContent);
  const headerMeta = document.getElementById("headerMeta");
  const searchInput = document.getElementById("searchInput");
  const catSelect = document.getElementById("catSelect");
  const tplList = document.getElementById("tplList");
  const detail = document.getElementById("detail");
  headerMeta.textContent = `${DATA.total_templates} 領域 / ${DATA.total_presets} プリセット（オフライン自己完結）`;

  const cats = [...new Set(DATA.templates.map(e => e.template.category))].sort();
  cats.forEach(c => {
    const o = document.createElement("option");
    o.value = c; o.textContent = c;
    catSelect.appendChild(o);
  });

  let activeId = DATA.templates[0] ? DATA.templates[0].template.id : null;
  let activePreset = null;
  let comparePreset = "";
  let varState = {};
  let varErrors = {};

  function esc(s){
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }

  function defaultValFor(spec){
    if ("default" in spec) return JSON.parse(JSON.stringify(spec.default));
    if (spec.color_map) return {hair:"#ff0000",body:"#00ff00"};
    if (spec.choices && spec.choices.length) return spec.choices[0];
    if (spec.type === "int") return "min" in spec ? spec.min : 1;
    if (spec.type === "float") return "min" in spec ? spec.min : 1.0;
    if (spec.type === "bool") return false;
    if (spec.type === "list") return [];
    if (spec.type === "dict") return {};
    if (spec.hex_color) return "#ffffff";
    if (spec.ascii) return "walks forward slowly";
    return "sample";
  }

  function resolveVars(tpl, presetName, overrides){
    const pdef = (tpl.presets[presetName] && tpl.presets[presetName].defaults) || {};
    const out = {};
    for (const [k, spec] of Object.entries(tpl.variables)) {
      if (overrides && k in overrides) out[k] = overrides[k];
      else if (k in pdef) out[k] = JSON.parse(JSON.stringify(pdef[k]));
      else out[k] = defaultValFor(spec);
    }
    return out;
  }

  function buildCtx(resolved, variables){
    const ctx = {};
    for (const [k, v] of Object.entries(resolved)) {
      const vt = variables[k].type;
      ctx[k + "_json"] = JSON.stringify(v);
      if (vt === "dict") {
        ctx[k] = ctx[k + "_json"];
        ctx[k + "_legend"] = Object.entries(v).map(([pk, pv]) => `${pk} = ${pv}`).join("; ");
      } else if (vt === "list") {
        ctx[k] = v.map(String).join(", ");
        ctx[k + "_bullets"] = v.length ? v.map(x => `- ${x}`).join("\n") : "- （なし）";
        ctx[k + "_csv"] = v.length ? v.map(String).join(", ") : "（なし）";
      } else if (vt === "str") {
        ctx[k] = String(v);
        ctx[k + "_lead"] = String(v).trim() ? " " + String(v).trim() : "";
      } else {
        ctx[k] = String(v);
      }
    }
    return ctx;
  }

  function fmt(text, ctx){
    return text.replace(/\{\{|\}\}|\{([a-zA-Z_][a-zA-Z0-9_]*)\}/g, (m, k) => {
      if (m === "{{") return "{";
      if (m === "}}") return "}";
      return k in ctx ? ctx[k] : m;
    });
  }

  function renderList(){
    const q = searchInput.value.trim().toLowerCase();
    const c = catSelect.value;
    tplList.innerHTML = "";
    const filtered = DATA.templates.filter(e => {
      const t = e.template;
      if (c && t.category !== c) return false;
      if (!q) return true;
      const hay = [t.id, t.title, t.category, t.why_not_full_auto, ...Object.keys(t.presets)].join(" ").toLowerCase();
      return hay.includes(q);
    });
    if (!filtered.length) {
      tplList.innerHTML = '<div style="color:var(--muted);font-size:13px">一致するテンプレートがありません</div>';
      return;
    }
    filtered.forEach(e => {
      const t = e.template;
      const div = document.createElement("div");
      div.className = "tpl-item" + (t.id === activeId ? " active" : "");
      div.innerHTML = `<div class="tid">${esc(t.id)}</div><div class="ttitle">${esc(t.title)}</div><div class="tcat">${esc(t.category)} ・ ${Object.keys(t.presets).length}プリセット</div>`;
      div.onclick = () => {
        activeId = t.id;
        activePreset = Object.keys(t.presets)[0];
        comparePreset = "";
        varState = resolveVars(t, activePreset);
        varErrors = {};
        renderList();
        renderDetail();
      };
      tplList.appendChild(div);
    });
  }

  function renderDetail(){
    const entry = DATA.templates.find(e => e.template.id === activeId);
    if (!entry) { detail.innerHTML = ""; return; }
    const t = entry.template;
    if (!activePreset || !(activePreset in t.presets)) {
      activePreset = Object.keys(t.presets)[0];
      varState = resolveVars(t, activePreset);
    }
    const pNames = Object.keys(t.presets);
    const vBadges = entry.verifiable_keys.map(k => `<span class="badge chk">検証器: ${esc(k)}</span>`).join("");

    detail.innerHTML = `
      <div class="card">
        <div style="margin-bottom:4px"><span class="badge">${esc(t.category)}</span><span class="badge">${esc(entry.source)}</span>${vBadges}</div>
        <h2>${esc(t.title)} <small style="font-family:Consolas,monospace;color:var(--muted)">${esc(t.id)}</small></h2>
        <div style="font-size:13px;color:var(--muted)"><strong>なぜ完全自動化しないか：</strong>${esc(t.why_not_full_auto)}</div>
        <div class="cost-grid">
          <div class="cost-box en"><strong>できるようになること</strong>${esc(t.cost_tradeoff.enables)}</div>
          <div class="cost-box rd"><strong>削減できるコスト</strong>${esc(t.cost_tradeoff.reduces)}</div>
          <div class="cost-box in"><strong>代わりに増えるコスト</strong>${esc(t.cost_tradeoff.increases)}</div>
        </div>
      </div>
      <div class="card">
        <h3>プリセット切替・変数入力</h3>
        <div class="controls-bar">
          <div><label style="font-size:12px;font-weight:600">プリセット</label><select id="presetSel">${pNames.map(p => `<option value="${esc(p)}"${p===activePreset?" selected":""}>${esc(p)} — ${esc(t.presets[p].label)}</option>`).join("")}</select></div>
          <div><label style="font-size:12px;font-weight:600">比較先プリセット（差分）</label><select id="cmpSel"><option value="">（比較しない）</option>${pNames.map(p => `<option value="${esc(p)}"${p===comparePreset?" selected":""}>${esc(p)} — ${esc(t.presets[p].label)}</option>`).join("")}</select></div>
        </div>
        <div class="var-grid" id="varGrid"></div>
      </div>
      <div class="card">
        <h3>実行CLIコマンド</h3>
        <div style="font-size:12px;color:var(--muted);margin-bottom:4px">直接生成（<code>--check</code> で実エンジン検証器連携）</div>
        <div class="cli-box" id="cliRender"></div>
        <button id="copyRender">render コマンドをコピー</button>
        <button class="ghost" id="copyFromProj" style="margin-left:6px">from-project コマンドをコピー</button>
        <div class="cli-box" id="cliFromProj" style="margin-top:8px"></div>
      </div>
      <div class="card" id="matrixCard">
        <h3>全プリセット一覧比較表（Matrix）</h3>
        <div id="matrixBody"></div>
      </div>
      <div class="card" id="cmpCard" style="display:none">
        <h3>プリセット差分比較</h3>
        <div id="cmpBody"></div>
      </div>
      <div class="card">
        <h3>リアルタイム出力プレビュー</h3>
        <div id="outArea"></div>
      </div>
    `;

    document.getElementById("presetSel").onchange = ev => {
      activePreset = ev.target.value;
      varState = resolveVars(t, activePreset);
      varErrors = {};
      renderDetail();
    };
    document.getElementById("cmpSel").onchange = ev => {
      comparePreset = ev.target.value;
      updatePreview(t);
    };

    const grid = document.getElementById("varGrid");
    for (const [k, spec] of Object.entries(t.variables)) {
      const f = document.createElement("div");
      f.className = "var-field";
      const val = varState[k];
      const reqMark = spec.required ? ' <span style="color:var(--bad)">*</span>' : "";
      f.innerHTML = `<label>${esc(k)} (${esc(spec.type)})${reqMark}</label><div class="desc">${esc(spec.description)}</div>`;
      if (spec.choices) {
        const s = document.createElement("select");
        spec.choices.forEach(ch => {
          const o = document.createElement("option");
          o.value = ch; o.textContent = ch;
          if (ch === val) o.selected = true;
          s.appendChild(o);
        });
        s.onchange = () => { varState[k] = s.value; delete varErrors[k]; updatePreview(t); };
        f.appendChild(s);
      } else if (spec.type === "bool") {
        const lbl = document.createElement("label");
        lbl.style.fontWeight = "400";
        const cb = document.createElement("input");
        cb.type = "checkbox"; cb.checked = Boolean(val);
        cb.onchange = () => { varState[k] = cb.checked; delete varErrors[k]; updatePreview(t); };
        lbl.appendChild(cb); lbl.append(" 有効にする");
        f.appendChild(lbl);
      } else if (spec.hex_color) {
        const row = document.createElement("div"); row.className = "color-row";
        const cp = document.createElement("input"); cp.type = "color";
        cp.value = /^#[0-9a-fA-F]{6}$/.test(val) ? val : "#ffffff";
        const tx = document.createElement("input"); tx.type = "text"; tx.value = val;
        cp.oninput = () => { tx.value = cp.value; varState[k] = cp.value; delete varErrors[k]; updatePreview(t); };
        tx.oninput = () => {
          varState[k] = tx.value;
          if (/^#[0-9a-fA-F]{6}$/.test(tx.value)) { cp.value = tx.value; delete varErrors[k]; }
          else varErrors[k] = "#RRGGBB 形式で入力してください";
          updatePreview(t);
        };
        row.appendChild(cp); row.appendChild(tx);
        f.appendChild(row);
      } else if (spec.type === "int" || spec.type === "float") {
        const inp = document.createElement("input");
        inp.type = "number";
        inp.step = spec.type === "int" ? "1" : "any";
        if ("min" in spec) inp.min = spec.min;
        if ("max" in spec) inp.max = spec.max;
        inp.value = val;
        inp.oninput = () => {
          const n = spec.type === "int" ? parseInt(inp.value, 10) : parseFloat(inp.value);
          if (Number.isFinite(n)) { varState[k] = n; delete varErrors[k]; }
          else varErrors[k] = "有効な数値を入力してください";
          updatePreview(t);
        };
        f.appendChild(inp);
      } else if (spec.type === "list" || spec.type === "dict") {
        const ta = document.createElement("textarea");
        ta.value = JSON.stringify(val, null, 2);
        ta.oninput = () => {
          try {
            const p = JSON.parse(ta.value);
            if ((spec.type === "list" && Array.isArray(p)) || (spec.type === "dict" && p && !Array.isArray(p) && typeof p === "object")) {
              varState[k] = p; delete varErrors[k];
            } else varErrors[k] = spec.type === "list" ? "配列JSONが必要です" : "辞書JSONが必要です";
          } catch (err) { varErrors[k] = "JSON形式エラー"; }
          updatePreview(t);
        };
        f.appendChild(ta);
      } else {
        const inp = document.createElement("input");
        inp.type = "text"; inp.value = val;
        inp.oninput = () => { varState[k] = inp.value; delete varErrors[k]; updatePreview(t); };
        f.appendChild(inp);
      }
      const errDiv = document.createElement("div");
      errDiv.className = "err";
      errDiv.id = "err_" + k;
      f.appendChild(errDiv);
      grid.appendChild(f);
    }

    document.getElementById("copyRender").onclick = () => copyText(document.getElementById("cliRender").textContent);
    document.getElementById("copyFromProj").onclick = () => copyText(document.getElementById("cliFromProj").textContent);
    renderMatrix(t);
    updatePreview(t);
  }

  function renderMatrix(t){
    const body = document.getElementById("matrixBody");
    if (!body) return;
    const pNames = Object.keys(t.presets);
    const resolvedMap = {};
    pNames.forEach(p => { resolvedMap[p] = resolveVars(t, p); });
    const allVars = Object.keys(t.variables).sort();
    const varyingVars = [];
    const fixedVars = [];
    allVars.forEach(k => {
      const sigs = new Set(pNames.map(p => JSON.stringify(resolvedMap[p][k])));
      if (sigs.size > 1) varyingVars.push(k);
      else fixedVars.push(k);
    });
    const fixedNote = fixedVars.length
      ? `<div style="font-size:12px;color:var(--muted);margin-bottom:8px">固定変数: ${fixedVars.map(k => `<code>${esc(k)}</code>`).join(", ")}</div>`
      : "";
    const heads = ["プリセット", "ラベル", ...varyingVars];
    const thead = `<thead><tr>${heads.map(h => `<th>${esc(h)}</th>`).join("")}</tr></thead>`;
    const tbody = `<tbody>${pNames.map(p => {
      const cls = p === activePreset ? "matrix-row active" : "matrix-row";
      const cells = [`<td><code>${esc(p)}</code></td>`, `<td>${esc(t.presets[p].label)}</td>`, ...varyingVars.map(k => `<td><code>${esc(JSON.stringify(resolvedMap[p][k]))}</code></td>`)];
      return `<tr class="${cls}" data-preset="${esc(p)}">${cells.join("")}</tr>`;
    }).join("")}</tbody>`;
    const note = varyingVars.length ? '<div style="font-size:11px;color:var(--muted);margin-top:6px">※ 行をクリックすると対象プリセットへ切り替わります</div>' : '<div style="font-size:12px;color:var(--muted);margin-top:6px">※ 全プリセットで変数デフォルトに差はありません（行クリックで切替可）</div>';
    body.innerHTML = `${fixedNote}<div class="matrix-wrap"><table>${thead}${tbody}</table></div>${note}`;
    body.querySelectorAll("tr.matrix-row").forEach(tr => {
      tr.onclick = () => {
        const pn = tr.getAttribute("data-preset");
        if (pn && pn in t.presets) {
          activePreset = pn;
          varState = resolveVars(t, activePreset);
          varErrors = {};
          renderDetail();
        }
      };
    });
  }

  function copyText(txt){
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(txt).catch(()=>{});
  }

  function updatePreview(t){
    for (const k of Object.keys(t.variables)) {
      const el = document.getElementById("err_" + k);
      if (el) el.textContent = varErrors[k] || "";
    }
    const ctx = buildCtx(varState, t.variables);
    const outs = Object.assign({}, t.outputs, (t.presets[activePreset] && t.presets[activePreset].overrides) || {});
    const outArea = document.getElementById("outArea");
    outArea.innerHTML = Object.entries(outs).map(([k, tmpl]) => {
      let body = fmt(tmpl, ctx);
      if (body.trim().startsWith("{") || body.trim().startsWith("[")) {
        try { body = JSON.stringify(JSON.parse(body), null, 2); } catch (_) {}
      }
      return `<div><strong>${esc(k)}</strong><div class="out-box">${esc(body)}</div></div>`;
    }).join("");

    const vJson = JSON.stringify(varState).replace(/'/g, "''");
    document.getElementById("cliRender").textContent = `python -m halo prompt render ${t.id} --preset ${activePreset} --vars '${vJson}' --check`;
    document.getElementById("cliFromProj").textContent = `python -m halo prompt from-project projects/sample ${t.id} --preset ${activePreset} --check`;

    const cmpCard = document.getElementById("cmpCard");
    const cmpBody = document.getElementById("cmpBody");
    if (!comparePreset || !(comparePreset in t.presets)) {
      cmpCard.style.display = "none";
      return;
    }
    cmpCard.style.display = "block";
    const va = resolveVars(t, activePreset);
    const vb = resolveVars(t, comparePreset);
    const rows = Object.keys(t.variables).filter(k => JSON.stringify(va[k]) !== JSON.stringify(vb[k]));
    if (!rows.length) {
      cmpBody.innerHTML = '<div style="font-size:13px;color:var(--muted)">変数デフォルトに差はありません</div>';
    } else {
      cmpBody.innerHTML = `<table><thead><tr><th>変数</th><th>${esc(activePreset)}</th><th>${esc(comparePreset)}</th></tr></thead><tbody>${rows.map(k => `<tr><td><code>${esc(k)}</code></td><td><code>${esc(JSON.stringify(va[k]))}</code></td><td><code>${esc(JSON.stringify(vb[k]))}</code></td></tr>`).join("")}</tbody></table>`;
    }
  }

  searchInput.oninput = renderList;
  catSelect.onchange = renderList;
  if (activeId) {
    const first = DATA.templates[0].template;
    activePreset = Object.keys(first.presets)[0];
    varState = resolveVars(first, activePreset);
  }
  renderList();
  renderDetail();
})();
</script>
</body>
</html>
"""
    html = html.replace("__CATALOG_JSON__", payload_json)
    saved = None
    if out_path is not None:
        out_p = Path(out_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html, "utf8")
        saved = str(out_p)
    return dict(
        html=html,
        saved=saved,
        total_templates=len(entries),
        total_presets=total_presets,
    )


def bundle_project(project, out_dir, templates=None, *, preset_map=None, vars=None, check=False, force=False):
    """実作品向けに複数テンプレートを一括展開し、.md / drafts/*.json / manifest.json を生成する。"""
    proj_dir = Path(project).resolve()
    if proj_dir.is_file():
        proj_dir = proj_dir.parent
    out_p = Path(out_dir).resolve()
    if out_p == proj_dir:
        raise PromptError(f"--out-dir に作品本体と同じフォルダは指定できません: {out_p}")
    manifest_path = out_p / "manifest.json"
    if manifest_path.exists() and not force:
        raise PromptError(f"出力先に既に manifest.json があります（上書きする場合は --force）: {manifest_path}")
    if preset_map is None:
        preset_map = {}
    if not isinstance(preset_map, dict):
        raise PromptError("preset_map は JSON オブジェクト(dict)で指定してください")
    if vars is not None and not isinstance(vars, dict):
        raise PromptError("vars は JSON オブジェクト(dict)で指定してください")
    found = _scan_dir(DIR, "builtin")
    if proj_dir.is_dir():
        found.update(_scan_dir(proj_dir / "prompts", "project"))
    available = set(found)
    target_ids = list(templates) if templates else list(DEFAULT_BUNDLE_TEMPLATES)
    dedup_ids = []
    seen = set()
    for tid in target_ids:
        if tid not in available:
            raise PromptError(f"未知のテンプレートID '{tid}' です（使用可: {', '.join(sorted(available))}）")
        if tid not in seen:
            dedup_ids.append(tid)
            seen.add(tid)
    for k in preset_map:
        if k not in available:
            raise PromptError(f"preset_map に未知のテンプレートID '{k}' があります")
        if not isinstance(preset_map[k], str) or not preset_map[k].strip():
            raise PromptError(f"preset_map.{k}: プリセット名は空でない文字列が必要です")

    # 書き込み前に全テンプレートと作品JSONを1回だけ読み込み、メモリ上で展開して all-or-nothing を保証
    proj_dir_r, proj_data, lighting_data, sound_data, files_read_set = _read_optional_project_files(proj_dir)
    cands = _build_project_candidates(proj_dir_r, proj_data, lighting_data, sound_data)
    rendered_items = []
    for tid in dedup_ids:
        preset_name = preset_map.get(tid)
        tpl, src, tp = found[tid]
        extracted = _extract_from_cands(tpl, cands)
        tpl_vars = {k: v for k, v in (vars or {}).items() if k in tpl["variables"]}
        merged = {**extracted, **tpl_vars}
        res = _render_loaded(tpl, src, tp, preset=preset_name, vars=merged)
        res["project_dir"] = str(proj_dir_r)
        res["project_files_read"] = list(files_read_set)
        res["extracted_vars"] = extracted
        draft_payloads = {}
        for ok_key, text in res["outputs"].items():
            st = text.strip()
            if st.startswith(("{", "[")):
                try:
                    parsed = json.loads(st)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, (dict, list)):
                    draft_payloads[ok_key] = parsed
        checks = verify_rendered_outputs(res) if check else {}
        rendered_items.append((tid, res, draft_payloads, checks))

    drafts_dir = out_p / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    md_files = []
    draft_files = []
    entries = []
    all_checks = {}
    for tid, res, draft_payloads, checks in rendered_items:
        md_path = out_p / f"{tid}.md"
        md_path.write_text(_format_text(res), "utf8")
        md_files.append(str(md_path))
        saved_drafts = {}
        for ok_key, payload in draft_payloads.items():
            dp = drafts_dir / f"{tid}__{ok_key}.json"
            dp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8")
            draft_files.append(str(dp))
            saved_drafts[ok_key] = str(dp)
        if checks:
            all_checks[tid] = checks
        entry = dict(
            id=tid,
            title=res["title"],
            category=res["category"],
            preset=res["preset"],
            preset_label=res["preset_label"],
            extracted_vars=res["extracted_vars"],
            markdown=str(md_path),
            drafts=saved_drafts,
            cost_tradeoff=res["cost_tradeoff"],
        )
        if check:
            entry["engine_checks"] = checks
        entries.append(entry)
    manifest = dict(
        project_dir=str(proj_dir),
        project_files_read=files_read_set,
        out_dir=str(out_p),
        templates=entries,
        markdown_files=md_files,
        draft_files=draft_files,
    )
    if check:
        manifest["engine_checks"] = all_checks
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8")
    manifest["manifest"] = str(manifest_path)
    return manifest


def _parse_cli_vars(a):
    if a.vars and a.vars_file:
        raise PromptError("--vars と --vars-file は同時に指定できません")
    if a.vars_file:
        return _read_json(a.vars_file)
    if a.vars:
        try:
            return json.loads(a.vars)
        except json.JSONDecodeError as e:
            raise PromptError(f"--vars の JSON が不正です: {e}") from e
    return {}


def _check_out_guard(out_p, guarded):
    for g in guarded:
        if g and out_p == Path(g).resolve():
            raise PromptError(f"--out が入力ファイルと同じパスです: {out_p}")


def _finish_render(res, a, guarded):
    emit_key = getattr(a, "emit_json", None)
    do_check = getattr(a, "check", False)
    if emit_key:
        if a.text:
            raise PromptError("--emit-json と --text は同時に指定できません")
        if a.only and a.only != emit_key:
            raise PromptError(f"--only ({a.only}) と --emit-json ({emit_key}) が一致しません")
        if emit_key not in res["outputs"]:
            raise PromptError(f"--emit-json キー '{emit_key}' は存在しません（使用可: {', '.join(res['outputs'])}）")
        try:
            parsed = json.loads(res["outputs"][emit_key])
        except json.JSONDecodeError as e:
            raise PromptError(f"出力 '{emit_key}' は有効な JSON ではありません: {e}") from e
        if do_check:
            res["engine_checks"] = {emit_key: verify_draft(res["template_id"], emit_key, parsed)}
        res["emitted_key"] = emit_key
        res["emitted_json"] = parsed
        if a.out:
            out_p = Path(a.out).resolve()
            _check_out_guard(out_p, guarded)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(parsed, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8")
            res["saved"] = str(out_p)
        return res
    if do_check:
        res["engine_checks"] = verify_rendered_outputs(res, only_key=a.only)
    if a.out:
        out_p = Path(a.out).resolve()
        _check_out_guard(out_p, guarded)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if a.text:
            out_p.write_text(_format_text(res), "utf8")
        else:
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf8")
        res["saved"] = str(out_p)
    if a.text and not a.out:
        print(_format_text(res), end="")
        return None
    return res


def command(a):
    act = a.prompt_cmd
    if act == "list":
        return dict(templates=list_templates(a.project))
    if act == "show":
        tpl, source, path = load_template(a.id, project=a.project, file=a.template)
        return dict(source=source, template_path=str(path), template=tpl)
    if act == "validate":
        if a.all and a.file:
            raise PromptError("ファイルパスと --all は同時に指定できません")
        if not a.all and not a.file:
            raise PromptError("ファイルパスまたは --all を指定してください")
        if a.all:
            return validate_all(a.project)
        p = Path(a.file).resolve()
        tpl = validate_template(_read_json(p), where=str(p))
        return dict(valid=True, template_id=tpl["id"], path=str(p), presets=list(tpl["presets"]), outputs=list(tpl["outputs"]))
    if act == "init":
        return init_project(a.project, a.ids or None, force=a.force)
    if act == "render":
        user_vars = _parse_cli_vars(a)
        res = render(a.id, preset=a.preset, vars=user_vars, project=a.project, file=a.template, only=a.only)
        return _finish_render(res, a, (a.template, a.vars_file))
    if act == "from-project":
        user_vars = _parse_cli_vars(a)
        res = render_from_project(a.project, a.id, preset=a.preset, vars=user_vars, file=a.template, only=a.only)
        guarded = [a.template, a.vars_file, *res.get("project_files_read", [])]
        return _finish_render(res, a, guarded)
    if act == "diff":
        user_vars = _parse_cli_vars(a)
        d = diff_presets(
            a.id, a.preset_a, a.preset_b, vars=user_vars,
            project=a.project, file=a.template, use_project_vars=a.from_project,
        )
        if a.out:
            out_p = Path(a.out).resolve()
            _check_out_guard(out_p, (a.template, a.vars_file))
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if a.text:
                out_p.write_text(_format_diff_text(d), "utf8")
            else:
                out_p.write_text(json.dumps(d, ensure_ascii=False, indent=2), "utf8")
            d["saved"] = str(out_p)
        if a.text and not a.out:
            print(_format_diff_text(d), end="")
            return None
        return d
    if act == "matrix":
        user_vars = _parse_cli_vars(a)
        m = matrix_presets(
            a.id, vars=user_vars, project=a.project,
            file=a.template, use_project_vars=a.from_project, check=a.check,
        )
        if a.out:
            out_p = Path(a.out).resolve()
            _check_out_guard(out_p, (a.template, a.vars_file))
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if a.text:
                out_p.write_text(_format_matrix_text(m), "utf8")
            else:
                out_p.write_text(json.dumps(m, ensure_ascii=False, indent=2), "utf8")
            m["saved"] = str(out_p)
        if a.text and not a.out:
            print(_format_matrix_text(m), end="")
            return None
        return m
    if act == "bundle":
        user_vars = _parse_cli_vars(a)
        preset_map = {}
        if a.preset_map:
            try:
                preset_map = json.loads(a.preset_map)
            except json.JSONDecodeError as e:
                raise PromptError(f"--preset-map の JSON が不正です: {e}") from e
        return bundle_project(
            a.project, a.out_dir, templates=a.templates or None,
            preset_map=preset_map, vars=user_vars, check=a.check, force=a.force,
        )
    if act == "verify-draft":
        payload = _read_json(a.file)
        return verify_draft(a.template_id, a.key, payload)
    if act == "apply-draft":
        return apply_draft(
            a.project, a.template_id, a.draft_file,
            key=a.key, dry_run=a.dry_run, backup_dir=a.backup_dir, force=a.force,
        )
    if act == "catalog":
        res = build_catalog_html(project=a.project, out_path=a.out)
        return dict(
            saved=res["saved"],
            total_templates=res["total_templates"],
            total_presets=res["total_presets"],
        )
    raise PromptError(f"未知の操作: {act}")


def register(add):
    x = add("prompt", command, "完全自動化しない領域のプロンプトテンプレートを一覧・検証・生成", False)
    sub = x.add_subparsers(dest="prompt_cmd", required=True)
    p_list = sub.add_parser("list", help="テンプレート一覧")
    p_list.add_argument("--project", help="作品フォルダ（<project>/prompts/*.json を優先表示）")
    p_show = sub.add_parser("show", help="テンプレート定義を表示")
    p_show.add_argument("id")
    p_show.add_argument("--project")
    p_show.add_argument("--template", help="明示テンプレートJSONパス")
    p_val = sub.add_parser("validate", help="テンプレートJSONを検証")
    p_val.add_argument("file", nargs="?", help="検証するテンプレートJSONパス")
    p_val.add_argument("--all", action="store_true", help="組み込み＋作品別テンプレートを全件検証")
    p_val.add_argument("--project", help="--all 時に作品別上書きを含めるフォルダ")
    p_init = sub.add_parser("init", help="作品フォルダに <project>/prompts/<id>.json の雛形を作成")
    p_init.add_argument("project", help="作品フォルダ")
    p_init.add_argument("ids", nargs="*", help="配置するテンプレートID（省略時は全件）")
    p_init.add_argument("--force", action="store_true", help="既存テンプレートを上書き")
    p_ren = sub.add_parser("render", help="テンプレートからプロンプトを生成")
    p_ren.add_argument("id")
    p_ren.add_argument("--preset", help="切り替えるプリセット名")
    p_ren.add_argument("--vars", help="変数JSON文字列")
    p_ren.add_argument("--vars-file", help="変数JSONファイル")
    p_ren.add_argument("--project", help="作品フォルダ（<project>/prompts/*.json 優先）")
    p_ren.add_argument("--template", help="明示テンプレートJSONパス")
    p_ren.add_argument("--only", help="出力キーを1つに絞る")
    p_ren.add_argument("--emit-json", help="指定出力キーをJSON検証して抽出（--out時は純粋JSONを保存）")
    p_ren.add_argument("--check", action="store_true", help="出力JSONを実エンジン検証器で検査してから保存")
    p_ren.add_argument("--out", help="出力ファイルパス（入力とは別パス）")
    p_ren.add_argument("--text", action="store_true", help="人間向けテキスト形式で出力")
    p_fp = sub.add_parser("from-project", help="作品設定から事実変数を自動抽出してプロンプトを生成")
    p_fp.add_argument("project", help="作品フォルダ（project.json を読取専用で参照）")
    p_fp.add_argument("id", help="テンプレートID")
    p_fp.add_argument("--preset", help="切り替えるプリセット名")
    p_fp.add_argument("--vars", help="上書き変数JSON文字列")
    p_fp.add_argument("--vars-file", help="上書き変数JSONファイル")
    p_fp.add_argument("--template", help="明示テンプレートJSONパス")
    p_fp.add_argument("--only", help="出力キーを1つに絞る")
    p_fp.add_argument("--emit-json", help="指定出力キーをJSON検証して抽出（--out時は純粋JSONを保存）")
    p_fp.add_argument("--check", action="store_true", help="出力JSONを実エンジン検証器で検査してから保存")
    p_fp.add_argument("--out", help="出力ファイルパス（入力とは別パス）")
    p_fp.add_argument("--text", action="store_true", help="人間向けテキスト形式で出力")
    p_diff = sub.add_parser("diff", help="同一テンプレートの2プリセット間の変数・出力差分を比較")
    p_diff.add_argument("id", help="テンプレートID")
    p_diff.add_argument("preset_a", help="比較元プリセット名")
    p_diff.add_argument("preset_b", help="比較先プリセット名")
    p_diff.add_argument("--vars", help="共通変数JSON文字列")
    p_diff.add_argument("--vars-file", help="共通変数JSONファイル")
    p_diff.add_argument("--project", help="作品フォルダ")
    p_diff.add_argument("--from-project", action="store_true", help="作品設定から事実変数を抽出して比較")
    p_diff.add_argument("--template", help="明示テンプレートJSONパス")
    p_diff.add_argument("--out", help="出力ファイルパス（入力とは別パス）")
    p_diff.add_argument("--text", action="store_true", help="人間向けテキスト形式で出力")
    p_mat = sub.add_parser("matrix", help="対象テンプレートの全プリセットを一括展開し変数比較表を表示")
    p_mat.add_argument("id", help="テンプレートID")
    p_mat.add_argument("--vars", help="共通変数JSON文字列")
    p_mat.add_argument("--vars-file", help="共通変数JSONファイル")
    p_mat.add_argument("--project", help="作品フォルダ")
    p_mat.add_argument("--from-project", action="store_true", help="作品設定から事実変数を抽出して比較")
    p_mat.add_argument("--template", help="明示テンプレートJSONパス")
    p_mat.add_argument("--check", action="store_true", help="各プリセットの出力JSONを実エンジン検証器で検査")
    p_mat.add_argument("--out", help="出力ファイルパス（入力とは別パス）")
    p_mat.add_argument("--text", action="store_true", help="Markdown 比較表形式で出力")
    p_bun = sub.add_parser("bundle", help="作品向けに複数テンプレートを一括展開し .md / drafts/*.json / manifest.json を生成")
    p_bun.add_argument("project", help="作品フォルダ")
    p_bun.add_argument("--out-dir", required=True, help="バンドル出力フォルダ（作品フォルダとは別パス）")
    p_bun.add_argument("--templates", nargs="*", help="対象テンプレートID（省略時は既定7領域）")
    p_bun.add_argument("--preset-map", help="テンプレートID→プリセット名のJSON文字列")
    p_bun.add_argument("--vars", help="共通上書き変数JSON文字列")
    p_bun.add_argument("--vars-file", help="共通上書き変数JSONファイル")
    p_bun.add_argument("--check", action="store_true", help="生成ドラフトJSONを実エンジン検証器で検査して保存")
    p_bun.add_argument("--force", action="store_true", help="既存 manifest.json を上書き")
    p_vd = sub.add_parser("verify-draft", help="手編集後のドラフトJSONファイルを実エンジン検証器で単体検査")
    p_vd.add_argument("template_id", help="テンプレートID")
    p_vd.add_argument("file", help="検証するドラフトJSONファイル")
    p_vd.add_argument("--key", help="出力キー名（対象テンプレートに検証キーが1つなら省略可）")
    p_ad = sub.add_parser("apply-draft", help="検証済みドラフトJSONを作品設定ファイルへ安全に適用")
    p_ad.add_argument("project", help="作品フォルダ")
    p_ad.add_argument("template_id", help="テンプレートID")
    p_ad.add_argument("draft_file", help="適用するドラフトJSONファイル")
    p_ad.add_argument("--key", help="出力キー名（対象テンプレートに検証キーが1つなら省略可）")
    p_ad.add_argument("--dry-run", action="store_true", help="書き込まず差分と検証結果のみ返す")
    p_ad.add_argument("--backup-dir", help="上書き時のバックアップ保存先（省略時は <project>/.prompt_backups）")
    p_ad.add_argument("--force", action="store_true", help="既存ファイルをバックアップして上書き")
    p_cat = sub.add_parser("catalog", help="自己完結の対話型HTMLカタログを生成")
    p_cat.add_argument("--out", required=True, help="出力HTMLファイルパス")
    p_cat.add_argument("--project", help="作品別上書きテンプレートを含める作品フォルダ")
    return x


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(prog="halo.prompts", description="プロンプトテンプレート管理・生成")
    sub = p.add_subparsers(dest="cmd", required=True)
    def add(n, f, h, project=True):
        x = sub.add_parser(n, help=h)
        x.set_defaults(f=f)
        return x
    register(add)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    a = p.parse_args(["prompt", *raw_argv])
    try:
        r = a.f(a)
    except (PromptError, ValueError, KeyError, OSError, RuntimeError) as e:
        print(json.dumps(dict(ok=False, executed=False, checked=False, scope="none", quality="未確認", error=str(e)), ensure_ascii=False, indent=1))
        return 1
    if r is not None:
        r = dict(ok=True, executed=True, checked=False, scope="none", quality="未確認") | r
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
