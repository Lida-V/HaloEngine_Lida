# Copyright (c) 2026 Lida
"""初版リリース直前総合ゲート（非破壊・OS非依存・標準ライブラリ中心）。

技術自動検証（法的ファイル・release_audit・ライセンス判定・マニフェスト保護・
パッチ生成セルフテスト・PC環境プロファイル14件・4層シム方針・任意で主要回帰試験）と、
公開前に人手が確定する手動ブロッカー（FANBOX_URL差し替え・EULA未記入項目・
配布ZIP文面・各OS実機/リダ最終確認）を1コマンドで一括検査する。

    python -B -m halo.release_gate
    python -B -m halo.release_gate --json
    python -B -m halo.release_gate --run-tests
    python -B -m halo.release_gate --strict   # 未確定の手動ブロッカーがあれば終了コード 2
"""
import argparse
import fnmatch
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EULA_PLACEHOLDERS = (
    "<販売者名・事業者名>",
    "<連絡先>",
    "<管轄裁判所>",
    "<サポート・返金条件>",
    "<個人・法人支援プラン金額>",
    "<個人・法人商用価格>",
)
SUITE_TESTS = (
    "tests/eng_license.py",
    "tests/eng_booth_patch.py",
    "tests/eng_profile.py",
    "tests/eng_sim_policy.py",
    "tests/eng_film_studio.py",
)


def _check(check_id, label, status, detail="", **extra):
    row = dict(id=check_id, label=label, status=status, ok=(status in ("pass", "skip")), detail=detail)
    row.update(extra)
    return row


def _check_legal_files(root):
    lic = root / "LICENSE"
    tp = root / "THIRD_PARTY_LICENSES.txt"
    issues = []
    if not lic.is_file() or not lic.read_text("utf8", errors="ignore").strip():
        issues.append("LICENSE が欠落または空です")
    else:
        txt = lic.read_text("utf8", errors="ignore")
        if "FANBOX" not in txt:
            issues.append("LICENSE に FANBOX 支援特典方針の記載がありません")
        if "v2.0" not in txt:
            issues.append("LICENSE に v2.0 以降の更新ライセンス方針の記載がありません")
        if "作品制作" not in txt:
            issues.append("LICENSE に作品制作の商用利用方針の記載がありません")
        if "独自ツール" not in txt or "組み込" not in txt:
            issues.append("LICENSE に独自ツール組込利用の商用方針の記載がありません")
        if "出典" not in txt:
            issues.append("LICENSE に組込ツール開発時の出典記載義務がありません")
        if "派生物" not in txt or "derivative" not in txt.lower():
            issues.append("LICENSE にツール組み込みによる派生物の出典記載義務がありません")
        if "不要" not in txt or "not required" not in txt.lower():
            issues.append("LICENSE に制作作品への出典記載不要の明記がありません")
        if "再配布" not in txt and "転売" not in txt:
            issues.append("LICENSE にエンジン本体そのままの再配布・転売禁止条項の記載がありません")
        if "リダ" not in txt or "キャラクター名" not in txt:
            issues.append("LICENSE にリダ使用時のキャラクター名明記義務がありません")
        if "開発者が禁止と認めた" not in txt:
            issues.append("LICENSE に「その他、開発者が禁止と認めたもの」の包括禁止条項がありません")
    if not tp.is_file() or not tp.read_text("utf8", errors="ignore").strip():
        issues.append("THIRD_PARTY_LICENSES.txt が欠落または空です")
    if issues:
        return _check("legal_files", "法的ファイル確認（LICENSE / THIRD_PARTY_LICENSES）", "fail", " / ".join(issues))
    return _check("legal_files", "法的ファイル確認（LICENSE / THIRD_PARTY_LICENSES）", "pass", "FANBOX支援特典・作品制作/独自ツール組込商用可・組込/派生物出典義務・制作作品出典不要・本体転売禁止・リダ名明記義務・包括禁止条項・v2.0更新方針・第三者表記を確認")


def _check_release_audit(root):
    try:
        from . import release_audit
        res = release_audit.audit_directory(root, mode="workspace", require_legal=True)
    except Exception as exc:
        return _check("release_audit", "配布ホワイトリスト監査（release_audit）", "fail", f"{type(exc).__name__}: {exc}")
    issues = []
    if not res.get("ok"):
        issues.append("ok=False")
    non_comm_val = res.get("non_commercial_content", 0)
    non_comm = len(non_comm_val) if isinstance(non_comm_val, (list, tuple, set)) else int(non_comm_val or 0)
    missing_notices = res.get("missing_notices", 0)
    mc = len(missing_notices) if isinstance(missing_notices, (list, tuple, set)) else int(missing_notices or 0)
    if non_comm:
        issues.append(f"non_commercial_content={non_comm}")
    if mc:
        issues.append(f"missing_notices={mc}")
    if issues:
        return _check("release_audit", "配布ホワイトリスト監査（release_audit）", "fail", " / ".join(issues))
    counts = res.get("counts", {})
    detail = (
        f"allow={counts.get('allow', 0)} / review={counts.get('review_required', 0)} "
        f"/ non_commercial=0 / missing_notices=0"
    )
    return _check("release_audit", "配布ホワイトリスト監査（release_audit）", "pass", detail)


def _check_license_system():
    try:
        from . import license as lic
        with TemporaryDirectory() as td:
            for lang, term in (("ja", "1回の支援"), ("en", "a single contribution")):
                st_free = lic.status(root=td, version="1.0.0", lang=lang)
                if not (st_free["state"] == "non_commercial" and "FANBOX" in st_free["notice"] and term in st_free["notice"]):
                    return _check("license_system", "商用ライセンス判定（非商用 / v1 / v2更新）", "fail", f"非商用判定が不正 ({lang})")
            for plan in ("personal", "corporate"):
                (Path(td) / lic.PATCH_NAME).write_text(
                    json.dumps({"product": lic.PRODUCT, "major": 1, "plan": plan}), encoding="utf8"
                )
                st_v1 = lic.status(root=td, version="1.2.0")
                if not (st_v1["commercial"] and st_v1["notice"] == "" and st_v1["plan"] == plan):
                    return _check("license_system", "商用ライセンス判定（非商用 / v1 / v2更新）", "fail", f"v1 {plan} 判定が不正: {st_v1}")
            st_v2 = lic.status(root=td, version="2.0.0")
            if st_v2["state"] != "upgrade_required" or st_v2["commercial"]:
                return _check("license_system", "商用ライセンス判定（非商用 / v1 / v2更新）", "fail", f"v2判定が不正: {st_v2}")
    except Exception as exc:
        return _check("license_system", "商用ライセンス判定（非商用 / v1 / v2更新）", "fail", f"{type(exc).__name__}: {exc}")
    return _check("license_system", "商用ライセンス判定（非商用 / v1 / v2更新）", "pass", "非商用FANBOX案内・v1個人/法人解放・v2更新案内を確認")


def _check_manifest_guard(root):
    manifest_path = root / "assets/release_manifest.json"
    if not manifest_path.is_file():
        return _check("license_manifest_guard", "配布マニフェスト保護設定", "fail", "assets/release_manifest.json が見つかりません")
    try:
        manifest = json.loads(manifest_path.read_text("utf8"))
    except (OSError, ValueError) as exc:
        return _check("license_manifest_guard", "配布マニフェスト保護設定", "fail", f"読込失敗: {exc}")
    issues = []
    deny_globs = manifest.get("deny_globs", [])
    allow_globs = manifest.get("allow_globs", [])
    req_legal = set(manifest.get("required_legal_files", []))
    if not any(fnmatch.fnmatch("halo_license.json", pat) for pat in deny_globs):
        issues.append("halo_license.json が deny_globs に未登録")
    for req in ("LICENSE", "THIRD_PARTY_LICENSES.txt"):
        if req not in req_legal:
            issues.append(f"{req} が required_legal_files に未登録")
    if any(fnmatch.fnmatch("tools/make_booth_patch.py", pat) for pat in allow_globs):
        issues.append("tools/make_booth_patch.py が allow_globs に一致しています")
    if issues:
        return _check("license_manifest_guard", "配布マニフェスト保護設定", "fail", " / ".join(issues))
    return _check("license_manifest_guard", "配布マニフェスト保護設定", "pass", "ライセンスパッチ除外・必須法的ファイル・開発ツール除外を確認")


def _check_patch_tool(root):
    tool_path = root / "tools/make_booth_patch.py"
    if not tool_path.is_file():
        return _check("patch_tool_selftest", "FANBOXパッチZIP生成セルフ検証", "skip", "開発ツール非同梱環境のためスキップ")
    try:
        import importlib.util
        from . import license as lic
        spec = importlib.util.spec_from_file_location("_halo_gate_patch_tool", str(tool_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with TemporaryDirectory() as td:
            for plan in ("personal", "corporate"):
                res = mod.build_patch_zip(td, plan, major=1)
                zp = Path(res["path"])
                with zipfile.ZipFile(zp, "r") as zf:
                    guide = zf.read("導入手順.txt").decode("utf-8-sig")
                    if "FANBOX" not in guide or "1回の支援" not in guide or "BOOTH" in guide:
                        return _check("patch_tool_selftest", "FANBOXパッチZIP生成セルフ検証", "fail", f"{plan} 導入手順.txt の文面が不正")
                    ex_dir = Path(td) / f"ex_{plan}"
                    zf.extractall(ex_dir)
                st = lic.status(root=ex_dir, version="1.0.0")
                if not st["commercial"]:
                    return _check("patch_tool_selftest", "FANBOXパッチZIP生成セルフ検証", "fail", f"{plan} 展開後に商用状態になりません")
    except Exception as exc:
        return _check("patch_tool_selftest", "FANBOXパッチZIP生成セルフ検証", "fail", f"{type(exc).__name__}: {exc}")
    return _check("patch_tool_selftest", "FANBOXパッチZIP生成セルフ検証", "pass", "personal / corporate v1 ZIP の生成・FANBOX文面・展開判定を確認")


def _check_profile_and_guide():
    try:
        from .core import profile
        hw = profile.probe_hardware()
        caps = profile.probe_capabilities()
        prof = profile.recommend(hw, caps)
        guide = prof.get("install_guide", [])
        if prof.get("tier") not in profile.TIERS or len(guide) != 14:
            return _check("profile_and_guide", "PC環境プロファイル＆外部ツール自動検知（14件）", "fail", f"tier={prof.get('tier')} guide={len(guide)}")
        llm = next((x for x in guide if x["id"] == "local_llm"), None)
        if llm is None or llm["status"] != "optional":
            return _check("profile_and_guide", "PC環境プロファイル＆外部ツール自動検知（14件）", "fail", "local_llm の状態が optional ではありません")
        ready = sum(1 for x in guide if x["status"] == "ready")
        return _check(
            "profile_and_guide",
            "PC環境プロファイル＆外部ツール自動検知（14件）",
            "pass",
            f"tier={prof['tier']} / 導入済 {ready}/14 / local_llm=optional",
        )
    except Exception as exc:
        return _check("profile_and_guide", "PC環境プロファイル＆外部ツール自動検知（14件）", "fail", f"{type(exc).__name__}: {exc}")


def _check_sim_policy():
    try:
        import numpy as np
        from .core import sim_policy
        policy = sim_policy.resolve(
            mode="auto",
            purpose="film",
            style="kimono",
            profile=dict(tier="high", hardware={}, tools={}),
        )
        if policy.get("effective_mode") not in sim_policy.CONCRETE_MODES or len(sim_policy.CHARACTER_STYLES) != 6:
            return _check("sim_policy", "4層シミュレーション方針・カット物理キャッシュ", "fail", f"不正な方針: {policy}")
        with TemporaryDirectory() as td:
            key = sim_policy.cut_key(character="gate", motion="idle", style="kimono", sim_mode=policy["effective_mode"])
            sim_policy.save_cut(key, {"pos": np.zeros((2, 3), dtype=np.float32)}, meta={"ok": True}, cache_dir=td)
            loaded = sim_policy.load_cut(key, cache_dir=td)
            if loaded is None or loaded["arrays"]["pos"].shape != (2, 3):
                return _check("sim_policy", "4層シミュレーション方針・カット物理キャッシュ", "fail", "CutSimCache 往復失敗")
        return _check("sim_policy", "4層シミュレーション方針・カット物理キャッシュ", "pass", f"mode={policy['effective_mode']} / 6スタイル / キャッシュ往復OK")
    except Exception as exc:
        return _check("sim_policy", "4層シミュレーション方針・カット物理キャッシュ", "fail", f"{type(exc).__name__}: {exc}")


def _check_suite_tests(root):
    results = []
    failed = []
    for rel in SUITE_TESTS:
        tp = root / rel
        if not tp.is_file():
            results.append(dict(test=rel, status="skip"))
            continue
        r = subprocess.run(
            [sys.executable, "-B", str(tp)],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=180,
        )
        ok = (r.returncode == 0)
        results.append(dict(test=rel, status="pass" if ok else "fail", returncode=r.returncode))
        if not ok:
            failed.append(f"{rel}(RC={r.returncode})")
    if failed:
        return _check("suite_tests", "主要回帰試験（5本）", "fail", "失敗: " + ", ".join(failed), tests=results)
    if all(x["status"] == "skip" for x in results):
        return _check("suite_tests", "主要回帰試験（5本）", "skip", "試験ファイルなし", tests=results)
    ran = sum(1 for x in results if x["status"] == "pass")
    return _check("suite_tests", "主要回帰試験（5本）", "pass", f"{ran}/{len(SUITE_TESTS)} 本合格", tests=results)


def _check_external_project_policy(root):
    from tempfile import TemporaryDirectory
    from unittest import mock
    import os
    from .core import projects
    try:
        with TemporaryDirectory() as td:
            eng = Path(td) / "engine"
            ext = Path(td) / "user_projects"
            eng.mkdir(parents=True, exist_ok=True)
            (eng / "release.json").write_text("{}", encoding="utf8")
            with mock.patch.dict(
                os.environ,
                {
                    projects.ENV_RELEASE_MODE: "",
                    projects.ENV_PROJECTS_DIR: str(ext),
                    projects.ENV_ALLOW_INTERNAL: "",
                },
                clear=False,
            ):
                if not projects.is_release_mode(eng):
                    return _check("external_project_policy", "外部プロジェクト保存方針", "fail", "release.json 検出失敗")
                resolved = projects.resolve_new_project_dir("sample_user", root=eng)
                if projects.is_inside_engine(resolved, eng) or resolved != (ext / "sample_user").resolve(strict=False):
                    return _check("external_project_policy", "外部プロジェクト保存方針", "fail", f"解決先不正: {resolved}")
                try:
                    projects.guard_new_project_path(eng / "projects" / "ng", root=eng)
                except ValueError:
                    pass
                else:
                    return _check("external_project_policy", "外部プロジェクト保存方針", "fail", "エンジン内部作成が拒否されませんでした")
        return _check(
            "external_project_policy",
            "外部プロジェクト保存方針",
            "pass",
            "リリース版でエンジン内部作成を拒否し、外部保存先（HALO_PROJECTS_DIR / Documents/LidaHaloProjects）へ誘導",
        )
    except Exception as exc:
        return _check("external_project_policy", "外部プロジェクト保存方針", "fail", str(exc))


def run_auto_checks(root=ROOT, *, run_tests=False):
    root = Path(root)
    checks = [
        _check_legal_files(root),
        _check_release_audit(root),
        _check_license_system(),
        _check_manifest_guard(root),
        _check_patch_tool(root),
        _check_profile_and_guide(),
        _check_sim_policy(),
        _check_external_project_policy(root),
    ]
    if run_tests:
        checks.append(_check_suite_tests(root))
    return checks


def check_manual_blockers(root=ROOT):
    """公開前に人手が確定する項目を検知する。"""
    root = Path(root)
    blockers = []

    # 1. FANBOX_URL
    try:
        from . import license as lic
        url = lic.fanbox_url()
        if url.rstrip("/") == "https://www.fanbox.cc":
            blockers.append(dict(
                id="fanbox_url",
                label="FANBOX 支援ページ URL の差し替え",
                status="pending",
                detail=f"現在は既定プレースホルダ（{url}）。halo/license.py の FANBOX_URL または HALO_FANBOX_URL を設定してください。",
            ))
        else:
            blockers.append(dict(
                id="fanbox_url",
                label="FANBOX 支援ページ URL の差し替え",
                status="ready",
                detail=f"設定済み: {url}",
            ))
    except Exception as exc:
        blockers.append(dict(
            id="fanbox_url",
            label="FANBOX 支援ページ URL の差し替え",
            status="pending",
            detail=f"確認エラー: {exc}",
        ))

    # 2. EULA placeholders
    eula = root / "docs/商用ライセンス草案_EULA.md"
    if eula.is_file():
        txt = eula.read_text("utf8", errors="ignore")
        left = [ph for ph in EULA_PLACEHOLDERS if ph in txt]
        if left:
            blockers.append(dict(
                id="eula_placeholders",
                label="商用ライセンス草案（EULA）の未記入項目確定",
                status="pending",
                remaining=left,
                detail="未記入: " + " / ".join(left),
            ))
        else:
            blockers.append(dict(
                id="eula_placeholders",
                label="商用ライセンス草案（EULA）の未記入項目確定",
                status="ready",
                remaining=[],
                detail="プレースホルダ残存なし",
            ))
    else:
        blockers.append(dict(
            id="eula_placeholders",
            label="商用ライセンス草案（EULA）の未記入項目確定",
            status="info",
            remaining=[],
            detail="docs/商用ライセンス草案_EULA.md は配布対象外のため未配置",
        ))

    # 3. work/BoothRelease ZIP 文面（参考情報）
    br = root / "work/BoothRelease"
    if br.is_dir():
        zips = sorted(br.glob("*.zip"))
        bad = []
        for zp in zips:
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    guide = zf.read("導入手順.txt").decode("utf-8-sig", errors="ignore")
                if "FANBOX" not in guide or "BOOTH" in guide:
                    bad.append(zp.name)
            except Exception:
                bad.append(zp.name)
        if not zips:
            blockers.append(dict(
                id="booth_release_zips",
                label="FANBOX 支援特典パッチ ZIP（work/BoothRelease）",
                status="info",
                detail="未生成。生成コマンド: python -B tools/make_booth_patch.py --out work/BoothRelease --major 1 --all",
            ))
        elif bad:
            blockers.append(dict(
                id="booth_release_zips",
                label="FANBOX 支援特典パッチ ZIP（work/BoothRelease）",
                status="pending",
                detail="旧文面または破損ZIPあり: " + ", ".join(bad) + "（--overwrite で再生成してください）",
            ))
        else:
            blockers.append(dict(
                id="booth_release_zips",
                label="FANBOX 支援特典パッチ ZIP（work/BoothRelease）",
                status="ready",
                detail=f"{len(zips)}本確認（FANBOX文面・BOOTH残存なし）",
            ))
    else:
        blockers.append(dict(
            id="booth_release_zips",
            label="FANBOX 支援特典パッチ ZIP（work/BoothRelease）",
            status="info",
            detail="未生成。生成コマンド: python -B tools/make_booth_patch.py --out work/BoothRelease --major 1 --all",
        ))

    # 4. 外部実機・最終承認（常時 manual）
    blockers.append(dict(
        id="external_signoff",
        label="各OS配布候補の通し確認・収録見本リダ最終確認・署名要否・公開承認",
        status="manual",
        detail="同一配布候補での Windows / Linux / macOS 通し確認、見本リダの見た目承認、Windows コード署名判断、公開 ZIP SHA-256 確定。",
    ))

    return blockers


def evaluate(root=ROOT, *, run_tests=False):
    root = Path(root)
    auto = run_auto_checks(root, run_tests=run_tests)
    manual = check_manual_blockers(root)
    auto_pass = sum(1 for c in auto if c["status"] == "pass")
    auto_fail = sum(1 for c in auto if c["status"] == "fail")
    auto_skip = sum(1 for c in auto if c["status"] == "skip")
    pending = [b["id"] for b in manual if b["status"] == "pending"]
    ok = (auto_fail == 0)
    ready_public = ok and not pending

    next_actions = []
    if auto_fail:
        for c in auto:
            if c["status"] == "fail":
                next_actions.append(f"[修正必須] {c['label']}: {c['detail']}")
    if "fanbox_url" in pending:
        next_actions.append("halo/license.py の FANBOX_URL（または環境変数 HALO_FANBOX_URL）を実 URL へ差し替える")
    if "eula_placeholders" in pending:
        next_actions.append("docs/商用ライセンス草案_EULA.md の未記入プレースホルダを確定する")
    if "booth_release_zips" in pending:
        next_actions.append("python -B tools/make_booth_patch.py --out work/BoothRelease --major 1 --all --overwrite を実行する")
    next_actions.append("同一配布候補での各OS通し確認・見本リダ最終確認・署名要否・公開承認を行う")

    return dict(
        ok=ok,
        ready_for_public_release=ready_public,
        root=str(root),
        auto_checks=auto,
        manual_blockers=manual,
        pending_manual=pending,
        summary=dict(
            auto_total=len(auto),
            auto_pass=auto_pass,
            auto_fail=auto_fail,
            auto_skip=auto_skip,
            manual_pending=len(pending),
        ),
        next_actions=next_actions,
    )


def format_report(result):
    s = result["summary"]
    head = "合格" if result["ok"] else "要修正"
    pub = "公開可（手動確定完了）" if result["ready_for_public_release"] else f"公開前確認待ち（未確定 {s['manual_pending']}件）"
    lines = [
        f"=== LidaHaloEngine 初版リリース直前総合ゲート [{head} / {pub}] ===",
        f"自動検証 : pass={s['auto_pass']} / fail={s['auto_fail']} / skip={s['auto_skip']}（計 {s['auto_total']}件）",
        "",
        "[技術自動チェック]",
    ]
    tag_map = {"pass": "OK", "fail": "NG", "skip": "SKIP", "ready": "完了", "pending": "未確定", "manual": "最終確認", "info": "参考"}
    for c in result["auto_checks"]:
        lines.append(f"  [{tag_map.get(c['status'], c['status'])}] {c['label']} — {c['detail']}")
    lines.append("")
    lines.append("[公開前の手動確定・最終確認]")
    for b in result["manual_blockers"]:
        lines.append(f"  [{tag_map.get(b['status'], b['status'])}] {b['label']} — {b['detail']}")
    if result.get("next_actions"):
        lines.append("")
        lines.append("[次のアクション]")
        for i, act in enumerate(result["next_actions"], 1):
            lines.append(f"  {i}. {act}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="LidaHaloEngine 初版リリース直前総合ゲート検査")
    ap.add_argument("--root", default=str(ROOT), help="検査対象ルートフォルダ")
    ap.add_argument("--json", action="store_true", help="JSON形式で出力する")
    ap.add_argument("--run-tests", action="store_true", help="主要な回帰試験5本も実行する")
    ap.add_argument("--strict", action="store_true", help="未確定の手動ブロッカーが残っていれば終了コード2を返す")
    args = ap.parse_args(argv)

    res = evaluate(Path(args.root), run_tests=args.run_tests)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(format_report(res))
    if not res["ok"]:
        return 1
    if args.strict and res["pending_manual"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
