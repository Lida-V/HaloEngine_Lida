# Copyright (c) 2026-2027 Lida
"""商用ライセンスパッチ（halo_license.json）の状態判定と FANBOX / Tripo 案内。

標準ライブラリと halo.i18n のみで動作する。機能ロックは行わず、状態表示と案内のみを行う。
"""
import json
import os
from pathlib import Path
import sys

from . import i18n

PRODUCT = "LidaHaloEngine"
PATCH_NAME = "halo_license.json"
STORE = "FANBOX"
FANBOX_URL = "https://lida-vt.fanbox.cc/plans"
BOOTH_URL = FANBOX_URL  # 後方互換エイリアス
TRIPO_REGISTER_URL = "https://tripo.pxf.io/c/7830352/3975844/55781?p.invite_code=VQRZ86"
TRIPO_TOPUP_URL = "https://developers.tripo3d.ai/?invite=U2UHUNVKWZ"

PLANS = {
    "personal": "個人商用ライセンス",
    "corporate": "法人商用ライセンス",
}
PLANS_EN = {
    "personal": "Personal Commercial License",
    "corporate": "Corporate Commercial License",
}
PLANS_ZH = {
    "personal": "个人商用许可证",
    "corporate": "企业商用许可证",
}
_ROOT = Path(__file__).resolve().parents[1]

TRIPO_REGISTER_JA = (
    "Tripoのご登録はこちら！\n"
    "500クレジットを獲得できます✨\n"
    "さらに、ProまたはMaxプランの初月料金が60%OFF＋1000APIクレジット付与✨\n"
    f"{TRIPO_REGISTER_URL}"
)
TRIPO_TOPUP_JA = (
    "また、APIクレジットの追加購入はこちらから10% OFFでチャージ可能です！\n"
    f"{TRIPO_TOPUP_URL}"
)
TRIPO_REGISTER_EN = (
    "Sign up for Tripo here!\n"
    "Earn 500 credits!\n"
    "Plus 60% OFF your first month on Pro or Max + 1000 API credits!\n"
    f"{TRIPO_REGISTER_URL}"
)
TRIPO_TOPUP_EN = (
    "Top up additional API credits with 10% OFF here!\n"
    f"{TRIPO_TOPUP_URL}"
)
TRIPO_REGISTER_ZH = (
    "点击此处注册 Tripo！\n"
    "即可获得 500 积分✨\n"
    "此外，Pro 或 Max 方案首月享 60% OFF，并赠送 1000 API 积分✨\n"
    f"{TRIPO_REGISTER_URL}"
)
TRIPO_TOPUP_ZH = (
    "此外，API 积分追加充值点击此处可享 10% OFF 优惠！\n"
    f"{TRIPO_TOPUP_URL}"
)


def fanbox_url():
    """公式 FANBOX 商用ライセンスページの URL を返す（環境変数 HALO_FANBOX_URL / 旧 HALO_BOOTH_URL 対応）。"""
    return (
        (os.environ.get("HALO_FANBOX_URL") or "").strip()
        or (os.environ.get("HALO_BOOTH_URL") or "").strip()
        or FANBOX_URL
    )


def booth_url():
    """後方互換エイリアス（fanbox_url() と同じ URL を返す）。"""
    return fanbox_url()


def engine_major(version=None):
    if version is None:
        from . import __version__
        version = __version__
    head = str(version).strip().split(".", 1)[0]
    try:
        n = int(head)
    except ValueError:
        return 1
    return 1 if n <= 1 else n


def _patch_path(root=None):
    override = (os.environ.get("HALO_LICENSE_PATH") or "").strip()
    if root is None and override:
        return Path(override)
    base = Path(root) if root is not None else _ROOT
    return base / PATCH_NAME


def _resolve_lang(lang=None, root=None):
    if lang is not None:
        norm = i18n.normalize_lang(lang)
        if norm is not None:
            return norm
    return i18n.get_lang(root=root)


def _tripo_info(show, lang):
    if not show:
        return dict(
            show=False,
            register_url=TRIPO_REGISTER_URL,
            topup_url=TRIPO_TOPUP_URL,
            register_text="",
            topup_text="",
            message="",
        )
    if lang == "en":
        reg, top = TRIPO_REGISTER_EN, TRIPO_TOPUP_EN
    elif lang == "zh":
        reg, top = TRIPO_REGISTER_ZH, TRIPO_TOPUP_ZH
    else:
        reg, top = TRIPO_REGISTER_JA, TRIPO_TOPUP_JA
    return dict(
        show=True,
        register_url=TRIPO_REGISTER_URL,
        topup_url=TRIPO_TOPUP_URL,
        register_text=reg,
        topup_text=top,
        message=f"{reg}\n{top}",
    )


def status(root=None, version=None, lang=None):
    """現在の商用ライセンスパッチ状態を返す。"""
    em = engine_major(version)
    url = fanbox_url()
    cur_lang = _resolve_lang(lang=lang, root=root)
    path = _patch_path(root)
    tripo_on = _tripo_info(True, cur_lang)
    if cur_lang == "en":
        free_badge = "Free (Non-Commercial)"
        free_notice = (
            f"[{PRODUCT}] Running in free non-commercial mode. "
            f"For commercial use, obtain a Personal or Corporate Commercial License (v{em}.x included) with a single contribution on {STORE}. {url}\n"
            f"{tripo_on['message']}"
        )
    elif cur_lang == "zh":
        free_badge = "免费版（非商用）"
        free_notice = (
            f"[{PRODUCT}] 当前以免费非商用模式运行。"
            f"如需商用，请在官方 {STORE} 单次支持即可获取个人/企业商用许可证（含 v{em}.x 更新）。{url}\n"
            f"{tripo_on['message']}"
        )
    else:
        free_badge = "非商用版"
        free_notice = (
            f"[{PRODUCT}] 非商用版として起動中。"
            f"商用ライセンス（個人/法人・v{em}.x込み）は公式 {STORE} で1回の支援で取得できます。{url}\n"
            f"{tripo_on['message']}"
        )
    base = dict(
        state="non_commercial",
        commercial=False,
        plan=None,
        plan_label=None,
        engine_major=em,
        patch_major=None,
        patch_path=str(path),
        store=STORE,
        fanbox_url=url,
        booth_url=url,
        lang=cur_lang,
        badge=free_badge,
        tripo=tripo_on,
        notice=free_notice,
    )
    if not path.is_file():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeDecodeError):
        return base
    if not isinstance(data, dict):
        return base
    plan = data.get("plan")
    major = data.get("major")
    if (
        data.get("product") != PRODUCT
        or plan not in PLANS
        or type(major) is not int
        or major < 1
    ):
        return base
    if cur_lang == "en":
        label = PLANS_EN[plan]
    elif cur_lang == "zh":
        label = PLANS_ZH[plan]
    else:
        label = PLANS[plan]
    if major >= em:
        badge = f"{label} (v{major}.x)" if cur_lang == "en" else f"{label}（v{major}.x）"
        return dict(
            base,
            state="commercial",
            commercial=True,
            plan=plan,
            plan_label=label,
            patch_major=major,
            badge=badge,
            tripo=_tripo_info(False, cur_lang),
            notice="",
        )
    if cur_lang == "en":
        up_badge = f"v{em} Upgrade License Notice"
        up_notice = (
            f"[{PRODUCT}] Applied v{major} commercial license does not cover v{em}. "
            f"Please obtain an upgrade license on {STORE}: {url}\n"
            f"{tripo_on['message']}"
        )
    elif cur_lang == "zh":
        up_badge = f"v{em} 升级许可证通知"
        up_notice = (
            f"[{PRODUCT}] 当前已应用的 v{major} 商用许可证不适用于 v{em}。"
            f"请在官方 {STORE} 获取升级许可证：{url}\n"
            f"{tripo_on['message']}"
        )
    else:
        up_badge = f"v{em} 更新ライセンス案内"
        up_notice = (
            f"[{PRODUCT}] 適用済みの v{major} 商用ライセンスは v{em} には非対応です。"
            f"公式 {STORE} で更新ライセンスをご購入ください: {url}\n"
            f"{tripo_on['message']}"
        )
    return dict(
        base,
        state="upgrade_required",
        commercial=False,
        plan=plan,
        plan_label=label,
        patch_major=major,
        badge=up_badge,
        tripo=tripo_on,
        notice=up_notice,
    )


def notify_startup(argv=None, stream=None, root=None, version=None, lang=None):
    """対話起動時（または HALO_LICENSE_NOTICE=1）に stderr へ FANBOX / Tripo 案内を表示する。"""
    if argv and list(argv)[:1] == ["license"]:
        return False
    env = os.environ.get("HALO_LICENSE_NOTICE", "").strip()
    if env == "0":
        return False
    out = sys.stderr if stream is None else stream
    is_tty = False
    try:
        is_tty = bool(out.isatty())
    except Exception:
        is_tty = False
    if env != "1" and not is_tty:
        return False
    st = status(root=root, version=version, lang=lang)
    if st["commercial"] or not st["notice"]:
        return False
    print(st["notice"], file=out)
    return True
