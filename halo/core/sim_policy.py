# Copyright (c) 2026 Lida
"""シミュレーション全般の4層最適化・柔軟切替ポリシー。

第0層: モデリング時ベイク（実行時負荷0で造形品質を確保）
第1層: 事前計算再生（フリップブック / 記録済み破壊 / カット物理キャッシュ）
第2層: ハイブリッド（事前合成＋予算上限付き実時間追従）
第3層: リアルタイム / フル計算（決めカット・対話場面のみ。既定オフ）

PCスペック（halo.core.profile）・用途（modeling / film / game）・
キャラクターデザイン類型（6種）・カメラ距離／画面占有率（Sim LOD）・
カメラ不変のカット物理キャッシュを組み合わせて柔軟に使い分ける。

    python -B -m halo.core.sim_policy --purpose film --style kimono
    python -B -m halo.core.sim_policy --purpose game --distance 15 --json
    python -B -m halo.core.sim_policy --list-styles
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
MODES = ("off", "bake", "hybrid", "live", "auto")
CONCRETE_MODES = ("off", "bake", "hybrid", "live")
PURPOSES = ("modeling", "film", "game")
CACHE_DIR = ROOT / "work/cache/sim_cuts"

# halo/move/sway.py の FEEL 基準値と整合させた参照テーブル（sway.py を編集せずに利用）
_BASE_FEEL = {
    "hair": dict(back=14.0, air=5.0, ride=0.80, r=0.012, link=0.12, bend=34.0, wind=1.7, gravity=1.0),
    "skirt": dict(back=42.0, air=6.5, ride=0.85, r=0.012, link=0.30, bend=70.0, wind=1.5, gravity=1.0),
    "ribbon": dict(back=8.0, air=8.5, ride=0.65, r=0.007, link=0.08, bend=65.0, wind=3.6, gravity=0.45),
    "cape": dict(back=18.0, air=6.0, ride=0.72, r=0.014, link=0.42, bend=68.0, wind=2.4, gravity=1.15),
    "sleeve": dict(back=28.0, air=6.2, ride=0.88, r=0.012, link=0.22, bend=55.0, wind=1.4, gravity=0.95),
    "cloth": dict(back=24.0, air=6.0, ride=0.80, r=0.012, link=0.26, bend=60.0, wind=1.8, gravity=1.0),
    "accessory": dict(back=65.0, air=3.5, ride=0.90, r=0.010, link=0.04, bend=38.0, wind=0.6, gravity=1.45),
}

# キャラクターデザイン類型プリセット（6種）
CHARACTER_STYLES = {
    "anime_light": {
        "label": "アニメ調・軽やか衣装",
        "description": "描きしわ・戻り早めの軽い揺れ・AnimeFX高親和の標準アニメ設定",
        "modeling_bake": dict(rest_relax=0.6, flesh_volume=0.7, wear_press=0.8, wrinkle_bake=1.0, drape_strength=0.45),
        "feel_scale": {
            "hair": dict(back=1.15, air=1.1, wind=1.15, gravity=0.9),
            "skirt": dict(back=1.1, air=1.15, wind=1.2, gravity=0.85, bend=0.92),
            "ribbon": dict(back=0.95, air=1.0, wind=1.25, gravity=0.85),
            "cloth": dict(back=1.1, air=1.05, wind=1.1, gravity=0.9),
        },
        "softbody": dict(enabled=False, regions=("chest", "face"), sway_scale=0.65, max_depth_mm=3.0),
        "animefx_affinity": dict(level="high", stretch_scale=1.0),
        "preferred_mode": dict(film="hybrid", game="hybrid"),
    },
    "realistic_cloth": {
        "label": "写実・重厚な布表現",
        "description": "第0層ドレープと自己交差緩和を強め、布IPCと軟体表現を重視",
        "modeling_bake": dict(rest_relax=1.0, flesh_volume=1.0, wear_press=1.0, wrinkle_bake=0.65, drape_strength=1.0),
        "feel_scale": {
            "hair": dict(back=0.95, air=1.2, wind=0.9, gravity=1.05),
            "skirt": dict(back=0.85, air=1.2, link=1.25, wind=0.85, gravity=1.15),
            "cape": dict(back=0.8, air=1.15, link=1.3, wind=0.85, gravity=1.2),
            "cloth": dict(back=0.85, air=1.15, link=1.2, gravity=1.1),
        },
        "softbody": dict(enabled=True, regions=("face", "chest", "thigh", "upper_arm", "seat"), sway_scale=0.9, max_depth_mm=4.5),
        "animefx_affinity": dict(level="low", stretch_scale=0.45),
        "preferred_mode": dict(film="live", game="hybrid"),
    },
    "heavy_armor": {
        "label": "重装鎧・硬質装備",
        "description": "硬質部位の揺れと軟体を抑制し、マント・装飾のみ重い揺れを許可",
        "modeling_bake": dict(rest_relax=0.3, flesh_volume=0.35, wear_press=0.5, wrinkle_bake=0.3, drape_strength=0.25),
        "feel_scale": {
            "hair": dict(back=1.2, air=1.1, wind=0.85, bend=0.75),
            "skirt": dict(back=2.0, air=1.5, wind=0.25, gravity=1.4, bend=0.35),
            "cape": dict(back=0.9, air=1.2, link=1.35, wind=0.75, gravity=1.35),
            "sleeve": dict(back=1.8, air=1.4, wind=0.3, bend=0.4),
            "cloth": dict(back=1.6, air=1.3, wind=0.4, bend=0.5),
            "accessory": dict(back=1.7, air=1.2, wind=0.25, gravity=1.3, bend=0.45),
        },
        "softbody": dict(enabled=False, regions=(), sway_scale=0.0, max_depth_mm=0.0),
        "animefx_affinity": dict(level="medium", stretch_scale=0.6),
        "preferred_mode": dict(film="hybrid", game="bake"),
    },
    "kimono": {
        "label": "和服・振り袖・帯",
        "description": "胴と帯を安定させ、振り袖・裾の滑らかな連動と上品な揺れを重視",
        "modeling_bake": dict(rest_relax=0.85, flesh_volume=0.5, wear_press=0.9, wrinkle_bake=0.85, drape_strength=0.8),
        "feel_scale": {
            "hair": dict(back=1.1, air=1.05, wind=0.8, bend=0.85),
            "skirt": dict(back=1.2, air=1.25, link=1.4, wind=0.65, gravity=1.1, bend=0.72),
            "sleeve": dict(back=0.85, air=1.25, link=1.45, wind=0.9, gravity=1.15, bend=0.95),
            "ribbon": dict(back=1.1, air=1.1, link=1.2, wind=0.75),
            "cloth": dict(back=1.1, air=1.2, link=1.35, wind=0.7, gravity=1.05),
        },
        "softbody": dict(enabled=False, regions=("face",), sway_scale=0.3, max_depth_mm=2.5),
        "animefx_affinity": dict(level="medium", stretch_scale=0.65),
        "preferred_mode": dict(film="hybrid", game="hybrid"),
    },
    "modern_tight": {
        "label": "現代タイト服・スーツ",
        "description": "服の揺れを最小にし、第0層の肉体積・押し合い補正と局所軟体を重視",
        "modeling_bake": dict(rest_relax=0.7, flesh_volume=0.95, wear_press=1.0, wrinkle_bake=0.8, drape_strength=0.35),
        "feel_scale": {
            "hair": dict(back=1.05, air=1.0, wind=0.95),
            "skirt": dict(back=1.45, air=1.2, link=1.2, wind=0.55, bend=0.55),
            "sleeve": dict(back=1.5, air=1.2, wind=0.45, bend=0.45),
            "cloth": dict(back=1.4, air=1.15, wind=0.5, bend=0.55),
        },
        "softbody": dict(enabled=True, regions=("face", "chest", "thigh"), sway_scale=0.75, max_depth_mm=3.5),
        "animefx_affinity": dict(level="medium", stretch_scale=0.75),
        "preferred_mode": dict(film="hybrid", game="bake"),
    },
    "sd_cartoon": {
        "label": "SD・デフォルメ・カートゥーン",
        "description": "物理シムを最小限/オフにし、AnimeFXののび縮み・スミアを主役に据える",
        "modeling_bake": dict(rest_relax=0.25, flesh_volume=0.2, wear_press=0.4, wrinkle_bake=0.2, drape_strength=0.15),
        "feel_scale": {
            "hair": dict(back=1.5, air=1.3, wind=0.6, bend=0.65),
            "skirt": dict(back=1.6, air=1.35, wind=0.5, bend=0.6),
            "ribbon": dict(back=1.2, air=1.1, wind=0.8, bend=0.85),
            "cloth": dict(back=1.5, air=1.25, wind=0.5, bend=0.6),
        },
        "softbody": dict(enabled=False, regions=(), sway_scale=0.0, max_depth_mm=0.0),
        "animefx_affinity": dict(level="high", stretch_scale=1.35),
        "preferred_mode": dict(film="bake", game="off"),
    },
}

_MODE_RANK = {m: i for i, m in enumerate(CONCRETE_MODES)}


def _validate(mode, purpose, style):
    if mode not in MODES:
        raise ValueError(f"未対応のシミュレーションモードです: {mode}（対応: {', '.join(MODES)}）")
    if purpose not in PURPOSES:
        raise ValueError(f"未対応の用途です: {purpose}（対応: {', '.join(PURPOSES)}）")
    if style not in CHARACTER_STYLES:
        raise ValueError(f"未対応のキャラクター物理スタイルです: {style}（対応: {', '.join(CHARACTER_STYLES)}）")


def _min_mode(a, b):
    return a if _MODE_RANK[a] <= _MODE_RANK[b] else b


def sway_feel_for(style, kind="cloth"):
    """指定スタイルと部位種別に応じた halo/move/sway.py 互換の feel 辞書を返す。"""
    if style not in CHARACTER_STYLES:
        raise ValueError(f"未対応のキャラクター物理スタイルです: {style}")
    base = dict(_BASE_FEEL.get(kind, _BASE_FEEL["cloth"]))
    scales = CHARACTER_STYLES[style]["feel_scale"].get(kind, {})
    for key, mult in scales.items():
        if key in base:
            base[key] = round(max(0.0, base[key] * float(mult)), 4)
    base["bend"] = min(70.0, base["bend"])
    base["ride"] = min(1.0, base["ride"])
    return base


def _budgets(mode, purpose):
    if mode in ("off", "bake"):
        return 0, 0
    if purpose == "game":
        return 12, (2560 if mode == "live" else 1152)
    return 32, (4096 if mode == "live" else 2560)


def lod_for_distance(distance_m, *, screen_ratio=None, visible=True, base_mode="hybrid", purpose="game"):
    """カメラ距離・画面占有率・可視性から実行時シミュレーションモードを自動調整する。"""
    if base_mode not in CONCRETE_MODES:
        raise ValueError(f"base_mode は {', '.join(CONCRETE_MODES)} のいずれかで指定してください: {base_mode}")
    if purpose not in PURPOSES:
        raise ValueError(f"未対応の用途です: {purpose}")

    if base_mode == "off":
        sl, nb = _budgets("off", purpose)
        return dict(mode="off", downgraded=False, shape_limit=sl, ipc_node_budget=nb, reason="明示的にオフ")
    if not visible:
        sl, nb = _budgets("off", purpose)
        return dict(mode="off", downgraded=True, shape_limit=sl, ipc_node_budget=nb, reason="画角外のため計算スキップ")

    chosen = base_mode
    reason = "基本モードを維持"
    dist = None if distance_m is None else float(distance_m)
    sr = None if screen_ratio is None else float(screen_ratio)

    if purpose == "game":
        if (dist is not None and dist >= 25.0) or (sr is not None and sr < 0.04):
            chosen, reason = "off", "遠景・小面積（ゲーム）のためオフ"
        elif (dist is not None and dist >= 10.0) or (sr is not None and sr < 0.12):
            chosen, reason = _min_mode(base_mode, "bake"), "中遠景（ゲーム）のためベイク再生"
        elif dist is not None and dist >= 4.0:
            chosen, reason = _min_mode(base_mode, "hybrid"), "中距離（ゲーム）のためハイブリッド上限"
    elif purpose == "film":
        if (dist is not None and dist >= 40.0) or (sr is not None and sr < 0.02):
            chosen, reason = "off", "超遠景・極小面積（映像）のためオフ"
        elif (dist is not None and dist >= 18.0) or (sr is not None and sr < 0.06):
            chosen, reason = _min_mode(base_mode, "bake"), "遠景（映像）のためベイク再生"

    sl, nb = _budgets(chosen, purpose)
    return dict(
        mode=chosen,
        downgraded=(_MODE_RANK[chosen] < _MODE_RANK[base_mode]),
        shape_limit=sl,
        ipc_node_budget=nb,
        reason=reason,
    )


def _fallback_profile():
    return dict(
        tier="standard",
        priority="balanced",
        hardware=dict(os="linux", cuda=False, vram_gb=4.0),
        tools=dict(
            lighting=dict(ray_backend="cpu", denoise="off"),
            vfx=dict(fluid_backend="cpu", particle_backend="cpu", cache_mb=256),
            physics=dict(rigid_backend="halo"),
        ),
    )


def _auto_mode(tier, purpose, style):
    env_mode = os.environ.get("HALO_SIM_MODE", "").strip().lower()
    if env_mode in CONCRETE_MODES:
        return env_mode, f"環境変数 HALO_SIM_MODE={env_mode} を適用"
    if purpose == "modeling":
        return "live", "モデリング工程は第0層ベイク品質優先で live を選択"
    if style == "sd_cartoon":
        if tier == "lite":
            return "off", "SD・軽量環境のためシムをオフ（AnimeFX主役）"
        pref = CHARACTER_STYLES[style]["preferred_mode"][purpose]
        return pref, f"SDスタイルの推奨（{purpose} -> {pref}）"
    if tier == "lite":
        return "bake", "PCティア lite のため事前計算再生（bake）を選択"
    if tier == "standard":
        return "hybrid", "PCティア standard のためハイブリッドを選択"
    if purpose == "film":
        return "live", f"PCティア {tier}・映像用途のため live を選択"
    return "hybrid", f"PCティア {tier}・ゲーム用途のためフレーム予算優先で hybrid を選択"


def resolve(
    *,
    mode="auto",
    purpose="film",
    style="anime_light",
    distance_m=None,
    screen_ratio=None,
    visible=True,
    profile=None,
    overrides=None,
):
    """PC環境・用途・キャラクター類型・Sim LOD から4層シミュレーション計画を生成する。"""
    _validate(mode, purpose, style)
    if profile is None:
        try:
            from . import profile as _profile
            profile = _profile.load(save=False)
        except Exception:
            profile = _fallback_profile()

    tier = str(profile.get("tier", "standard"))
    hw = profile.get("hardware", {})
    tools = profile.get("tools", {})
    st = CHARACTER_STYLES[style]
    reasons = {}

    if mode == "auto":
        base_mode, base_reason = _auto_mode(tier, purpose, style)
        preferred = tools.get("sim", {}).get(f"default_{purpose}_mode")
        if (style != "sd_cartoon" and purpose != "modeling" and preferred in CONCRETE_MODES
                and os.environ.get("HALO_SIM_MODE", "").strip().lower() not in CONCRETE_MODES):
            base_mode = _min_mode(base_mode, preferred)
            base_reason += f"。PCの推奨上限 {preferred}"
    else:
        base_mode, base_reason = mode, f"明示指定 mode={mode}"
    reasons["base"] = base_reason

    lod = lod_for_distance(
        distance_m,
        screen_ratio=screen_ratio,
        visible=visible,
        base_mode=base_mode,
        purpose=purpose,
    )
    eff = lod["mode"]
    reasons["lod"] = lod["reason"]

    # 第0層（モデリングベイク）
    layer0 = dict(
        active=(purpose == "modeling" and eff != "off"),
        baked_readonly=(purpose != "modeling"),
        **st["modeling_bake"],
    )
    reasons["layer0"] = (
        "制作時に物理ベイクを解いて形状・補正形・しわへ焼込"
        if layer0["active"]
        else "第0層ベイク済みを再生（実行時負荷 0）"
    )

    # 布・髪揺れ & IPC 接触
    cloth = dict(
        mode=eff,
        sway_enabled=(eff in ("bake", "hybrid", "live")),
        ipc_enabled=(eff in ("hybrid", "live")),
        shape_limit=lod["shape_limit"],
        ipc_node_budget=(min(lod["ipc_node_budget"], 576)
                         if purpose == "game" and tier == "standard" and eff == "hybrid"
                         else lod["ipc_node_budget"]),
        feel_preset={k: sway_feel_for(style, k) for k in ("hair", "skirt", "sleeve", "cape")},
    )
    reasons["cloth"] = f"揺れ={'ON' if cloth['sway_enabled'] else 'OFF'} / IPC={'ON' if cloth['ipc_enabled'] else 'OFF'} / 圧縮{cloth['shape_limit']}形"

    # 軟体物理
    sb_style = st["softbody"]
    sb_enabled = bool(sb_style["enabled"]) and (eff in ("hybrid", "live"))
    softbody = dict(
        mode=("off" if not sb_enabled else eff),
        enabled=sb_enabled,
        regions=(tuple(sb_style["regions"]) if sb_enabled else ()),
        sway_scale=(float(sb_style["sway_scale"]) if sb_enabled else 0.0),
        max_depth_mm=(float(sb_style["max_depth_mm"]) if sb_enabled else 0.0),
        fem_allowed=(sb_enabled and purpose == "film" and eff == "live"),
    )
    reasons["softbody"] = (
        f"有効（{len(softbody['regions'])}部位 / FEM={'可' if softbody['fem_allowed'] else '不可'}）"
        if sb_enabled
        else "無効（必要部位のみ個別許可またはスタイル/モードで抑止）"
    )

    # VFX
    vfx_tools = tools.get("vfx", {})
    if eff == "off":
        vfx_backend = "off"
    elif eff == "bake":
        vfx_backend = "bake"
    elif eff == "live" and vfx_tools.get("fluid_backend") == "cuda" and hw.get("os") != "macos":
        vfx_backend = "cuda"
    else:
        vfx_backend = "cpu"
    vfx = dict(
        mode=eff,
        backend=vfx_backend,
        allow_live_cuda=(vfx_backend == "cuda"),
        use_cache=(eff in ("bake", "hybrid")),
        flipbook_only=(eff == "bake"),
        cache_mb=int(vfx_tools.get("cache_mb", 256)),
        fluid_backend=vfx_tools.get("fluid_backend", "cpu"),
        particle_backend=vfx_tools.get("particle_backend", "cpu"),
    )
    reasons["vfx"] = f"backend={vfx_backend} / cache={vfx['cache_mb']}MiB"

    # 剛体・破壊
    rigid_pref = tools.get("physics", {}).get("rigid_backend", "halo")
    if eff == "off":
        rigid_backend = "off"
    elif eff == "bake":
        rigid_backend = "replay"
    else:
        rigid_backend = rigid_pref
    rigid = dict(
        mode=eff,
        backend=rigid_backend,
        on_demand_only=True,
        replay_only=(eff == "bake"),
    )
    reasons["rigid"] = f"backend={rigid_backend}（入力・イベント時のみ起動）"

    # 光学
    lt = tools.get("lighting", {})
    ray_backend = lt.get("ray_backend", "cpu") if (purpose == "film" and eff == "live") else "raster"
    denoise = lt.get("denoise", "off") if (purpose == "film" and eff == "live") else "off"
    lighting = dict(mode=eff, ray_backend=ray_backend, denoise=denoise)
    reasons["lighting"] = f"ray={ray_backend} / denoise={denoise}"

    plan = dict(
        version=VERSION,
        requested_mode=mode,
        base_mode=base_mode,
        effective_mode=eff,
        purpose=purpose,
        style=style,
        style_label=st["label"],
        tier=tier,
        lod=lod,
        animefx_affinity=dict(st["animefx_affinity"]),
        layer0_modeling=layer0,
        cloth=cloth,
        softbody=softbody,
        vfx=vfx,
        rigid=rigid,
        lighting=lighting,
        # 高性能機の自動設定でも、確定した数値列は再利用。明示した live は毎回解く。
        film_cache=dict(reuse_physics_bake=(purpose == "film" and eff != "off" and
                        (eff != "live" or (mode == "auto" and
                         os.environ.get("HALO_SIM_MODE", "").strip().lower() != "live"))),
                        camera_invariant=True),
        reasons=reasons,
    )

    if overrides:
        for sec, values in overrides.items():
            if sec in ("cloth", "softbody", "vfx", "rigid", "lighting") and isinstance(values, dict):
                plan[sec].update(values)
    return plan


@lru_cache(maxsize=1)
def _machine():
    """場面を開くたびにエンコーダやAIツールまで探索しない。"""
    from . import profile
    try:
        return profile.simulation_profile()
    except (OSError, ValueError, RuntimeError, ImportError):
        return _fallback_profile()


def runtime(purpose, *, profile=None):
    """操作画面と単体起動で同じ選択を使う。環境変数は場面ごとに再読込。"""
    mode = os.environ.get("HALO_SIM_MODE", "").strip().lower() or "auto"
    style = os.environ.get("HALO_CHAR_STYLE", "").strip() or "anime_light"
    return resolve(mode=mode, purpose=purpose, style=style,
                   profile=_machine() if profile is None else profile)


class GameBudget:
    """主役の追加演算だけを休止する。歩行・床・入力の固定刻みには触れない。"""
    def __init__(self, plan):
        self.mode = plan["effective_mode"]
        self.auto = plan["requested_mode"] == "auto"
        self.budget_ms = 2.0 if plan["tier"] == "standard" else 3.0
        self.reset()

    def reset(self):
        self.slow = self.rest = self.skipped = 0
        self.last_ms = 0.
        self.far = False

    def live(self, distance):
        if self.mode in ("off", "bake"):
            self.skipped += 1
            return False
        if not self.auto:
            return True
        # 近くへ戻るまで1mの余裕を持たせ、境界での頻繁な切替を防ぐ。
        if not self.far or distance < 9:
            self.far = lod_for_distance(distance, base_mode=self.mode, purpose="game")["mode"] in ("off", "bake")
        if self.far or self.rest:
            self.rest = max(0, self.rest - 1)
            self.skipped += 1
            return False
        return True

    def account(self, ms):
        self.last_ms = ms
        self.slow = self.slow + 1 if ms > self.budget_ms else 0
        if self.auto and self.slow >= 6:
            self.slow = 0
            self.rest = 120  # 120 Hzで1秒後に再試行


# ---- カット単位・カメラ不変 物理ベイクキャッシュ ----

def cut_key(*, character, motion, style="anime_light", sim_mode="hybrid", physics=None):
    """カメラ・照明・字幕を除き、物理結果を決める入力だけで安定キー（24文字）を作る。"""
    payload = dict(
        version=VERSION,
        character=character,
        motion=motion,
        style=style,
        sim_mode=sim_mode,
        physics=physics,
    )
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _paths(key, cache_dir):
    d = Path(cache_dir)
    return d / f"{key}.npz", d / f"{key}.json"


def save_cut(key, arrays, meta=None, *, cache_dir=CACHE_DIR):
    """物理ベイク配列（dict[str, ndarray]）とメタ情報を原子的に保存する。"""
    import numpy as np
    npz_path, meta_path = _paths(key, cache_dir)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_name(f"{npz_path.name}.{os.getpid()}.tmp.npz")
    tmp_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
    info = dict(version=VERSION, key=key, saved_at=time.time(), meta=meta or {})
    try:
        np.savez_compressed(tmp_npz, **{k: np.asarray(v) for k, v in arrays.items()})
        tmp_meta.write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf8", newline="\n")
        tmp_npz.replace(npz_path)
        tmp_meta.replace(meta_path)
        return npz_path
    except Exception:
        for p in (tmp_npz, tmp_meta):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def load_cut(key, *, cache_dir=CACHE_DIR):
    """保存済みカット物理キャッシュを読み込む。破損・欠損・版違いは None。"""
    import numpy as np
    npz_path, meta_path = _paths(key, cache_dir)
    if not npz_path.is_file() or not meta_path.is_file():
        return None
    try:
        info = json.loads(meta_path.read_text("utf8"))
        if not isinstance(info, dict) or info.get("version") != VERSION or info.get("key") != key:
            return None
        with np.load(npz_path, allow_pickle=False) as data:
            arrays = {name: data[name].copy() for name in data.files}
        return dict(key=key, arrays=arrays, meta=info.get("meta", {}), saved_at=info.get("saved_at"))
    except Exception:
        return None


def invalidate(key, *, cache_dir=CACHE_DIR):
    removed = False
    for p in _paths(key, cache_dir):
        try:
            p.unlink()
            removed = True
        except FileNotFoundError:
            pass
    return removed


def prune(*, max_age_sec=7 * 86400, cache_dir=CACHE_DIR):
    d = Path(cache_dir)
    if not d.is_dir():
        return 0
    cutoff = time.time() - float(max_age_sec)
    removed = 0
    for p in list(d.glob("*.npz")):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                meta = p.with_suffix(".json")
                if meta.is_file():
                    meta.unlink()
                removed += 1
        except OSError:
            pass
    return removed


def stats(*, cache_dir=CACHE_DIR):
    d = Path(cache_dir)
    if not d.is_dir():
        return dict(count=0, bytes=0)
    files = [p for p in d.glob("*.npz") if p.is_file()]
    return dict(count=len(files), bytes=sum(p.stat().st_size for p in files))


def summary_line(plan):
    return (
        f"SIM:{plan['effective_mode'].upper()} │ {plan['style_label']} │ "
        f"布:{'IPC' if plan['cloth']['ipc_enabled'] else ('揺れ' if plan['cloth']['sway_enabled'] else 'OFF')} / "
        f"軟体:{'ON' if plan['softbody']['enabled'] else 'OFF'} / "
        f"VFX:{plan['vfx']['backend'].upper()} / 剛体:{plan['rigid']['backend'].upper()}"
    )


def format_report(plan):
    r = plan.get("reasons", {})
    lines = [
        f"=== LidaHaloEngine 4層シミュレーション計画（{plan['purpose']} / {plan['effective_mode'].upper()}）===",
        f"スタイル / PCティア : {plan['style']}（{plan['style_label']}） / {plan['tier'].upper()}",
        f"モード解決          : {plan['requested_mode']} -> {plan['base_mode']} -> {plan['effective_mode']}（{r.get('base', '')} / {r.get('lod', '')}）",
        f"・第0層 モデリング  : {'計算ON' if plan['layer0_modeling']['active'] else '焼込済再生'}（drape={plan['layer0_modeling']['drape_strength']}, relax={plan['layer0_modeling']['rest_relax']}, wrinkle={plan['layer0_modeling']['wrinkle_bake']}）",
        f"・第1-3層 布/髪     : {r.get('cloth', '')}",
        f"・軟体物理          : {r.get('softbody', '')}",
        f"・VFX               : {r.get('vfx', '')}",
        f"・剛体/破壊         : {r.get('rigid', '')}",
        f"・光学              : {r.get('lighting', '')}",
        f"・AnimeFX 親和性    : {plan['animefx_affinity']['level']}（伸縮倍率 {plan['animefx_affinity']['stretch_scale']}x）",
        f"・映像の物理ベイク  : {'計算入力が同じ揺れ・軟体・肌・衣装追従・粒子・気体・剛体破砕を再利用' if plan['film_cache']['reuse_physics_bake'] else '不使用'}",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="4層シミュレーション最適化・切替ポリシーの確認")
    ap.add_argument("--mode", choices=MODES, default="auto", help="off / bake / hybrid / live / auto")
    ap.add_argument("--purpose", choices=PURPOSES, default="film", help="modeling / film / game")
    ap.add_argument("--style", choices=tuple(CHARACTER_STYLES), default="anime_light", help="キャラクター物理スタイル")
    ap.add_argument("--distance", type=float, default=None, help="カメラ距離（m）")
    ap.add_argument("--screen-ratio", type=float, default=None, help="画面占有率（0〜1）")
    ap.add_argument("--invisible", action="store_true", help="画角外として判定")
    ap.add_argument("--list-styles", action="store_true", help="キャラクター物理スタイル一覧を表示")
    ap.add_argument("--json", action="store_true", help="JSON形式で出力")
    args = ap.parse_args(argv)
    if args.json:
        import sys
        if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
            sys.stdout.reconfigure(encoding="utf-8")

    if args.list_styles:
        rows = {k: dict(label=v["label"], description=v["description"]) for k, v in CHARACTER_STYLES.items()}
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for k, v in rows.items():
                print(f"- {k:16s} : {v['label']} — {v['description']}")
        return 0

    plan = resolve(
        mode=args.mode,
        purpose=args.purpose,
        style=args.style,
        distance_m=args.distance,
        screen_ratio=args.screen_ratio,
        visible=not args.invisible,
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2) if args.json else format_report(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
