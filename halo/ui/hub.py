# Copyright (c) 2026 Lida
"""HALO STUDIO HUB — LidaHaloEngine 2ペイン・コマンドセンター。

左レールに選択中作品のライブビジュアルカードと作品一覧、
右ステージにリダ翼弧×黄金光輪ヒーローバナーと専用アートアイコン付きスタジオ群を配置。
"""
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
import webbrowser

from PIL import Image, ImageDraw, ImageOps, ImageTk

from ..core.geom import ROOT
from ..core import projects as _projects
from .. import license as _license
from . import theme as T
from .widgets import HaloButton, HaloSection, crystal_divider, telemetry_pill


DISCORD_URL = "https://discord.gg/JdCBCNhVcc"


def _t(ja, en=None, zh=None):
    try:
        from .. import i18n
        return i18n.t(ja, en, zh)
    except Exception:
        return ja


def _tr(ja, en, zh):
    lang = _get_lang()
    if lang == "en":
        return en
    if lang == "zh":
        return zh
    return ja


def _get_lang():
    try:
        from .. import i18n
        return i18n.get_lang()
    except Exception:
        return "ja"


def _toggle_lang():
    from .. import i18n
    return i18n.toggle_lang(persist=True)


def _engine_version():
    try:
        from ..version import __version__ as ver
        return str(ver)
    except Exception:
        pass
    try:
        from .. import __version__ as ver
        if ver:
            return str(ver)
    except Exception:
        pass
    vf = ROOT / "VERSION"
    if vf.is_file():
        return vf.read_text("utf-8").strip() or "unknown"
    return "unknown"


def _discover_projects():
    return _projects.discover_projects(ROOT)


def _pick_default_project(projects):
    for preferred in ("lida", "sample"):
        hit = next((p for p in projects if p.name == preferred), None)
        if hit is not None:
            return hit
    return projects[0] if projects else ROOT / "projects"


def _find_preview_image(proj_dir):
    """作品フォルダから代表ビジュアル（設定画／レンダー）を自動探索。"""
    p = Path(proj_dir)
    candidates = [
        p / "design" / "bust.png",
        p / "design" / "face0.png",
        p / "design" / "original_3view.png",
        p / "design" / "dress.png",
        p / "preview.png",
    ]
    for c in candidates:
        if c.is_file():
            return c
    for sub in ("renders", "design", "notes"):
        d = p / sub
        if d.is_dir():
            for ext in ("*.png", "*.jpg"):
                files = sorted(d.glob(ext))
                if files:
                    return files[0]
    return None


def _cad_target():
    sample = ROOT / "projects" / "cad_sample" / "cad.json"
    work = ROOT / "work" / "cad_editor" / "cad.json"
    return work if work.is_file() else sample


def _vfx_target():
    work = ROOT / "work" / "vfx_editor" / "effect.json"
    return str(work) if work.is_file() else "crescent"


STUDIOS = (
    ("MOTION STUDIO", "動作設計・演技・3D直接編集", "motion", "MOTION"),
    ("FILM STUDIO", "映像タイムライン・のび縮み・作画演出", "film", "TIMELINE"),
    ("CAD STUDIO", "NURBS・ソリッド精密編集", "cad", "PRECISION"),
    ("MODEL KIT", "メッシュ・UV・骨・GLB制作机", "modelkit", "ASSET"),
    ("SCENE LAYOUT", "ワールド配置・地形・川/道編集", "layout", "WORLD"),
    ("3D REVIEW NOTES", "3D指摘・理想線メモ", "notes", "REVIEW"),
    ("SOUND STUDIO", "物理音響・空間配置DAW", "sound", "ACOUSTICS"),
    ("VFX STUDIO", "斬撃・炎・流体エフェクト編集机", "vfx", "EFFECTS"),
    ("ENGINE WIKI", "制作Wiki・開発工程・回帰検証", "wiki", "DOCS"),
)

_STUDIO_DESC_EN = {
    "motion": "Motion, acting & direct 3D edit",
    "film": "Timeline, stretch & sakuga FX",
    "cad": "NURBS & solid CAD workbench",
    "modelkit": "Mesh, UV, rig & GLB authoring",
    "layout": "World, terrain, roads & rivers",
    "notes": "3D pins & ideal-line review",
    "sound": "Physical acoustics & audio DAW",
    "vfx": "Slash, flame & fluid VFX editor",
    "wiki": "Docs, guides & test reference",
}

_STUDIO_DESC_ZH = {
    "motion": "动作设计、表演与 3D 直接编辑",
    "film": "时间线剪辑、拉伸与作画演出",
    "cad": "精密 NURBS 与实体工作台",
    "modelkit": "网格、UV、骨骼与 GLB 制作台",
    "layout": "场景布置、地形、道路与河流",
    "notes": "3D 标注、理想线与多角度审阅",
    "sound": "物理声学与空间音频 DAW",
    "vfx": "斩击、火焰与流体 VFX 编辑器",
    "wiki": "文档、建模指南与回归参考",
}


def _localized_studios():
    lang = _get_lang()
    if lang == "en":
        return [(title, _STUDIO_DESC_EN.get(key, desc_ja), key, tag) for title, desc_ja, key, tag in STUDIOS]
    if lang == "zh":
        return [(title, _STUDIO_DESC_ZH.get(key, desc_ja), key, tag) for title, desc_ja, key, tag in STUDIOS]
    return list(STUDIOS)


class Hub:
    def __init__(self, root):
        self.root = root
        self.procs = []
        self._license_dismissed = False
        root.geometry("1160x780")
        root.minsize(980, 680)
        T.apply(root)

        self.projects = _discover_projects()
        default_proj = _pick_default_project(self.projects)
        self.project_var = tk.StringVar(root, value=str(default_proj))
        self.status_var = tk.StringVar(root, value="")
        self._photos = []
        self._license_bar = None
        self._build_ui()

    def _default_status(self):
        return _tr(
            "準備完了  ◆  CLI / JSON ワークフロー非干渉",
            "Ready  ◆  Non-intrusive CLI / JSON workflow",
            "就绪  ◆  与 CLI / JSON 工作流无干扰",
        )

    def _build_ui(self):
        root = self.root
        root.title(_t(
            "LidaHaloEngine  ◆  Halo Studio",
            "LidaHaloEngine  ◆  Halo Studio",
        ))
        # 再構築時は既存ウィジェットを破棄してPhotoImage参照を新しく確保
        for w in root.winfo_children():
            w.destroy()
        self._photos = []
        self._preview_photo = None
        self._license_bar = None
        self._profile_pill = None
        self._pc_profile = None

        if not self.status_var.get():
            self.status_var.set(self._default_status())

        # 下部ステータスバー
        T.status_bar(root, textvariable=self.status_var, padx=18, pady=6)[0].pack(side="bottom", fill="x")

        # 2ペイン構成
        main = tk.Frame(root, bg=T.BG)
        main.pack(fill="both", expand=True)

        self.rail = tk.Frame(main, bg=T.SURFACE, width=282)
        self.rail.pack(side="left", fill="y")
        self.rail.pack_propagate(False)
        tk.Frame(main, bg=T.BORDER, width=1).pack(side="left", fill="y")

        self.stage = tk.Frame(main, bg=T.BG)
        self.stage.pack(side="left", fill="both", expand=True)

        self._build_rail()
        self._build_stage()
        self._refresh_preview()

    def toggle_language(self):
        try:
            new_lang = _toggle_lang()
        except Exception as exc:
            self.status_var.set(_t(
                f"言語切替エラー: {exc}",
                f"Language switch failed: {exc}",
            ))
            return None
        self.status_var.set(_tr(
            "表示言語を日本語に切り替えました  ◆  新規起動スタジオにも反映されます",
            "Switched display language to English  ◆  New studio windows will use English",
            "显示语言已切换为简体中文  ◆  新启动的工作室窗口将使用简体中文",
        ))
        self._build_ui()
        return new_lang

    # ---- 左レール：ブランド＋作品ライブカード＋一覧 ----
    def _build_rail(self):
        # 上部ブランドプレート
        brand = tk.Frame(self.rail, bg=T.SURFACE, padx=16, pady=12)
        brand.pack(fill="x")
        emb = T.emblem_image(brand, 34)
        if emb is not None:
            self._photos.append(emb)
            tk.Label(brand, image=emb, bg=T.SURFACE, bd=0).pack(side="left", padx=(0, 10))
        ver = _engine_version()
        info = tk.Frame(brand, bg=T.SURFACE)
        info.pack(side="left", fill="x", expand=True)
        brand_row = tk.Frame(info, bg=T.SURFACE)
        brand_row.pack(fill="x")
        tk.Label(brand_row, text="LIDA  HALO", bg=T.SURFACE, fg=T.HALO,
                 font=T.brand_font(12, "bold"), anchor="w").pack(side="left")
        tk.Label(brand_row, text=f"v{ver}", bg=T.VOID, fg=T.RIM,
                 font=T.mono_font(7, "bold"), padx=5, pady=1,
                 highlightthickness=1, highlightbackground=T.BORDER_HI).pack(side="right", padx=(4, 0))
        tk.Label(info, text="◆  OBSIDIAN ENGINE", bg=T.SURFACE, fg=T.CRYSTAL,
                 font=T.brand_font(8, "bold"), anchor="w").pack(fill="x")

        crystal_divider(self.rail, bg=T.SURFACE).pack(fill="x", padx=14)

        # 選択作品のライブビジュアルカード
        card_wrap = tk.Frame(self.rail, bg=T.BORDER_HI, padx=1, pady=1)
        card_wrap.pack(fill="x", padx=14, pady=(10, 8))
        self._preview_canvas = tk.Canvas(card_wrap, width=252, height=188, bg=T.VOID, highlightthickness=0, bd=0)
        self._preview_canvas.pack(fill="x")

        # 作品名＆メタ情報
        meta = tk.Frame(self.rail, bg=T.SURFACE, padx=14)
        meta.pack(fill="x")
        self._proj_name_lbl = tk.Label(meta, text="", bg=T.SURFACE, fg=T.INK,
                                       font=T.brand_font(11, "bold"), anchor="w")
        self._proj_name_lbl.pack(fill="x")
        self._proj_meta_lbl = tk.Label(meta, text="", bg=T.SURFACE, fg=T.INK_DIM,
                                       font=T.mono_font(8), anchor="w")
        self._proj_meta_lbl.pack(fill="x", pady=(1, 6))

        # プロジェクト一覧
        tk.Label(self.rail, text=_tr("◆  作品一覧", "◆  PROJECTS", "◆  项目列表"), bg=T.SURFACE, fg=T.CRYSTAL,
                 font=T.brand_font(8, "bold"), anchor="w", padx=14).pack(fill="x", pady=(4, 4))
        list_frame = tk.Frame(self.rail, bg=T.SURFACE, padx=14)
        list_frame.pack(fill="both", expand=True)
        self._proj_list = T.styled_listbox(list_frame, height=8, font=T.ui_font(9))
        self._proj_list.pack(fill="both", expand=True)
        self._populate_project_list()
        self._proj_list.bind("<<ListboxSelect>>", self._on_pick_project)

        # 下部アクション
        foot = tk.Frame(self.rail, bg=T.SURFACE, padx=14, pady=10)
        foot.pack(fill="x", side="bottom")
        HaloButton(foot, text=_tr("新規プロジェクト", "New Project", "新建项目"), icon="folder", command=self._new_project,
                   parent_bg=T.SURFACE, padx=8, pady=3).pack(fill="x", pady=(0, 4))
        HaloButton(
            foot, text=_tr("キャラ自動生成", "Chara Generator", "角色自动生成"), icon="spark", variant="primary",
            command=self.open_charagen, parent_bg=T.SURFACE, padx=8, pady=4,
        ).pack(fill="x", pady=(0, 4))
        HaloButton(
            foot, text=_tr("フォルダを開く", "Open Folder", "打开文件夹"), icon="folder", command=self._browse,
            parent_bg=T.SURFACE, padx=8, pady=3,
        ).pack(fill="x", pady=(0, 4))
        HaloButton(
            foot, text=_tr("doctor 環境診断", "Run doctor", "doctor 环境诊断"), icon="doctor", variant="crystal",
            command=self._run_doctor, parent_bg=T.SURFACE, padx=8, pady=3,
        ).pack(fill="x", pady=(0, 4))
        HaloButton(
            foot, text=_tr("外部ツール導入案内", "External Tool Guide", "外部工具安装指南"),
            command=self._show_install_guide, parent_bg=T.SURFACE, padx=8, pady=3,
        ).pack(fill="x", pady=(0, 4))
        HaloButton(
            foot, text=_tr("公式 Discord", "Discord", "官方 Discord"),
            command=lambda url=DISCORD_URL: webbrowser.open(url),
            variant="crystal", parent_bg=T.SURFACE, padx=8, pady=3,
        ).pack(fill="x")

    def _populate_project_list(self):
        self._proj_list.delete(0, "end")
        for p in self.projects:
            self._proj_list.insert("end", f"  ◆  {p.name}")
        cur_name = Path(self.project_var.get()).name
        for i, p in enumerate(self.projects):
            if p.name == cur_name:
                self._proj_list.selection_set(i)
                self._proj_list.see(i)
                break

    def _on_pick_project(self, _e=None):
        sel = self._proj_list.curselection()
        if not sel:
            return
        self.project_var.set(str(self.projects[sel[0]]))
        self._refresh_preview()

    def _refresh_preview(self):
        p = self._project()
        c = self._preview_canvas
        c.delete("all")
        W, H = 252, 188
        img_path = _find_preview_image(p)
        if img_path is not None:
            try:
                im = Image.open(img_path).convert("RGB")
                fitted = ImageOps.fit(im, (W, H), method=Image.LANCZOS, centering=(0.5, 0.22))
                overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                od = ImageDraw.Draw(overlay)
                y_start = int(H * 0.56)
                for y in range(y_start, H):
                    t = max(0.0, (y - y_start) / max(1, H - y_start))
                    od.line([(0, y), (W, y)], fill=(12, 14, 20, int(235 * (t ** 1.3))))
                for (x0, y0, x1, y1, col) in (
                    (6, 6, 18, 6, T.HALO), (6, 6, 6, 18, T.HALO),
                    (W - 6, 6, W - 18, 6, T.CRYSTAL), (W - 6, 6, W - 6, 18, T.CRYSTAL),
                    (6, H - 6, 18, H - 6, T.CRYSTAL), (6, H - 6, 6, H - 18, T.CRYSTAL),
                    (W - 6, H - 6, W - 18, H - 6, T.HALO), (W - 6, H - 6, W - 6, H - 18, T.HALO),
                ):
                    od.line([(x0, y0), (x1, y1)], fill=col, width=1)
                comp = fitted.convert("RGBA")
                comp.alpha_composite(overlay)
                photo = ImageTk.PhotoImage(comp.convert("RGB"), master=c)
                self._preview_photo = photo
                c.create_image(0, 0, image=photo, anchor="nw")
                c.create_text(12, H - 14, text=f"◆ {img_path.name}", anchor="w",
                              fill=T.CRYSTAL_BRIGHT, font=T.mono_font(8))
            except Exception:
                self._draw_placeholder(c, W, H, p.name)
        else:
            self._draw_placeholder(c, W, H, p.name)

        n_models = len(list((p / "models").glob("*.json"))) if (p / "models").is_dir() else 0
        n_design = len(list((p / "design").glob("*.png"))) if (p / "design").is_dir() else 0
        has_pj = (p / "project.json").is_file()
        self._proj_name_lbl.configure(text=p.name.upper())
        self._proj_meta_lbl.configure(
            text=f"{'OK' if has_pj else 'DIR'}  │  {n_models} models  │  {n_design} sheets"
        )

    def _draw_placeholder(self, c, W, H, name):
        c.create_oval(W / 2 - 48, H / 2 - 48, W / 2 + 48, H / 2 + 48, outline=T.HALO_DEEP, width=1)
        c.create_oval(W / 2 - 32, H / 2 - 32, W / 2 + 32, H / 2 + 32, outline=T.CRYSTAL_DEEP, width=1)
        c.create_text(W / 2, H / 2, text=name[:1].upper() or "H", fill=T.HALO, font=T.brand_font(28, "bold"))
        c.create_text(
            12, H - 14,
            text=_tr("◆ プレビュー画像なし", "◆ NO PREVIEW IMAGE", "◆ 无预览图"),
            anchor="w", fill=T.INK_MUTED, font=T.mono_font(8),
        )

    # ---- 右ステージ：翼弧ヒーローバナー＋専用アートアイコン付きカード ----
    def _build_stage(self):
        # ヒーローバナー
        hero = tk.Frame(self.stage, bg=T.VOID, height=196)
        hero.pack(fill="x")
        hero.pack_propagate(False)
        hc = tk.Canvas(hero, bg=T.VOID, highlightthickness=0, bd=0, height=196)
        hc.pack(fill="both", expand=True)

        banner_path = T.asset_path("halo_hub_hero_banner.png")
        if banner_path is not None:
            try:
                im = Image.open(banner_path).convert("RGB")
                photo = ImageTk.PhotoImage(im, master=hc)
                self._photos.append(photo)
                hc.create_image(880, 0, image=photo, anchor="ne")
            except Exception:
                pass

        hc.create_text(30, 34, text="◆  CELESTIAL OBSIDIAN  │  AI-NATIVE 3D ENGINE",
                       anchor="w", fill=T.CRYSTAL_BRIGHT, font=T.brand_font(9, "bold"))
        hc.create_text(30, 76, text="HALO STUDIO", anchor="w",
                       fill=T.INK, font=T.brand_font(30, "bold"))
        hc.create_text(
            32, 114,
            text=_tr(
                "精密モデリング・物理アニメーション・光学描画・音響を統合",
                "Precision modeling, physics animation, optical rendering & acoustics",
                "集精密建模、物理动画、光学渲染与物理声学于一体",
            ),
            anchor="w", fill=T.INK_DIM, font=T.ui_font(10),
        )

        # 右上ライブ言語切替ボタン（EN → JA → 中文 → EN）
        lang_label = {"en": "EN → JA", "ja": "JA → 中文", "zh": "中文 → EN"}.get(_get_lang(), "EN → JA")
        lang_wrap = tk.Frame(hc, bg=T.VOID)
        HaloButton(
            lang_wrap, text=lang_label, variant="crystal",
            command=self.toggle_language, parent_bg=T.VOID, padx=10, pady=3, font_size=8,
        ).pack()
        hc.create_window(850, 28, window=lang_wrap, anchor="ne")

        # ヒーロー上のクイック起動ボタン
        qb = tk.Frame(hc, bg=T.VOID)
        HaloButton(
            qb, text=_tr("Motion Studio を開く", "Open Motion Studio", "打开 Motion Studio"), icon="play", variant="primary",
            command=lambda: self.launch("motion"), parent_bg=T.VOID, padx=12, pady=5,
        ).pack(side="left", padx=(0, 8))
        HaloButton(
            qb, text=_tr("キャラ自動生成", "CHARA GENERATOR", "角色自动生成"), icon="spark", variant="crystal",
            command=self.open_charagen, parent_bg=T.VOID, padx=12, pady=5,
        ).pack(side="left", padx=(0, 8))
        HaloButton(
            qb, text=_tr("3D Notes で確認", "Review in 3D Notes", "在 3D Notes 中审阅"), icon="pin",
            command=lambda: self.launch("notes"), parent_bg=T.VOID, padx=11, pady=5,
        ).pack(side="left", padx=(0, 8))
        HaloButton(
            qb, text=_tr("PC環境最適化", "Optimize PC", "优化 PC 环境"), icon="doctor",
            command=self._tune_profile, parent_bg=T.VOID, padx=11, pady=5,
        ).pack(side="left")
        hc.create_window(32, 156, window=qb, anchor="w")

        # ワークスペース見出し
        body = tk.Frame(self.stage, bg=T.BG, padx=24, pady=12)
        body.pack(fill="both", expand=True)

        lic = _license.status()
        if not self._license_dismissed:
            self._license_bar = self._build_license_bar(body, lic)

        sec = tk.Frame(body, bg=T.BG)
        sec.pack(fill="x", pady=(0, 10))
        tk.Label(sec, text="◆", bg=T.BG, fg=T.CRYSTAL, font=T.brand_font(9, "bold")).pack(side="left", padx=(0, 7))
        tk.Label(sec, text="PRODUCTION WORKSPACES", bg=T.BG, fg=T.HALO,
                 font=T.brand_font(9, "bold")).pack(side="left", padx=(0, 10))
        tk.Label(
            sec, text=_tr("起動したい制作スタジオを選択", "Select a studio workspace to launch", "选择要启动的制作工作室"),
            bg=T.BG, fg=T.INK_DIM, font=T.ui_font(9),
        ).pack(side="left")
        pill_text = lic["badge"] if lic.get("commercial") else "9 STUDIOS  READY"
        telemetry_pill(sec, text=pill_text, bg=T.VOID, fg=T.HALO if lic.get("commercial") else T.RIM).pack(side="right")
        try:
            from ..core import profile
            prof = profile.load(save=False)
            self._pc_profile = prof
            rb = prof["tools"]["render"]["backend"].upper()
            enc = prof["tools"]["video"].get("encoder") or prof["tools"]["video"].get("mode", "png")
            self._profile_pill = telemetry_pill(
                sec, text=f"PC: {prof['tier'].upper()} │ {rb} / {enc}", bg=T.VOID, fg=T.CRYSTAL_BRIGHT
            )
            self._profile_pill.pack(side="right", padx=(0, 8))
        except Exception:
            pass

        grid = tk.Frame(body, bg=T.BG)
        grid.pack(fill="both", expand=True)
        for col in (0, 1, 2):
            grid.columnconfigure(col, weight=1, uniform="studio")
        for row in range(3):
            grid.rowconfigure(row, weight=1)

        self._cards = []
        for idx, (title, desc, key, tag) in enumerate(_localized_studios()):
            r, c = divmod(idx, 3)
            card = self._make_card(grid, title, desc, key, tag)
            card.grid(row=r, column=c, sticky="nsew", padx=5, pady=5)
            self._cards.append(card)

    def _build_license_bar(self, parent, st):
        if st.get("commercial"):
            return None

        fanbox_url = st.get("fanbox_url") or st.get("booth_url") or "https://lida-vt.fanbox.cc/plans"
        tripo = st.get("tripo") or {}
        show_tripo = bool(tripo.get("show", True))
        reg_url = tripo.get("register_url") or "https://tripo.pxf.io/c/7830352/3975844/55781?p.invite_code=VQRZ86"
        topup_url = tripo.get("topup_url") or "https://developers.tripo3d.ai/?invite=U2UHUNVKWZ"
        major = st.get("engine_major", 1)

        bar = tk.Frame(parent, bg=T.BORDER_HI, padx=1, pady=1)
        bar.pack(fill="x", pady=(0, 10))

        # Row 1: FANBOX 商用ライセンス案内
        row1 = tk.Frame(bar, bg=T.SURFACE, padx=12, pady=5)
        row1.pack(fill="x")
        if st.get("state") == "upgrade_required":
            msg = _tr(
                f"◆ {st['badge']}  │  公式 FANBOX で v{major} 更新ライセンスをご確認ください",
                f"◆ {st['badge']}  │  Renew your v{major} commercial license on official FANBOX",
                f"◆ {st['badge']}  │  请前往官方 FANBOX 了解 v{major} 升级授权方案",
            )
        else:
            msg = _tr(
                f"◆ {st['badge']}  │  商用利用には公式 FANBOX（個人/法人・v{major}.x込み）をご利用ください",
                f"◆ {st['badge']}  │  Commercial use requires a Personal/Corporate plan on FANBOX (incl. v{major}.x)",
                f"◆ {st['badge']}  │  商业使用请在官方 FANBOX 选择个人/企业方案（含 v{major}.x 更新）",
            )
        tk.Label(row1, text=msg, bg=T.SURFACE, fg=T.HALO,
                 font=T.ui_font(9), anchor="w").pack(side="left", fill="x", expand=True)

        def _dismiss():
            self._license_dismissed = True
            bar.pack_forget()

        tk.Button(
            row1, text="×", command=_dismiss,
            bg=T.SURFACE, fg=T.INK_DIM, activebackground=T.HOVER,
            activeforeground=T.INK, relief="flat", bd=0, padx=6, pady=2,
            cursor="hand2", font=T.ui_font(9),
        ).pack(side="right", padx=(6, 0))
        HaloButton(
            row1, text=_tr("FANBOX", "FANBOX Plans", "FANBOX 方案"), variant="primary",
            command=lambda url=fanbox_url: webbrowser.open(url),
            parent_bg=T.SURFACE, padx=10, pady=2, font_size=8,
        ).pack(side="right")

        # Row 2: Tripo 3D アフィリエイト案内（商用版は完全非表示）
        if show_tripo:
            tk.Frame(bar, bg=T.BORDER, height=1).pack(fill="x")
            row2 = tk.Frame(bar, bg=T.VOID, padx=12, pady=4)
            row2.pack(fill="x")
            texts = tk.Frame(row2, bg=T.VOID)
            texts.pack(side="left", fill="x", expand=True)
            reg_copy = _tr(
                "Tripoのご登録はこちら！ 500クレジットを獲得できます✨ さらに、ProまたはMaxプランの初月料金が60%OFF＋1000APIクレジット付与✨",
                "Sign up for Tripo: get 500 credits + 60% OFF 1st mo Pro/Max + 1000 API credits!",
                "注册 Tripo 即可获得 500 积分✨ Pro 或 Max 套餐首月 6 折＋额外赠送 1000 API 积分✨",
            )
            top_copy = _tr(
                "また、APIクレジットの追加購入はこちらから10% OFFでチャージ可能です！",
                "Top up Tripo API credits here with 10% OFF!",
                "另外，通过此链接追加购买 API 积分可享 9 折优惠！",
            )
            tk.Label(texts, text=f"◆ {reg_copy}", bg=T.VOID, fg=T.CRYSTAL_BRIGHT,
                     font=T.ui_font(8), anchor="w").pack(fill="x")
            tk.Label(texts, text=f"◆ {top_copy}", bg=T.VOID, fg=T.INK_DIM,
                     font=T.ui_font(8), anchor="w").pack(fill="x")
            btns = tk.Frame(row2, bg=T.VOID)
            btns.pack(side="right", padx=(8, 0))
            HaloButton(
                btns, text=_tr("Tripo 登録", "Tripo Sign-up", "注册 Tripo"), variant="crystal",
                command=lambda url=reg_url: webbrowser.open(url),
                parent_bg=T.VOID, padx=9, pady=2, font_size=8,
            ).pack(side="left", padx=(0, 5))
            HaloButton(
                btns, text=_tr("API 10% OFF", "API 10% OFF", "API 9折"), variant="normal",
                command=lambda url=topup_url: webbrowser.open(url),
                parent_bg=T.VOID, padx=9, pady=2, font_size=8,
            ).pack(side="left")
        return bar

    def _make_card(self, parent, title, desc, key, tag):
        outer = tk.Frame(parent, bg=T.BORDER, padx=1, pady=1, cursor="hand2")
        top_rim = tk.Frame(outer, bg=T.BORDER_HI, height=1)
        top_rim.pack(fill="x")
        inner = tk.Frame(outer, bg=T.SURFACE, padx=14, pady=10)
        inner.pack(fill="both", expand=True)

        accent = tk.Frame(outer, bg=T.HALO_DEEP, width=2)
        accent.place(x=0, y=0, relheight=1.0)

        ic_path = T.asset_path(f"cards/{key}.png")
        ic_lbl = None
        if ic_path is not None:
            try:
                im = Image.open(ic_path).convert("RGBA")
                ph = ImageTk.PhotoImage(im, master=inner)
                self._photos.append(ph)
                ic_lbl = tk.Label(inner, image=ph, bg=T.SURFACE, bd=0)
                ic_lbl.pack(side="left", padx=(0, 13))
            except Exception:
                pass

        right = tk.Frame(inner, bg=T.SURFACE)
        right.pack(side="left", fill="both", expand=True)
        head = tk.Frame(right, bg=T.SURFACE)
        head.pack(fill="x")
        title_lbl = tk.Label(head, text=title, bg=T.SURFACE, fg=T.INK,
                             font=T.brand_font(10, "bold"), anchor="w")
        title_lbl.pack(side="left")
        tag_lbl = tk.Label(head, text=tag, bg=T.CRYSTAL_TINT, fg=T.CRYSTAL_BRIGHT,
                           font=T.brand_font(7, "bold"), padx=6, pady=1,
                           highlightthickness=1, highlightbackground=T.CRYSTAL_DEEP)
        tag_lbl.pack(side="right")

        desc_lbl = tk.Label(right, text=desc, bg=T.SURFACE, fg=T.INK_DIM,
                            font=T.ui_font(9), anchor="w", justify="left", wraplength=180)
        desc_lbl.pack(fill="x", pady=(4, 2))

        open_lbl = tk.Label(right, text=_tr("起動  ◆→", "OPEN  ◆→", "启动  ◆→"), bg=T.SURFACE, fg=T.HALO,
                            font=T.ui_font(8, "bold"), anchor="e")
        open_lbl.pack(side="right", anchor="s")

        bg_widgets = [inner, right, head, title_lbl, desc_lbl, open_lbl]
        if ic_lbl is not None:
            bg_widgets.append(ic_lbl)

        def hover(on):
            outer.configure(bg=T.HALO_DEEP if on else T.BORDER)
            top_rim.configure(bg=T.CRYSTAL if on else T.BORDER_HI)
            accent.configure(bg=T.HALO if on else T.HALO_DEEP)
            bg = T.RAISED if on else T.SURFACE
            for w in bg_widgets:
                w.configure(bg=bg)
            open_lbl.configure(fg=T.HALO_BRIGHT if on else T.HALO)

        def launch(_=None):
            self.launch(key)

        for w in [outer, top_rim, tag_lbl, *bg_widgets]:
            w.bind("<Enter>", lambda _e: hover(True))
            w.bind("<Leave>", lambda _e: hover(False))
            w.bind("<Button-1>", launch)
        return outer

    def _on_charagen_created(self, folder):
        folder = Path(folder)
        self.projects = _discover_projects()
        if folder.is_dir() and folder not in self.projects:
            self.projects.append(folder)
            self.projects.sort()
        self.project_var.set(str(folder))
        if hasattr(self, "_proj_list") and self._proj_list.winfo_exists():
            self._populate_project_list()
        self._refresh_preview()
        self.status_var.set(_t(
            f"キャラを生成しました  ◆  {folder.name}",
            f"Character generated  ◆  {folder.name}",
        ))

    def open_charagen(self):
        try:
            from .. import charagen
            charagen.open_dialog(self.root, on_created=self._on_charagen_created)
        except Exception as exc:
            msg = _t(
                f"キャラ自動生成を開けませんでした: {exc}",
                f"Could not open Chara Generator: {exc}",
            )
            self.status_var.set(msg)
            messagebox.showerror(_t("キャラ自動生成", "Chara Generator"), msg, parent=self.root)

    def _reload_projects(self, select=None):
        self.projects = _discover_projects()
        self._proj_list.delete(0, "end")
        for p in self.projects:
            self._proj_list.insert("end", f"  ◆  {p.name}")
        target = Path(select) if select is not None else Path(self.project_var.get())
        for i, p in enumerate(self.projects):
            if p == target or p.name == target.name:
                self._proj_list.selection_clear(0, "end")
                self._proj_list.selection_set(i)
                self._proj_list.see(i)
                break

    def _new_project(self):
        import shutil
        init_dir = str(_projects.dialog_initial_dir(ROOT, for_new=True))
        path = filedialog.askdirectory(
            title="新規プロジェクトの保存先フォルダを選択（エンジン外部推奨）",
            initialdir=init_dir,
            parent=self.root,
        )
        if not path:
            return
        try:
            d = _projects.guard_new_project_path(path, root=ROOT)
        except ValueError as exc:
            messagebox.showwarning("新規プロジェクト", str(exc), parent=self.root)
            return
        f = d / "project.json"
        try:
            d.mkdir(parents=True, exist_ok=True)
            if not f.is_file():
                sample = ROOT / "projects/sample/project.json"
                if sample.is_file():
                    shutil.copyfile(sample, f)
                else:
                    raise FileNotFoundError(f"見本プロジェクトが見つかりません: {sample}")
        except OSError as exc:
            messagebox.showerror("新規プロジェクト", f"作成に失敗しました:\n{exc}", parent=self.root)
            return
        self.project_var.set(str(d))
        self._reload_projects(select=d)
        self._refresh_preview()
        self.status_var.set(f"新規プロジェクトを準備しました  ◆  {d}")

    def _browse(self):
        init_dir = str(_projects.dialog_initial_dir(ROOT, for_new=False))
        path = filedialog.askdirectory(
            title="作品のフォルダを選択", initialdir=init_dir, parent=self.root
        )
        if path:
            self.project_var.set(path)
            self._refresh_preview()

    def _project(self):
        p = Path(self.project_var.get().strip())
        return p.parent if p.is_file() else p

    def _spawn(self, label, args):
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HALO_LANG=_get_lang())
        if env.get("HALO_AUTO_TUNE", "").strip().lower() in ("1", "true", "yes"):
            try:
                from ..core import profile
                prof = self._pc_profile or profile.load(save=False)
                for k, v in profile.env_overrides(prof).items():
                    if k not in env or not env[k].strip():
                        env[k] = v
            except Exception:
                pass
        try:
            proc = subprocess.Popen(args, cwd=str(ROOT), env=env)
            self.procs.append(proc)
            self.status_var.set(_t(
                f"起動しました  ◆  {label}",
                f"Launched  ◆  {label}",
            ))
        except OSError as exc:
            self.status_var.set(_t(
                f"起動失敗  ◆  {label}: {exc}",
                f"Failed to launch  ◆  {label}: {exc}",
            ))

    def _tune_profile(self):
        try:
            from ..core import profile
            prof = profile.load(refresh=True, save=True)
            self._pc_profile = prof
            rb = prof["tools"]["render"]["backend"].upper()
            enc = prof["tools"]["video"].get("encoder") or prof["tools"]["video"].get("mode", "png")
            if self._profile_pill is not None:
                self._profile_pill.configure(text=f"PC: {prof['tier'].upper()} │ {rb} / {enc}")
            self.status_var.set(_t(
                f"PC環境最適化を更新しました  ◆  {profile.summary_line(prof)}",
                f"PC profile updated  ◆  {profile.summary_line(prof)}",
            ))
            messagebox.showinfo(
                _t("PC環境最適化", "PC Optimization"),
                profile.format_report(prof),
                parent=self.root,
            )
            return prof
        except Exception as exc:
            self.status_var.set(_t(
                f"PC環境最適化エラー: {exc}",
                f"PC optimization error: {exc}",
            ))
            return None

    def _show_install_guide(self):
        try:
            from ..core import profile
            prof = profile.load(save=False)
            self._pc_profile = prof
            rec = prof.get("recommended_installs") or []
            self.status_var.set(_t(
                f"外部ツール導入案内  ◆  推奨未導入: {len(rec)}件",
                f"External tool guide  ◆  Recommended missing: {len(rec)}",
            ))
            messagebox.showinfo(
                _t("外部ツール導入案内", "External Tool Guide"),
                profile.format_install_guide(prof),
                parent=self.root,
            )
            return prof
        except Exception as exc:
            self.status_var.set(_t(
                f"外部ツール導入案内エラー: {exc}",
                f"External tool guide error: {exc}",
            ))
            return None

    def _run_doctor(self):
        pause_msg = _t("\\nEnter で閉じる", "\\nPress Enter to close")
        self._spawn(
            "halo doctor",
            [sys.executable, "-X", "utf8", "-c",
             f"import subprocess,sys; subprocess.run([sys.executable,'-m','halo','doctor']); input('{pause_msg}')"],
        )

    def _open_wiki(self):
        wiki = ROOT / "docs" / "制作Wiki" / "index.html"
        if wiki.is_file():
            webbrowser.open(wiki.as_uri())
            self.status_var.set(_t(
                "ブラウザで開きました  ◆  制作Wiki",
                "Opened in browser  ◆  Engine Wiki",
            ))
            return
        lang = _get_lang()
        if lang == "en":
            candidates = (
                ROOT / "docs" / "CHARACTER_MODELING_GUIDE.md",
                ROOT / "README_EN.md",
                ROOT / "README.md",
                ROOT / "docs" / "キャラクターモデリングガイド" / "README.md",
            )
        elif lang == "zh":
            candidates = (
                ROOT / "README.zh-CN.md",
                ROOT / "docs" / "README_ZH.md",
                ROOT / "docs" / "CHARACTER_MODELING_GUIDE.md",
                ROOT / "README.md",
            )
        else:
            candidates = (
                ROOT / "docs" / "キャラクターモデリングガイド" / "README.md",
                ROOT / "docs" / "CHARACTER_MODELING_GUIDE.md",
                ROOT / "README.md",
            )
        for doc in candidates:
            if doc.is_file():
                webbrowser.open(doc.as_uri())
                self.status_var.set(_t(
                    f"開きました  ◆  {doc.name}",
                    f"Opened  ◆  {doc.name}",
                ))
                return
        self.status_var.set(_t(
            "ドキュメントが見つかりません  ◆  README.md",
            "Documentation not found  ◆  README.md",
        ))

    def launch(self, key):
        py = [sys.executable, "-X", "utf8"]
        proj = str(self._project())
        if key == "motion":
            self._spawn("MOTION STUDIO", [*py, "-m", "halo", "motion-studio", "--gui"])
        elif key == "film":
            self._spawn("FILM STUDIO", [*py, "-m", "halo", "film-studio", proj])
        elif key == "cad":
            target = _cad_target()
            args = [*py, "-m", "halo.cad.desk", str(target)]
            if not target.is_file():
                args.append("--new")
            self._spawn("CAD STUDIO", args)
        elif key == "modelkit":
            self._spawn("MODEL KIT", [*py, "-m", "halo.modelkit", "desk"])
        elif key == "layout":
            self._spawn("SCENE LAYOUT", [*py, "-m", "halo", "layout", proj])
        elif key == "notes":
            self._spawn("3D REVIEW NOTES", [*py, "-W", "ignore", "-m", "halo", "notes", proj])
        elif key == "sound":
            self._spawn("SOUND STUDIO", [*py, "-m", "halo.acoustics.studio", proj, "--open"])
        elif key == "vfx":
            out_dir = ROOT / "work" / "vfx_editor"
            self._spawn("VFX STUDIO", [*py, "-m", "halo", "vfx", _vfx_target(), "--edit", "--out", str(out_dir)])
        elif key == "wiki":
            self._open_wiki()


def main():
    root = tk.Tk()
    Hub(root)
    root.mainloop()


if __name__ == "__main__":
    main()
