# Copyright (c) 2026-2027 Lida
"""言語設定・翻訳カタログ（英語 / 日本語 / 简体中文）。

優先順位:
  1. プロセス内指定 set_lang() / 環境変数 HALO_LANG (en | ja | zh)
  2. ユーザー設定ファイル (lang.json)
  3. リポジトリ直下の release_edition.json の default_lang
  4. OS ロケール (ja -> ja, zh -> zh, それ以外 -> en)
"""
import json
import locale
import os
from pathlib import Path
import sys

ACTIVE_LANGS = ("en", "ja", "zh")
PLANNED_LANGS = ()
APP_DIR_NAME = "LidaHaloEngine"
USER_CONFIG_NAME = "lang.json"
EDITION_FILE = "release_edition.json"
_ROOT = Path(__file__).resolve().parents[1]
_CURRENT = None

LANG_LABELS = {
    "en": "English",
    "ja": "日本語",
    "zh": "简体中文",
}

CATALOG_EN = {
    # 共通 UI / ヘッダー / ボタン
    "言語": "Language",
    "日本語": "Japanese",
    "英語": "English",
    "中国語": "Simplified Chinese",
    "保存": "Save",
    "開く": "Open",
    "閉じる": "Close",
    "キャンセル": "Cancel",
    "適用": "Apply",
    "実行": "Run",
    "生成": "Generate",
    "更新": "Refresh",
    "確認": "Confirm",
    "書き出し": "Export",
    "読み込み": "Import",
    "戻る": "Back",
    "次へ": "Next",
    "プレビュー": "Preview",
    "設定": "Settings",
    "ヘルプ": "Help",
    "準備完了": "Ready",
    "処理中...": "Working...",
    "完了": "Done",
    "失敗": "Failed",
    "警告": "Warning",
    "エラー": "Error",
    "状態": "Status",
    "作品": "Project",
    "一覧": "List",
    "検索": "Search",
    "詳細": "Details",
    "元に戻す": "Undo",
    "やり直す": "Redo",
    "削除": "Delete",
    "新規": "New",
    "複製": "Duplicate",
    "名前": "Name",
    "種別": "Type",
    "高さ": "Height",
    "長さ": "Length",
    "色": "Color",
    "半径": "Radius",
    "幅": "Width",
    "奥行き": "Depth",
    "位置": "Position",
    "向き": "Orientation",
    "正面": "Front",
    "横": "Side",
    "後ろ": "Back",
    "全身": "Full Body",
    "顔": "Face",
    "体型": "Body",
    "髪": "Hair",
    "髪型": "Hairstyle",
    "服": "Outfit",
    "衣装": "Outfit",
    "動作": "Motion",
    "表情": "Expression",
    "カメラ": "Camera",
    "照明": "Lighting",
    "背景": "Background",
    "地形": "Terrain",
    "天候": "Weather",
    "季節": "Season",
    "再生": "Play",
    "停止": "Stop",
    "書き出し完了": "Export completed",
    "キャラ自動生成": "Character Generator",
    "キャラ生成": "CharaGen",
    # ライセンス / FANBOX
    "非商用版": "Free (Non-Commercial)",
    "個人商用ライセンス": "Personal Commercial License",
    "法人商用ライセンス": "Corporate Commercial License",
    "商用ライセンス": "Commercial License",
    "商用ライセンス状態を表示（FANBOX）": "Show commercial license status (FANBOX)",
    "更新ライセンス案内": "Upgrade License Notice",
    "FANBOX で商用ライセンスを確認": "View Commercial License on FANBOX",
    "この通知を閉じる": "Dismiss",
    # CLI ヘルプ
    "LidaHaloEngine コマンドライン": "LidaHaloEngine command line",
    "表示言語を確認・変更する（en / ja）": "Show or switch display language (en / ja)",
    "表示言語を確認・変更する（en / ja / zh）": "Show or switch display language (en / ja / zh)",
    "言語コード（en または ja）": "Language code (en or ja)",
    "言語コード（en / ja / zh）": "Language code (en, ja, or zh)",
    "ユーザー設定に永続保存する": "Persist choice to user config file",
    "標準素体からオリジナルキャラクターを自動生成する": "Generate original characters from standard base bodies",
    "体型モーフを確認・編集・書き出しする": "Inspect, edit, and export body morph sliders",
    "環境診断を実行する": "Run environment diagnostics",
    "動画や画像を確認・出力する": "Inspect and render images or video",
    "髪型の作成・見本適用": "Build and apply hairstyle templates",
    "衣装の作成・見本適用": "Build and apply outfit sewing templates",
    "ワールド編集スタジオを開く": "Open World Studio",
    "モーションスタジオを開く": "Open Motion Studio",
    "映像スタジオを開く": "Open Film Studio",
    "音響スタジオを開く": "Open Sound Studio",
    "CAD 作業台を開く": "Open CAD Workbench",
    "VFX 作業台を開く": "Open VFX Workbench",
    "パーツ作業台を開く": "Open Kit Workbench",
    "統合ハブ HaloStudio を開く": "Open HaloStudio hub",
    "自然言語から制作指示を実行する": "Run production workflows from natural language",
    "商用ライセンスの状態を確認する": "Check commercial license status",
    "出力形式を JSON にする": "Output as JSON",
    "指定したプロジェクト": "Target project",
    "出力先パス": "Output path",
    "乱数シード": "Random seed",
    "プリセット名": "Preset name",
    # v1.2.0.0 Cloth Action / Film Studio (Reframe + Cut Editor)
    "ローカルゲームの定型動作スカートの揺れを事前計算（play.cloth/）": "Pre-bake waist-local 60 Hz skirt sway for local-game action moves (play.cloth/)",
    "事前計算する素材名（省略時は全素材）": "Motion clip names to bake (all if omitted)",
    "非破壊カット編集（切り出し・結合・速度・字幕・PiP・MP4書き出し）": "Non-destructive cut editor (extract, edit, join, speed, titles, inset, mp4, info)",
    " カット編集・合成 ": " Cut Editor ",
    "カット編集・合成": "Cut Editor",
    "切り出し": "Extract",
    "結合": "Join",
    "速度変更": "Retime",
    "字幕焼き込み": "Burn Titles",
    "小窓合成 (PiP)": "PiP Inset",
    "MP4出力": "Export MP4",
    "プリセット": "Preset",
    "stretch モード": "Stretch Mode",
    "伸び量 / 潰れ量": "Stretch / Squash",
    "基準 / 部位": "Pivot / Region",
    "頭部の形を保つ (keep_head)": "Preserve Head (keep_head)",
    "3D スミア有効 (smear)": "Enable 3D Smear",
    "対象部位": "Target Parts",
    "閾値/係数/上限": "Threshold / Gain / Max",
    "AnimeFX を反映": "Apply AnimeFX",
    "種類": "Kind",
    "開始秒": "Start (s)",
    "長さ秒": "Duration (s)",
    "強さ": "Strength",
    "＋ FX 追加": "+ Add FX",
    "選択 FX 削除": "Remove FX",
    "解像度 (W×H)": "Resolution (W×H)",
    "アナログ強度/種": "Analog Style / Strength",
    "SRT 字幕": "SRT Subtitles",
    "参照": "Browse",
    "シム / キャラ様式": "Sim / Char Style",
    "出力設定を反映": "Apply Output Settings",
    "環境最適化": "Optimize PC",
    "編集表 JSON 出力": "Export Edit Plan JSON",
    "MP4 後処理(アナログ+字幕)": "Post-process MP4 (Analog + SRT)",
    "構図メモ (Reframe)": "Reframe",
}

CATALOG_ZH = {
    # 共通 UI / ヘッダー / ボタン
    "言語": "语言",
    "日本語": "日语",
    "英語": "英语",
    "中国語": "简体中文",
    "保存": "保存",
    "開く": "打开",
    "閉じる": "关闭",
    "キャンセル": "取消",
    "適用": "应用",
    "実行": "运行",
    "生成": "生成",
    "更新": "刷新",
    "確認": "确认",
    "書き出し": "导出",
    "読み込み": "导入",
    "戻る": "返回",
    "次へ": "下一步",
    "プレビュー": "预览",
    "設定": "设置",
    "ヘルプ": "帮助",
    "準備完了": "就绪",
    "処理中...": "处理中...",
    "完了": "完成",
    "失敗": "失败",
    "警告": "警告",
    "エラー": "错误",
    "状態": "状态",
    "作品": "项目",
    "一覧": "列表",
    "検索": "搜索",
    "詳細": "详情",
    "元に戻す": "撤销",
    "やり直す": "重做",
    "削除": "删除",
    "新規": "新建",
    "複製": "复制",
    "名前": "名称",
    "種別": "类型",
    "高さ": "高度",
    "長さ": "长度",
    "色": "颜色",
    "半径": "半径",
    "幅": "宽度",
    "奥行き": "深度",
    "位置": "位置",
    "向き": "朝向",
    "正面": "正面",
    "横": "侧面",
    "後ろ": "背面",
    "全身": "全身",
    "顔": "面部",
    "体型": "体型",
    "髪": "头发",
    "髪型": "发型",
    "服": "服装",
    "衣装": "服装",
    "動作": "动作",
    "表情": "表情",
    "カメラ": "摄像机",
    "照明": "灯光",
    "背景": "背景",
    "地形": "地形",
    "天候": "天气",
    "季節": "季节",
    "再生": "播放",
    "停止": "停止",
    "書き出し完了": "导出完成",
    "キャラ自動生成": "角色自动生成",
    "キャラ生成": "角色生成",
    # ライセンス / FANBOX
    "非商用版": "免费版（非商用）",
    "個人商用ライセンス": "个人商用许可证",
    "法人商用ライセンス": "企业商用许可证",
    "商用ライセンス": "商用许可证",
    "商用ライセンス状態を表示（FANBOX）": "显示商用许可证状态（FANBOX）",
    "更新ライセンス案内": "升级许可证通知",
    "FANBOX で商用ライセンスを確認": "在 FANBOX 查看商用许可证",
    "この通知を閉じる": "关闭",
    # CLI ヘルプ（共通）
    "LidaHaloEngine コマンドライン": "LidaHaloEngine 命令行",
    "表示言語を確認・変更する（en / ja）": "查看或切换显示语言（en / ja）",
    "表示言語を確認・変更する（en / ja / zh）": "查看或切换显示语言（en / ja / zh）",
    "言語コード（en または ja）": "语言代码（en 或 ja）",
    "言語コード（en / ja / zh）": "语言代码（en / ja / zh）",
    "ユーザー設定に永続保存する": "永久保存到用户配置文件",
    "標準素体からオリジナルキャラクターを自動生成する": "从标准素体自动生成原创角色",
    "体型モーフを確認・編集・書き出しする": "查看、编辑并导出体型变形滑块",
    "環境診断を実行する": "运行环境诊断",
    "動画や画像を確認・出力する": "查看并渲染图像或视频",
    "髪型の作成・見本適用": "创建并应用发型模板",
    "衣装の作成・見本適用": "创建并应用服装缝制模板",
    "ワールド編集スタジオを開く": "打开世界工作室",
    "モーションスタジオを開く": "打开动作工作室",
    "映像スタジオを開く": "打开影片工作室",
    "音響スタジオを開く": "打开音频工作室",
    "CAD 作業台を開く": "打开 CAD 工作台",
    "VFX 作業台を開く": "打开 VFX 工作台",
    "パーツ作業台を開く": "打开部件工作台",
    "統合ハブ HaloStudio を開く": "打开 HaloStudio 集成中心",
    "自然言語から制作指示を実行する": "通过自然语言执行制作流程",
    "商用ライセンスの状態を確認する": "检查商用许可证状态",
    "出力形式を JSON にする": "输出为 JSON 格式",
    "指定したプロジェクト": "目标项目",
    "出力先パス": "输出路径",
    "乱数シード": "随机种子",
    "プリセット名": "预设名称",
    # v1.2.0.0 Cloth Action / Film Studio (Reframe + Cut Editor)
    "ローカルゲームの定型動作スカートの揺れを事前計算（play.cloth/）": "预烘焙本地游戏标准动作的腰部局部 60 Hz 裙摆（play.cloth/）",
    "事前計算する素材名（省略時は全素材）": "要预烘焙的动作名（省略则全部）",
    "非破壊カット編集（切り出し・結合・速度・字幕・PiP・MP4書き出し）": "非破坏片段剪辑（提取、剪辑、拼接、变速、字幕、画中画、MP4 导出、查看）",
    " カット編集・合成 ": " 片段剪辑 ",
    "カット編集・合成": "片段剪辑",
    "切り出し": "提取",
    "結合": "拼接",
    "速度変更": "变速",
    "字幕焼き込み": "烧录字幕",
    "小窓合成 (PiP)": "画中画合成 (PiP)",
    "MP4出力": "导出 MP4",
    "stretch モード": "拉伸模式",
    "伸び量 / 潰れ量": "拉伸 / 压缩量",
    "基準 / 部位": "基准 / 部位",
    "頭部の形を保つ (keep_head)": "保持头部形状 (keep_head)",
    "3D スミア有効 (smear)": "启用 3D 残影 (smear)",
    "対象部位": "目标部位",
    "閾値/係数/上限": "阈值 / 系数 / 上限",
    "AnimeFX を反映": "应用 AnimeFX",
    "種類": "类型",
    "開始秒": "开始 (s)",
    "長さ秒": "时长 (s)",
    "強さ": "强度",
    "＋ FX 追加": "＋ 添加 FX",
    "選択 FX 削除": "删除所选 FX",
    "解像度 (W×H)": "分辨率 (W×H)",
    "アナログ強度/種": "胶片质感 / 强度",
    "SRT 字幕": "SRT 字幕",
    "参照": "浏览",
    "シム / キャラ様式": "仿真 / 角色风格",
    "出力設定を反映": "应用输出设置",
    "環境最適化": "PC 环境优化",
    "編集表 JSON 出力": "导出剪辑表 JSON",
    "MP4 後処理(アナログ+字幕)": "MP4 后期（胶片+字幕）",
    "構図メモ (Reframe)": "构图备注 (Reframe)",
    # halo/acoustics/studio.py
    "同期確認に使うMP4またはWebM": "用于同步预览的 MP4 或 WebM 视频",
    # halo/body/morph_tool.py
    "作品のフォルダ": "项目文件夹",
    "つまみの値（−1〜1、0 で元の形）。morph.json に書く": "设置滑块值（-1～1，0 为原始形态），写入 morph.json",
    "全部 0 に戻す": "将所有滑块重置为 0（移除 morph.json）",
    "今の値の人物を、元の形と並べて一周見る": "渲染当前体型与原始体型的环绕对比图",
    "つまみごとに −1・元の形・＋1 を並べた図（省くと全部）": "生成滑块 -1 / 原始 / +1 对比图（省略则全部）",
    "GLB に書き出す": "将角色导出为 GLB",
    "GLB に、つまみをモーフとして入れる": "在 GLB 中嵌入全部变形滑块",
    "GLB の種類（既定は外部のソフト向け）": "GLB 模式（默认为外部工具标准格式）",
    "図の書き出し先": "对比图/环绕图 PNG 输出路径",
    # halo/cad/desk.py
    "全体": "适配",
    "断面": "剖面",
    "モデル構造": "模型树",
    "外す": "移除",
    "出力切替": "切换输出",
    "パラメータ": "参数",
    "戻す": "撤销",
    "再読込": "重载",
    "確定出力": "导出",
    "◆ ＋ 足す": "◆ + 添加",
    "無地": "素模",
    "◆ きざみ": "◆ 步进",
    "確定出力の細かさ": "导出精度",
    # halo/charagen.py
    "キャラ自動生成 — lida_base 専用": "角色自动生成 — 仅限 lida_base",
    "プロジェクト名": "项目名称",
    "保存先フォルダ": "父文件夹",
    "プリセット": "预设",
    "シード": "种子",
    "素体（lida_base のみ）": "素体（仅限 lida_base）",
    "ポリゴン密度 (LOD)": "面数密度 (LOD)",
    "一括生成数": "批量生成数量",
    "身長 (m)": "身高 (m)",
    "髪型（汎用のみ）": "发型（仅限通用）",
    "衣装（汎用のみ）": "服装（仅限通用）",
    "生成する": "生成",
    "素体「lida_face」は完成版リダ組立て用の中間入力のため charagen では禁止されています。彫刻済みボディ付きの「lida_base」を使用するか --base を省略してください": "素体「lida_face」为完整版莉达组装用中间输入，在 charagen 中已禁用。请使用带雕刻身体的「lida_base」或省略 --base",
    "背中の羽（wings.on=true）は手続き型キャラクター生成では禁止されています": "程序化角色生成严禁使用背翼（wings.on=true）",
    "頭の小さい羽（crown.head_wings=true）は手続き型キャラクター生成では禁止されています": "程序化角色生成严禁使用头饰小翼（crown.head_wings=true）",
    "ティアラ（crown.tiara=true）は手続き型キャラクター生成では禁止されています": "程序化角色生成严禁使用皇冠/头冠（crown.tiara=true）",
    "手続き型キャラクター生成では luster.json / gloss シェーダーは使用できません（従来のクラシックトゥーン固定）": "程序化角色生成禁用 luster.json / gloss 着色器（固定为经典卡通着色）",
    "spec は dict である必要があります": "spec 必须是字典（dict）",
    "spec.character がありません": "缺少 spec.character",
    "character.from による既存キャラクター参照は使用できません": "程序化生成严禁使用 character.from 引用现有角色",
    "wings.on=true は禁止されています": "wings.on=true 被禁止混入程序化规格",
    "以前の髪や衣装が残っています。新しい出力先を選んでください": "检测到已有角色部件，请选择新的输出目录",
    "--count は 1 以上を指定してください": "--count 必须大于等于 1",
    "出力先フォルダ（例 projects/my_hero）。--list のときは不要": "输出目录（如 projects/my_hero），配合 --list 时可省略",
    "作品名（省略時はフォルダ名）": "项目名称（默认使用文件夹名）",
    "キャラクタープリセット": "角色预设",
    "乱数シード（決定論的）": "确定性随机种子",
    "彫刻済みリダ素体 lida_base のみ: lida_base (default/standard) | small | tall": "唯一允许的雕刻素体 lida_base：lida_base (default/standard) | small | tall",
    "ポリゴン密度 LOD（crowd/low/medium/high/ultra）": "面数密度 LOD 档位（crowd/low/medium/high/ultra）",
    "三角形数の上限予算（自動でLODを選択）": "三角形数量上限预算（自动选择 LOD 档位）",
    "一括生成する人数（>1 のとき char_001.. を作成、既定 poly=low）": "批量生成数量（>1 时生成 char_001..，默认 poly=low）",
    "髪型（long/bob/twintail/ponytail/none または16種の汎用テンプレート。lida は禁止）": "发型（参数化或 16 种通用模板，禁用 lida）",
    "髪の設計図（lida は禁止）": "发型设计图（严禁 lida）",
    "衣装（dress/bodysuit/none または casual/travel/blouse/kimono。gown は禁止）": "服装（dress/bodysuit/none 或 casual/travel/blouse/kimono，禁用 gown）",
    "体型モーフ上書き（−1〜1）": "体型变形覆盖（-1～1）",
    "（無効化）クラシックトゥーン固定のため拒否": "（已禁用）固定使用经典卡通着色",
    "4方向プレビューPNGを描画": "渲染 4 视角预览 PNG",
    "GLBに書き出し": "导出角色为 GLB",
    "GLBに28個のモーフスライダーを含める": "在 GLB 中包含 28 个变形滑块",
    "（禁止項目）拒否テスト用": "（禁用项）将被策略拒绝",
    "使用可能項目と禁止項目をJSONで表示": "以 JSON 输出可用项与禁用项",
    "GUIダイアログを開く": "打开 GUI 对话框",
    "出力フォルダを指定してください（例 python -m halo charagen projects/hero）。一覧は --list": "请指定输出目录（如 python -m halo charagen projects/hero），查看选项请用 --list",
    "outfit.type='gown' は手続き型生成で禁止されています": "outfit.type='gown' 被禁止混入程序化规格",
    "crown.head_wings=true は禁止されています": "crown.head_wings=true 被禁止混入程序化规格",
    "crown.tiara=true は禁止されています": "crown.tiara=true 被禁止混入程序化规格",
    "hair.style='lida' は禁止されています": "hair.style='lida' 被禁止混入程序化规格",
    "look.preset は 'toon' 固定です": "look.preset 必须为 'toon'",
    "look.bloom は 0.0 固定です（クラシックトゥーン）": "look.bloom 必须为 0.0（经典卡通着色）",
    "手続き型生成フォルダに deco.json（羽・冠飾り）を置くことはできません": "程序化角色输出目录不得包含 deco.json（翼/头冠装饰）",
    "手続き型生成フォルダに luster.json（glossシェーダー）を置くことはできません": "程序化角色输出目录不得包含 luster.json（gloss 着色器）",
    "生成中…": "生成中…",
    "リダ素体・クラシックトゥーン": "莉达素体 · 经典卡通",
    "リダ素体のみ使用（リダの衣装・羽・ティアラ・髪・luster は無効化）": "仅使用莉达素体（已禁用莉达服装、翼、头冠、发型及 luster）",
    "参照…": "浏览…",
    "ランダム": "随机",
    "シェーダー: クラシックトゥーン固定（bloom=0.0, luster/gloss 無効）": "着色器：固定经典卡通（bloom=0.0，禁用 luster/gloss）",
    "体型モーフ上書き（0 = プリセット任せ）": "体型变形覆盖（0 = 使用预设默认值）",
    "生成エラー": "生成错误",
    # halo/cli.py
    "表示言語（en / ja）を確認・切替": "查看或切换显示语言（en / ja）",
    "表示言語（en / ja / zh）を確認・切替": "查看或切换显示语言（en / ja / zh）",
    "試験をまとめて回す。前の合格から、関わる物が変わった試験だけ。一覧は tests/suite.json": "批量运行回归测试（默认仅运行相关文件有变动的测试，详见 tests/suite.json）",
    "機能ごとに、このOSで使えるか・理由・直し方を返す": "检查运行环境、GPU 渲染器、DLL 与可用功能",
    "形・重み・貫通・物理の接続の検査": "检查网格、骨骼权重、穿模与物理绑定",
    "窓に出して歩き回る（保存すると映し直す）": "打开交互式 3D 漫游窗口",
    "4桁バージョン（MAJOR.MINOR.PATCH.BUILD）とルールをJSONで表示": "以 JSON 显示 4 位版本号（MAJOR.MINOR.PATCH.BUILD）与规则",
    "商用ライセンスパッチの適用状態とFANBOX購入案内・Tripo提携案内をJSONで返す": "以 JSON 返回商用许可证状态、FANBOX 链接及 Tripo 合作福利",
    "動きの検証画面（関節の角度・接地・力をキャラクターと並べる）": "生成动作检查面板与预览视频",
    "動画と絵コンテ": "渲染 MP4 视频与分镜 PNG",
    "GLB を書き出す": "将角色或场景导出为 GLB",
    "LidaHaloEngine — 3Dキャラクター・映像・ワールド統合エンジン": "LidaHaloEngine — 独立 3D 角色、影片与世界集成引擎",
    "表示言語を切り替え（en / ja）": "临时切换显示语言（en / ja）",
    "表示言語を切り替え（en / ja / zh）": "临时切换显示语言（en / ja / zh）",
    "設定する言語コード（en / ja）": "要设置的语言代码（en / ja）",
    "設定する言語コード（en / ja / zh）": "要设置的语言代码（en / ja / zh）",
    "ユーザー設定ファイルに保存": "保存语言设置到用户配置文件",
    "エンジン全13領域の機能・9スタジオ・CLI・収録アセット一覧（AI初回確認用）": "完整 13 域功能清单、9 大工作室、CLI 与实时资产盘点（AI 首次必跑）",
    "capabilities の別名": "capabilities 的别名",
    "標準素体のみからキャラクターを自動生成（リダ衣装/羽/髪/素体は禁止）": "程序化角色生成器（禁用莉达服装/翼/发型及非许可素体）",
    "機能ごとに小さく動かして確かめる（窓は隠し、音は鳴らさない）": "为各项功能运行轻量级冒烟检查",
    "映像用またはゲーム用の形を検査": "检查影片或游戏用模型",
    "場面を編集（選択・移動・回転・拡縮・取り消し）": "编辑场景布局（选择、移动、旋转、缩放、撤销）",
    "体型と胸のつまみ（肉づき・肩幅・くびれ・腰幅・もも・腕・胸など14個）。服と骨も一緒に動く": "调整 14 项体型变形滑块（体重、肌肉、肩宽、腰围、臀宽、胸部等），服装与骨骼联动",
    "作品だけを、エンジンもPythonも要らない単体のアプリ（exe）にする": "将项目打包为独立可执行程序",
    "設計値の一覧": "列出项目规格参数",
    "見本から新しいプロジェクトを作る": "从示例模板创建新项目",
    "映像タイムライン編集スタジオ（カット・のび縮み・スミア・作画演出・字幕・アナログ効果）": "打开影片工作室时间轴编辑器",
    "静止画": "根据 project.json 渲染静帧图像",
    "3Dに直接、印とひとことを付ける・AIが指摘を読む": "打开 3D 批注查看器与标注工具",
    # halo/film/reframe.py
    "基準コマに": "设为基准帧",
    "矢印を消す": "清除箭头",
    "矢印のコマ": "跳转箭头帧",
    "始→終 コピー": "起点→终点",
    "AI用コピー": "复制给 AI",
    "構図メモ": "构图备注",
    "元の動き": "原始动作",
    "固定": "固定",
    "パス": "路径",
    "始点": "起点",
    "終点": "终点",
    "補正を外す": "移除修正",
    "返事せず閉じる": "直接关闭",
    "AI用の指示をコピーしました": "已复制镜头指示",
    "通常": "常规",
    "魚眼・等距離": "等距鱼眼",
    "円周魚眼": "圆周鱼眼",
    "魚眼・立体射影": "立体投影鱼眼",
    "円筒": "柱面投影",
    "実描画中…": "渲染中…",
    "補正 ON": "已启用",
    "三分割": "三分线",
    "Ctrl＋ドラッグで指示矢印": "按住 Ctrl 拖动添加指示箭头",
    "ドラッグで移動  /  Shift＋ドラッグで回転  /  ホイールで距離": "拖动平移  /  Shift+拖动旋转  /  滚轮缩放距离",
    "投影方式": "投影方式",
    "演出メモ": "演出备注",
    "最新の試写が表示されてから返事を選んでください": "请等待最新预览渲染完成",
    "返事と調整値だけを返します。作品は保存しません。": "仅返回回复与调整值，不会修改项目文件。",
    "主役の配置差分  /  このカットのみ": "主角位置偏移  /  仅当前镜头",
    # halo/film/studio.py
    "準備完了  ◆  タイムラインをクリック・ドラッグして編集": "就绪  ◆  点击并拖动时间轴进行编辑",
    "別名保存": "另存为",
    "MP4 書き出し": "导出 MP4",
    "▶ 再生": "▶ 播放",
    " 基本・タイミング ": " 基础与节奏 ",
    " のび縮み・スミア ": " 拉伸与残影 ",
    " 作画演出 (FX) ": " 作画特效 (FX) ",
    " 書き出し・編集表 ": " 导出与剪辑表 ",
    "＋カット追加": "＋添加镜头",
    "✂ 分割": "✂ 分割",
    "◀ 左": "◀ 左",
    "右 ▶": "右 ▶",
    "カット名": "镜头名称",
    "秒数": "秒数",
    "速度倍率": "速度倍率",
    "カメラ角度": "机位角度",
    "コマ打ち": "抽帧",
    "遠近誇張": "透视夸张",
    "切替": "转场",
    "字幕": "字幕",
    "アナログ": "胶片质感",
    "実描画プレビュー": "渲染当前帧",
    "カットへ反映": "应用到镜头",
    "ズーム": "缩放",
    # halo/kit/desk.py
    "値は JSON 形式。座標は m、動作は秒。": "JSON 格式。坐标单位 m，片段单位 s。",
    "用途": "目标",
    "シーン": "场景",
    "部品": "部件",
    "GLB圧縮": "GLB 压缩",
    "移動": "移动",
    "線形細分": "线性细分",
    "全体選択": "全选",
    "UV・骨": "UV / 骨骼",
    "材質": "材质",
    "元の面に割当": "分配到原始面",
    "編集項目": "编辑项",
    "変更を適用": "应用更改",
    "入力を破棄": "撤销输入",
    "GLB 出力": "导出 GLB",
    "シーン・部品": "场景与部件",
    "変形・材質": "变换与材质",
    "設計 JSON": "设计 JSON",
    "左クリックで面を選択。時間を動かすと書き出し後の姿勢を確認できます。": "左键点击选择面，拖动时间轴可预览导出姿态。",
    "精密": "高精度",
    # halo/layout_window.py
    "基本配置": "基础姿态",
    "キー削除": "删关键帧",
    "キー登録": "加关键帧",
    "配置物": "场景物体",
    "変換": "变换",
    "保存  Ctrl+S": "保存  Ctrl+S",
    "移動 G": "移动 G",
    "高さ Z": "抬高 Z",
    "回転 R": "旋转 R",
    "拡縮 S": "缩放 S",
    "X   左右  m": "X   左右  m",
    "Y   奥行  m": "Y   深度  m",
    "Z   地面  m": "Z   高度  m",
    "回転   °": "旋转   °",
    "倍率": "缩放",
    "秒": "秒",
    "数値を反映  Enter": "应用数值  Enter",
    "寄る F": "聚焦 F",
    "全体 A": "全览 A",
    "色付き / 無地  C": "着色 / 素模  C",
    "  左クリック 選択・編集   ◆   右ドラッグ 回転   ◆   中ドラッグ 移動   ◆   ホイール ズーム": "  左键选择/编辑   ◆   右键拖动旋转   ◆   中键拖动平移   ◆   滚轮缩放",
    # halo/motion_studio/desk.py
    "反映": "应用",
    "設計を読む": "加载方案",
    "結果 A を復元": "恢复方案 A",
    "カット・視線": "镜头与视线",
    "作業・演技": "任务与表演",
    "計測・修正・出力": "审计与输出",
    "編集": "编辑",
    "追加": "添加",
    "↑ 前へ": "↑ 上移",
    "↓ 後へ": "↓ 下移",
    "次のカットとつなぐ": "衔接下一镜头",
    "運搬の型": "搬运风格",
    "運搬の狙い": "搬运意图",
    "狙いの強さ  0〜1": "意图强度 0-1",
    "予備動作・タメ・ツメ・残心など": "预备动作与缓冲节奏",
    "役・感情・疲労": "角色与情绪",
    "作品の project.json を開いてください": "请打开 project.json 文件",
    "作品を開く": "打开项目",
    "見本": "示例",
    "3D で直す": "在 3D 中编辑",
    "計測と見た目の確認は別に行います": "请分别核对指标与画面效果",
    "試算して別案を作成": "模拟生成备选方案",
    "作業": "任务",
    "意図": "意图",
    "会話": "对话",
    "日常動作": "日常",
    "役・感情": "表演",
    "人体運動・重心・元動作の床反力": "人体质心与地面反作用力",
    "地形・足場と靴底・支持足": "地形、鞋底与支撑脚接触",
    "骨盤・首肩・肩甲骨・支持周期・荷重推定・変形": "骨盆、肩颈、步态周期与负载",
    "筋負荷の推定と図・運搬荷重": "肌肉负载估算与图表",
    "メッシュ・ボーンの破綻検査": "网格与骨骼完整性审计",
    "孤立した手首の異常を修正・再検査": "修复孤立手腕跳变",
    "関節・支持の補正（破綻検査が必要）": "关节与支撑修正（需先审计）",
    "顔・体・服の貫通補正（数分かかる）": "穿模修复（可能耗时数分钟）",
    "道具・人・地面との接触の検査と補正": "道具/角色/地面接触修复",
    "接地補正（支持足・破綻検査が必要）": "落地修正（需先审计）",
    "本番カメラでの遮蔽検査（会話は全役）": "正式机位遮挡检查",
    "確認動画  MP4": "预览视频 MP4",
    "4方向と無地  PNG": "4 视角与素模 PNG",
    "人物 GLB・全コマ再読込": "角色 GLB 与全帧重载",
    "● 設定済み": "● 已加载",
    "○ なし": "○ 无",
    "読込": " 加载",
    "表示は元の尺。速度と試算時の尺は「作業・演技」。\nカメラや表情、速度曲線は「設計 JSON」で編集。": "显示为原始时长，请在「任务与表演」中调整速度。\n机位、表情与速度曲线请在「设计 JSON」中编辑。",
    "日常の基準速度 80%（歩行・会話・運搬）": "日常基准速度 80%（行走/对话/搬运）",
    "作業には片手運搬の指示 JSON を使います。\n会話に運搬を加えるときは狙いも選択。\n個別の数値は型と狙いより優先します。": "任务使用单手搬运指令 JSON。\n对话叠加搬运时请选择意图。\n显式数值优先于预设。",
    "筋推定の体重 kg": "体重 (kg)",
    "IPC 余白 mm": "IPC 间隙 (mm)",
    "保護コマ  例 3,7": "保护帧（如 3,7）",
    "重み修正の部品名": "权重修复部件",
    "表面補正の部品名": "表面修复部件",
    "確認図のコマ": "快照帧",
    "空欄は自動または無効。コマは0始まり。\nIPC と手首・重みの修正は通常カット専用。": "留空为自动或禁用，帧号从 0 开始。\nIPC、手腕与权重修复仅适用于常规镜头。",
    # halo/notes_window.py
    "印を1つ戻す": "撤销标记",
    "指摘内容": "批注详情",
    "新しい指摘": "新建批注",
    "消す": "删除",
    "指摘の一覧": "批注队列",
    "人物を組み直す": "重建角色",
    "気になる所": "问题/观察",
    "どうしてほしいか（なくてもよい）": "期望修改（可选）",
    "OK（直った）": "OK（已修复）",
    "まだ": "待修复",
    "中ドラッグ：ずらす　ホイール：寄る）": "中键拖动：平移  滚轮：缩放）",
    "右ドラッグ：回す　": "右键拖动：旋转  ",
    # halo/ui/hub.py
    "準備完了  ◆  CLI / JSON ワークフロー非干渉": "就绪  ◆  不干扰 CLI / JSON 工作流",
    "\\nEnter で閉じる": "\\n按 Enter 关闭",
    "\nEnter で閉じる": "\n按 Enter 关闭",
    "LidaHaloEngine  ◆  Halo Studio": "LidaHaloEngine  ◆  Halo Studio",
    "表示言語を日本語に切り替えました  ◆  新規起動スタジオにも反映されます": "已切换显示语言为简体中文  ◆  新打开的工作室也将使用简体中文",
    "Tripoのご登録はこちら！ 500クレジットを獲得できます✨ さらに、ProまたはMaxプランの初月料金が60%OFF＋1000APIクレジット付与✨": "注册 Tripo 即可获得 500 积分✨，首月订阅 Pro/Max 享 6 折并额外赠送 1000 API 积分✨",
    "また、APIクレジットの追加購入はこちらから10% OFFでチャージ可能です！": "API 积分充值专属 9 折入口！",
    "ドキュメントが見つかりません  ◆  README.md": "未找到文档  ◆  README.md",
    "◆ プレビュー画像なし": "◆ 暂无预览图",
    "精密モデリング・物理アニメーション・光学描画・音響を統合": "集成精密建模、物理动画、光学渲染与声学仿真",
    "起動  ◆→": "启动  ◆→",
    "PC環境最適化": "PC 环境优化",
    "外部ツール導入案内": "外部工具安装指南",
    "ブラウザで開きました  ◆  制作Wiki": "已在浏览器打开  ◆  引擎文档",
    "◆  作品一覧": "◆  项目列表",
    "新規プロジェクト": "新建项目",
    "フォルダを開く": "打开文件夹",
    "doctor 環境診断": "运行 doctor 诊断",
    "公式 Discord": "官方 Discord",
    "Motion Studio を開く": "打开 Motion Studio",
    "3D Notes で確認": "在 3D Notes 查看",
    "起動したい制作スタジオを選択": "选择要启动的创作工作室",
    "FANBOX": "FANBOX 方案",
    "Tripo 登録": "Tripo 注册",
    "API 10% OFF": "API 9 折",
    # halo/ui/theme.py
    "◆ Tripo ご登録で 500クレジット＋Pro/Max初月60%OFF＋1000 APIクレジット ✨  │  API追加購入 10% OFF": "◆ 注册 Tripo 赠 500 积分＋Pro/Max 首月 6 折＋1000 API 积分 ✨  │  API 充值 9 折",
    # halo/vfx/desk.py
    "前": "上一个",
    "次": "下一个",
    "プリセット・調整": "预设与微调",
    "調整": "微调",
    "緑の毒の霧と泡": "绿色毒雾与气泡",
    "組み立て": "构建",
    "JSON保存": "保存 JSON",
    "粒子固定": "锁定种子",
    "検査": "检查",
    "シート出力": "导出图集",
    "表示切替": "切换显示",
    "3D再生": "3D 实时",
    "左で確認、右で編集。Ctrl + Enter で反映": "左侧预览，右侧编辑。按 Ctrl + Enter 应用",
    "設計値の編集・実測・シート出力": "编辑参数、预览并导出序列图集",
    "白背景": "白底",
    "光と歪み": "光照与扭曲",
    "地形破壊を試す": "测试弹坑",
    "CUDA流体": "CUDA 流体",
    "層の奥行き順": "深度排序",
    "  部品  ": "  图层  ",
    # halo/world_studio/window.py
    "ライブPT": "实时光追",
    "人物PT": "角色光追",
    "01    地形・配置     /     左ドラッグ": "01    地形与摆放  /  左键拖动",
    "半径・道幅 m": "半径 / 路宽 m",
    "密度 / ㎡": "密度 / m²",
    "02    季節・時刻": "02    季节与时间",
    "開始時刻": "开始时间",
    "経過日数": "经过天数",
    "03    命令": "03    指令",
    "日本語・JSON": "自然语言 / JSON",
    "04    出力": "04    输出",
    "画像": "图像",
    "環境": "预设环境",
    "始点から終点まで左ドラッグしてください": "请按住左键从起点拖动到终点",
    "左ドラッグで編集　右で回転　中央で移動　ホイールで拡大": "左键拖动编辑  |  右键拖动旋转  |  中键拖动平移  |  滚轮缩放",
    "視点を戻す": "复位视角",
    "視点を記録": "记录机位",
    "地形LOD": "地形 LOD",
    "なし": "无",
    "左岸": "左岸",
    "右岸": "右岸",
    "両岸": "双岸",
    "春": "春",
    "夏": "夏",
    "秋": "秋",
    "冬": "冬",
    "晴れ": "晴",
    "雨": "雨",
    "雪": "雪",
    "直接光": "直接光",
    "パス追跡": "路径追踪",
    "密度  0.25〜2": "密度  0.25-2",
    "歩行": "漫游",
    "天候を反映": "应用天气",
    "生長を計算": "计算生长",
    "例を挿入": "插入示例",
    "コピー": "复制",
    "AI案": "AI 方案",
    "計測": "测速",
    "新規作成": "新建世界",
    "高さ m": "高度 m",
    "護岸": "护岸",
    "反射": "反弹次数",
    "ノイズ除去": "降噪",
    "人物操作を追加": "添加可操控角色",
}

CATALOG_EN_TO_ZH = {
    # 共通 UI / ヘッダー / ボタン / ライセンス / CLI
    **{en: CATALOG_ZH[ja] for ja, en in CATALOG_EN.items() if ja in CATALOG_ZH},
    # halo/acoustics/studio.py
    "MP4 or WebM video for sync preview": "用于同步预览的 MP4 或 WebM 视频",
    # halo/body/morph_tool.py
    "Project folder": "项目文件夹",
    "Set slider values (-1..1, 0 resets). Writes morph.json": "设置滑块值（-1～1，0 为原始形态），写入 morph.json",
    "Reset all sliders to 0 (remove morph.json)": "将所有滑块重置为 0（移除 morph.json）",
    "Render turnaround comparing current morph vs base": "渲染当前体型与原始体型的环绕对比图",
    "Render -1 / base / +1 sheet for sliders (all if omitted)": "生成滑块 -1 / 原始 / +1 对比图（省略则全部）",
    "Export character to GLB": "将角色导出为 GLB",
    "Embed all morph sliders as blendshapes in GLB": "在 GLB 中嵌入全部变形滑块",
    "GLB mode (default: standard for external tools)": "GLB 模式（默认为外部工具标准格式）",
    "Output path for rendered sheet/turnaround PNG": "对比图/环绕图 PNG 输出路径",
    # halo/cad/desk.py
    "Fit": "适配",
    "Section": "剖面",
    "Model Tree": "模型树",
    "Remove": "移除",
    "Toggle Out": "切换输出",
    "Parameters": "参数",
    "Reload": "重载",
    "◆ + Add": "◆ + 添加",
    "Clay": "素模",
    "◆ Step": "◆ 步进",
    "Export Precision": "导出精度",
    # halo/charagen.py
    "Character Generator — lida_base Only": "角色自动生成 — 仅限 lida_base",
    "Project Name": "项目名称",
    "Parent Folder": "父文件夹",
    "Preset": "预设",
    "Seed": "种子",
    "Base (lida_base Only)": "素体（仅限 lida_base）",
    "Poly Density (LOD)": "面数密度 (LOD)",
    "Batch Count": "批量生成数量",
    "Height (m)": "身高 (m)",
    "Hair Style (Generic)": "发型（仅限通用）",
    "Outfit Style (Generic)": "服装（仅限通用）",
    "Base 'lida_face' is an internal assembly input for canonical projects/lida and is blocked in charagen. Use 'lida_base' (sculpted body & face base) or omit --base": "素体「lida_face」为完整版莉达组装用中间输入，在 charagen 中已禁用。请使用带雕刻身体的「lida_base」或省略 --base",
    "Wings (wings.on=true) are strictly forbidden in procedural character generation": "程序化角色生成严禁使用背翼（wings.on=true）",
    "Head wings (crown.head_wings=true) are strictly forbidden in procedural character generation": "程序化角色生成严禁使用头饰小翼（crown.head_wings=true）",
    "Tiara (crown.tiara=true) is strictly forbidden in procedural character generation": "程序化角色生成严禁使用皇冠/头冠（crown.tiara=true）",
    "Lida's luster.json / gloss shader is disabled in procedural character generation (classic toon shader enforced)": "程序化角色生成禁用 luster.json / gloss 着色器（固定为经典卡通着色）",
    "spec must be a dict": "spec 必须是字典（dict）",
    "spec.character is missing": "缺少 spec.character",
    "character.from borrowing is strictly forbidden in procedural generation": "程序化生成严禁使用 character.from 引用现有角色",
    "wings.on=true leaked into procedural spec": "wings.on=true 被禁止混入程序化规格",
    "Existing character parts found. Choose a new output folder.": "检测到已有角色部件，请选择新的输出目录",
    "--count must be >= 1": "--count 必须大于等于 1",
    "Output folder (e.g. projects/my_hero). Optional with --list": "输出目录（如 projects/my_hero），配合 --list 时可省略",
    "Project name (defaults to folder name)": "项目名称（默认使用文件夹名）",
    "Character preset": "角色预设",
    "Deterministic RNG seed": "确定性随机种子",
    "Single allowed sculpted base lida_base: lida_base (default/standard) | small | tall": "唯一允许的雕刻素体 lida_base：lida_base (default/standard) | small | tall",
    "Poly density LOD tier (crowd/low/medium/high/ultra)": "面数密度 LOD 档位（crowd/low/medium/high/ultra）",
    "Max triangle budget (auto-selects LOD tier)": "三角形数量上限预算（自动选择 LOD 档位）",
    "Batch count (>1 writes char_001.. with default poly=low)": "批量生成数量（>1 时生成 char_001..，默认 poly=low）",
    "Hair style (parametric or 16 generic templates; lida is blocked)": "发型（参数化或 16 种通用模板，禁用 lida）",
    "Hair chart (lida is strictly blocked)": "发型设计图（严禁 lida）",
    "Outfit (dress/bodysuit/none or casual/travel/blouse/kimono; gown is blocked)": "服装（dress/bodysuit/none 或 casual/travel/blouse/kimono，禁用 gown）",
    "Body morph overrides (-1..1)": "体型变形覆盖（-1～1）",
    "(Disabled) rejected; classic toon shader enforced": "（已禁用）固定使用经典卡通着色",
    "Render 4-view preview PNG": "渲染 4 视角预览 PNG",
    "Include 28 morph sliders in GLB": "在 GLB 中包含 28 个变形滑块",
    "(Blocked) rejected by policy": "（禁用项）将被策略拒绝",
    "List allowed options and blocked items as JSON": "以 JSON 输出可用项与禁用项",
    "Open Tkinter GUI dialog": "打开 GUI 对话框",
    "Please specify an output folder (e.g. python -m halo charagen projects/hero). Use --list for options": "请指定输出目录（如 python -m halo charagen projects/hero），查看选项请用 --list",
    "outfit.type='gown' leaked into procedural spec": "outfit.type='gown' 被禁止混入程序化规格",
    "crown.head_wings=true leaked into procedural spec": "crown.head_wings=true 被禁止混入程序化规格",
    "crown.tiara=true leaked into procedural spec": "crown.tiara=true 被禁止混入程序化规格",
    "hair.style='lida' leaked into procedural spec": "hair.style='lida' 被禁止混入程序化规格",
    "look.preset must be 'toon'": "look.preset 必须为 'toon'",
    "look.bloom must be 0.0 (classic toon shader)": "look.bloom 必须为 0.0（经典卡通着色）",
    "deco.json (wings/crown decorations) must not exist in procedural character output": "程序化角色输出目录不得包含 deco.json（翼/头冠装饰）",
    "luster.json (gloss shader) must not exist in procedural character output": "程序化角色输出目录不得包含 luster.json（gloss 着色器）",
    "CHARA GENERATOR": "角色自动生成",
    "Generating…": "生成中…",
    "LIDA BASE · CLASSIC TOON": "莉达素体 · 经典卡通",
    "Lida base only (Lida outfit, wings, tiara & hair disabled)": "仅使用莉达素体（已禁用莉达服装、翼、头冠、发型及 luster）",
    "Browse…": "浏览…",
    "Random": "随机",
    "Shader: Classic Toon enforced (bloom=0.0, no luster/gloss)": "着色器：固定经典卡通（bloom=0.0，禁用 luster/gloss）",
    "Body Morph Overrides (0 = preset default)": "体型变形覆盖（0 = 使用预设默认值）",
    "Generation Error": "生成错误",
    # halo/cli.py
    "Show or switch display language (en / ja / zh)": "查看或切换显示语言（en / ja / zh）",
    "Run regression tests (changed tests only by default; see tests/suite.json)": "批量运行回归测试（默认仅运行相关文件有变动的测试，详见 tests/suite.json）",
    "Check environment, GPU renderer, DLLs, and available features": "检查运行环境、GPU 渲染器、DLL 与可用功能",
    "Inspect geometry, skin weights, penetration and simulation bindings": "检查网格、骨骼权重、穿模与物理绑定",
    "Open interactive 3D play window": "打开交互式 3D 漫游窗口",
    "Show 4-digit version (MAJOR.MINOR.PATCH.BUILD) and rules as JSON": "以 JSON 显示 4 位版本号（MAJOR.MINOR.PATCH.BUILD）与规则",
    "Show commercial license status, FANBOX purchase link, and Tripo partner offers as JSON": "以 JSON 返回商用许可证状态、FANBOX 链接及 Tripo 合作福利",
    "Generate motion inspection panels and clips": "生成动作检查面板与预览视频",
    "Render movie MP4 and storyboard PNG": "渲染 MP4 视频与分镜 PNG",
    "Export character or scene to GLB": "将角色或场景导出为 GLB",
    "LidaHaloEngine — Standalone 3D Character, Film & World Engine": "LidaHaloEngine — 独立 3D 角色、影片与世界集成引擎",
    "Override display language (en / ja)": "临时切换显示语言（en / ja）",
    "Override display language (en / ja / zh)": "临时切换显示语言（en / ja / zh）",
    "Language code to set (en / ja)": "要设置的语言代码（en / ja）",
    "Language code to set (en / ja / zh)": "要设置的语言代码（en / ja / zh）",
    "Persist language to user config": "保存语言设置到用户配置文件",
    "Complete 13-domain capability map, 9 studios, CLI & live inventory (run first)": "完整 13 域功能清单、9 大工作室、CLI 与实时资产盘点（AI 首次必跑）",
    "Alias for capabilities": "capabilities 的别名",
    "Procedural character generator (standard bases only; Lida outfit/wings/hair/models blocked)": "程序化角色生成器（禁用莉达服装/翼/发型及非许可素体）",
    "Run lightweight smoke checks for each feature": "为各项功能运行轻量级冒烟检查",
    "Check the film or game model": "检查影片或游戏用模型",
    "Edit scene layout (select, move, rotate, scale, undo)": "编辑场景布局（选择、移动、旋转、缩放、撤销）",
    "Adjust 14 body morph sliders (weight, muscle, hips, waist, bust, etc.) with clothing & bones": "调整 14 项体型变形滑块（体重、肌肉、肩宽、腰围、臀宽、胸部等），服装与骨骼联动",
    "Package a project into a standalone executable": "将项目打包为独立可执行程序",
    "List project specification parameters": "列出项目规格参数",
    "Create a new project from the sample template": "从示例模板创建新项目",
    "Open Film Studio timeline editor": "打开影片工作室时间轴编辑器",
    "Render still images from project.json": "根据 project.json 渲染静帧图像",
    "Open 3D Notes viewer and annotations": "打开 3D 批注查看器与标注工具",
    # halo/film/reframe.py
    "Set pivot": "设为基准帧",
    "Clear arrow": "清除箭头",
    "Go to arrow": "跳转箭头帧",
    "Start → end": "起点→终点",
    "Copy AI": "复制给 AI",
    "Reframe": "构图备注",
    "Original": "原始动作",
    "Fixed": "固定",
    "Path": "路径",
    "Start": "起点",
    "End": "终点",
    "Copied shot instructions": "已复制镜头指示",
    "Normal": "常规",
    "Fisheye": "等距鱼眼",
    "Circular fisheye": "圆周鱼眼",
    "Stereographic": "立体投影鱼眼",
    "Cylindrical": "柱面投影",
    "Rendering…": "渲染中…",
    "Enabled": "已启用",
    "Thirds": "三分线",
    "Ctrl-drag for a note arrow": "按住 Ctrl 拖动添加指示箭头",
    "Drag to pan   /   Shift-drag to orbit   /   Scroll to dolly": "拖动平移  /  Shift+拖动旋转  /  滚轮缩放距离",
    "Projection": "投影方式",
    "Direction notes": "演出备注",
    "Wait for the current preview": "请等待最新预览渲染完成",
    "Reply with settings. Project stays unchanged.": "仅返回回复与调整值，不会修改项目文件。",
    "Lead actor  /  this shot": "主角位置偏移  /  仅当前镜头",
    # halo/film/studio.py
    "Ready  ◆  Click & drag timeline to edit": "就绪  ◆  点击并拖动时间轴进行编辑",
    "Save As": "另存为",
    "Export MP4": "导出 MP4",
    "▶ Play": "▶ 播放",
    " Basic & Timing ": " 基础与节奏 ",
    " Stretch & Smear ": " 拉伸与残影 ",
    " Sakuga FX ": " 作画特效 (FX) ",
    " Export & Plan ": " 导出与剪辑表 ",
    "+ Add Shot": "＋添加镜头",
    "✂ Split": "✂ 分割",
    "◀ Left": "◀ 左",
    "Right ▶": "右 ▶",
    "Shot Name": "镜头名称",
    "Seconds": "秒数",
    "Speed": "速度倍率",
    "Step": "抽帧",
    "Foreshorten": "透视夸张",
    "Transition": "转场",
    "Caption": "字幕",
    "Analog": "胶片质感",
    "Render Frame": "渲染当前帧",
    "Apply to Shot": "应用到镜头",
    "Zoom": "缩放",
    # halo/kit/desk.py
    "JSON format. Coordinates in m, clips in s.": "JSON 格式。坐标单位 m，片段单位 s。",
    "Target": "目标",
    "Clip": "动作",
    "Scene": "场景",
    "Part": "部件",
    "GLB Comp.": "GLB 压缩",
    "Move": "移动",
    "Subdivide": "线性细分",
    "Select All": "全选",
    "UV / Rig": "UV / 骨骼",
    "Material": "材质",
    "Assign Face": "分配到原始面",
    "Field": "编辑项",
    "Revert": "撤销输入",
    "Export GLB": "导出 GLB",
    "Scene & Parts": "场景与部件",
    "Transform & Material": "变换与材质",
    "Design JSON": "设计 JSON",
    "Left-click a face to select. Scrub timeline to inspect exported pose.": "左键点击选择面，拖动时间轴可预览导出姿态。",
    "HQ": "高精度",
    # halo/layout_window.py
    "Base Pose": "基础姿态",
    "Del Key": "删关键帧",
    "Add Key": "加关键帧",
    "Objects": "场景物体",
    "Transform": "变换",
    "Save  Ctrl+S": "保存  Ctrl+S",
    "Move G": "移动 G",
    "Lift Z": "抬高 Z",
    "Rotate R": "旋转 R",
    "Scale S": "缩放 S",
    "X   Left/Right m": "X   左右  m",
    "Y   Depth m": "Y   深度  m",
    "Z   Height m": "Z   高度  m",
    "Rotate  deg": "旋转   °",
    "Scale": "缩放",
    "s": "秒",
    "Apply Values  Enter": "应用数值  Enter",
    "Focus F": "聚焦 F",
    "All A": "全览 A",
    "Shaded / Clay  C": "着色 / 素模  C",
    "  Left-click select/edit   ◆   Right-drag orbit   ◆   Middle-drag pan   ◆   Wheel zoom": "  左键选择/编辑   ◆   右键拖动旋转   ◆   中键拖动平移   ◆   滚轮缩放",
    # halo/motion_studio/desk.py
    "Load Plan": "加载方案",
    "Restore A": "恢复方案 A",
    "Shots & Gaze": "镜头与视线",
    "Task & Acting": "任务与表演",
    "Audit & Output": "审计与输出",
    "Edit": "编辑",
    "Add": "添加",
    "Dup": "复制",
    "Del": "删除",
    "↑ Prev": "↑ 上移",
    "↓ Next": "↓ 下移",
    "Join Next Shot": "衔接下一镜头",
    "Carry Style": "搬运风格",
    "Carry Intent": "搬运意图",
    "Intent Strength 0-1": "意图强度 0-1",
    "Timing & Follow-through": "预备动作与缓冲节奏",
    "Role & Emotion": "角色与情绪",
    "Open a project.json file": "请打开 project.json 文件",
    "Open Project": "打开项目",
    "Demo": "示例",
    "Plan JSON": "设计 JSON",
    "Edit in 3D": "在 3D 中编辑",
    "Check metrics and visuals separately": "请分别核对指标与画面效果",
    "Simulate Variant": "模拟生成备选方案",
    "Task": "任务",
    "Intent": "意图",
    "Dialogue": "对话",
    "Daily": "日常",
    "Acting": "表演",
    "Clear": "清除",
    "Body COM & ground reaction forces": "人体质心与地面反作用力",
    "Terrain, sole & support foot contact": "地形、鞋底与支撑脚接触",
    "Pelvis, shoulders, gait cycle & load": "骨盆、肩颈、步态周期与负载",
    "Muscle load estimate & plots": "肌肉负载估算与图表",
    "Mesh & bone integrity audit": "网格与骨骼完整性审计",
    "Repair isolated wrist spikes": "修复孤立手腕跳变",
    "Joint & support fix (needs audit)": "关节与支撑修正（需先审计）",
    "Collision/clip fix (may take min)": "穿模修复（可能耗时数分钟）",
    "Prop/actor/ground contact fix": "道具/角色/地面接触修复",
    "Foot settle fix (needs audit)": "落地修正（需先审计）",
    "Camera occlusion check": "正式机位遮挡检查",
    "Preview video MP4": "预览视频 MP4",
    "4-view & clay PNGs": "4 视角与素模 PNG",
    "Actor GLB & full reload": "角色 GLB 与全帧重载",
    "● Loaded": "● 已加载",
    "○ None": "○ 无",
    " Load": " 加载",
    "Shows source length. Adjust pace in Task & Acting.\nEdit camera, face & speed curves in Plan JSON.": "显示为原始时长，请在「任务与表演」中调整速度。\n机位、表情与速度曲线请在「设计 JSON」中编辑。",
    "Standard 80% daily pace (walk/talk/carry)": "日常基准速度 80%（行走/对话/搬运）",
    "Use one-hand carry JSON for Task.\nPick an intent when combining carry & dialogue.\nExplicit values override presets.": "任务使用单手搬运指令 JSON。\n对话叠加搬运时请选择意图。\n显式数值优先于预设。",
    "Body mass (kg)": "体重 (kg)",
    "IPC gap (mm)": "IPC 间隙 (mm)",
    "Protected frames (3,7)": "保护帧（如 3,7）",
    "Weight-fix part": "权重修复部件",
    "Surface-fix part": "表面修复部件",
    "Snapshot frame": "快照帧",
    "Blank = auto/off. Frame indices start at 0.\nIPC/wrist/weight fixes apply to standard shots.": "留空为自动或禁用，帧号从 0 开始。\nIPC、手腕与权重修复仅适用于常规镜头。",
    # halo/notes_window.py
    "Undo Mark": "撤销标记",
    "Note Detail": "批注详情",
    "New Note": "新建批注",
    "Save Ctrl+S": "保存  Ctrl+S",
    "Notes Queue": "批注队列",
    "Rebuild Actor": "重建角色",
    "Issue / Observation": "问题/观察",
    "Desired fix (optional)": "期望修改（可选）",
    "OK (Fixed)": "OK（已修复）",
    "Not Yet": "待修复",
    "Middle-drag: pan  Wheel: zoom)": "中键拖动：平移  滚轮：缩放）",
    "Right-drag: orbit  ": "右键拖动：旋转  ",
    # halo/ui/hub.py
    "Ready  ◆  Non-intrusive CLI / JSON workflow": "就绪  ◆  不干扰 CLI / JSON 工作流",
    "\\nPress Enter to close": "\\n按 Enter 关闭",
    "\nPress Enter to close": "\n按 Enter 关闭",
    "LidaHaloEngine  ◆  Halo Studio": "LidaHaloEngine  ◆  Halo Studio",
    "Switched display language to English  ◆  New studio windows will use English": "已切换显示语言为简体中文  ◆  新打开的工作室也将使用简体中文",
    "Sign up for Tripo: get 500 credits + 60% OFF 1st mo Pro/Max + 1000 API credits!": "注册 Tripo 即可获得 500 积分＋Pro/Max 首月 6 折＋1000 API 积分！",
    "Top up Tripo API credits here with 10% OFF!": "API 积分充值专属 9 折入口！",
    "Documentation not found  ◆  README.md": "未找到文档  ◆  README.md",
    "◆ NO PREVIEW IMAGE": "◆ 暂无预览图",
    "Precision modeling, physics animation, optical rendering & acoustics": "集成精密建模、物理动画、光学渲染与声学仿真",
    "OPEN  ◆→": "启动  ◆→",
    "PC Optimization": "PC 环境优化",
    "External Tool Guide": "外部工具安装指南",
    "Opened in browser  ◆  Engine Wiki": "已在浏览器打开  ◆  引擎文档",
    "Chara Generator": "角色自动生成",
    "◆  PROJECTS": "◆  项目列表",
    "New Project": "新建项目",
    "Open Folder": "打开文件夹",
    "Run doctor": "运行 doctor 诊断",
    "Discord": "官方 Discord",
    "Open Motion Studio": "打开 Motion Studio",
    "Review in 3D Notes": "在 3D Notes 查看",
    "Optimize PC": "PC 环境优化",
    "Select a studio workspace to launch": "选择要启动的创作工作室",
    "FANBOX Plans": "FANBOX 方案",
    "Tripo Sign-up": "Tripo 注册",
    "API 10% OFF": "API 9 折",
    # halo/ui/theme.py
    "◆ Tripo Sign-up: 500 credits + 60% OFF 1st mo Pro/Max + 1000 API credits  │  API Top-up 10% OFF": "◆ 注册 Tripo 赠 500 积分＋Pro/Max 首月 6 折＋1000 API 积分 ✨  │  API 充值 9 折",
    # halo/vfx/desk.py
    "Prev": "上一个",
    "Next": "下一个",
    "Presets & Tuning": "预设与微调",
    "Tune": "微调",
    "green poison mist and bubbles": "绿色毒雾与气泡",
    "Build": "构建",
    "Save JSON": "保存 JSON",
    "Lock Seeds": "锁定种子",
    "Inspect": "检查",
    "Export Sheet": "导出图集",
    "Toggle": "切换显示",
    "3D Live": "3D 实时",
    "Preview left, edit right. Ctrl + Enter to apply": "左侧预览，右侧编辑。按 Ctrl + Enter 应用",
    "Edit design, preview & export sprite sheets": "编辑参数、预览并导出序列图集",
    "White BG": "白底",
    "Lit & Warp": "光照与扭曲",
    "Test Crater": "测试弹坑",
    "CUDA Fluid": "CUDA 流体",
    "Depth Sort": "深度排序",
    "  Layers  ": "  图层  ",
    # halo/world_studio/window.py
    "Live PT": "实时光追",
    "Actor PT": "角色光追",
    "01    TERRAIN & PLACE  /  Left-drag": "01    地形与摆放  /  左键拖动",
    "Radius / Width m": "半径 / 路宽 m",
    "Density / m²": "密度 / m²",
    "02    SEASON & TIME": "02    季节与时间",
    "Start Hour": "开始时间",
    "Elapsed Days": "经过天数",
    "03    COMMANDS": "03    指令",
    "NL / JSON": "自然语言 / JSON",
    "04    OUTPUT": "04    输出",
    "Image": "图像",
    "Left-drag from start to end point": "请按住左键从起点拖动到终点",
    "Left-drag to edit  |  Right-drag orbit  |  Middle-drag pan  |  Wheel zoom": "左键拖动编辑  |  右键拖动旋转  |  中键拖动平移  |  滚轮缩放",
    "Home": "复位视角",
    "Set Cam": "记录机位",
    "LOD": "地形 LOD",
    "None": "无",
    "Left": "左岸",
    "Right": "右岸",
    "Both": "双岸",
    "Spring": "春",
    "Summer": "夏",
    "Autumn": "秋",
    "Winter": "冬",
    "Rain": "雨",
    "Snow": "雪",
    "Direct": "直接光",
    "Path Trace": "路径追踪",
    "Density  0.25-2": "密度  0.25-2",
    "Walk": "漫游",
    "Apply Sky": "应用天气",
    "Simulate": "计算生长",
    "Insert": "插入示例",
    "Copy": "复制",
    "AI Plan": "AI 方案",
    "Bench": "测速",
    "New World": "新建世界",
    "Height m": "高度 m",
    "Wall": "护岸",
    "Bounces": "反弹次数",
    "Denoise": "降噪",
    "Add playable actor": "添加可操控角色",
}


def normalize_lang(lang):
    """言語コードを 'en' / 'ja' / 'zh' に正規化する。未対応なら None。"""
    if not isinstance(lang, str):
        return None
    s = lang.strip().lower().replace("_", "-")
    if not s:
        return None
    if s in (
        "zh",
        "zh-cn",
        "zh-hans",
        "zh-sg",
        "zh-tw",
        "zh-hk",
        "zh-hant",
        "cn",
    ) or s.startswith("zh-"):
        return "zh"
    head = s.split("-", 1)[0]
    if head in ACTIVE_LANGS:
        return head
    return None


def config_path():
    """OS ごとのユーザー設定ファイル lang.json のパスを返す。"""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_DIR_NAME / USER_CONFIG_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME / USER_CONFIG_NAME
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_DIR_NAME / USER_CONFIG_NAME


def _read_config_lang():
    path = config_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, dict):
        return normalize_lang(data.get("lang"))
    return None


def _read_edition_lang(root=None):
    base = Path(root) if root is not None else _ROOT
    path = base / EDITION_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, dict):
        return normalize_lang(data.get("default_lang"))
    return None


def _detect_os_lang():
    candidates = []
    for key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = os.environ.get(key)
        if val:
            candidates.append(val)
    try:
        loc = locale.getlocale()[0]
        if loc:
            candidates.append(loc)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            primary = lang_id & 0x3FF
            # Primary language ID 0x11 = Japanese, 0x04 = Chinese
            if primary == 0x11:
                return "ja"
            if primary == 0x04:
                return "zh"
        except Exception:
            pass
    for c in candidates:
        s = str(c).strip().lower()
        if s.startswith("ja") or "japanese" in s:
            return "ja"
        if s.startswith("zh") or "chinese" in s:
            return "zh"
    return "en"


def get_lang(root=None):
    """現在の表示言語（'en' / 'ja' / 'zh'）を返す。

    優先順位:
      1. set_lang() によるプロセス内指定 / 環境変数 HALO_LANG
      2. ユーザー設定ファイル lang.json
      3. release_edition.json の default_lang（root 指定時はその配下）
      4. OS ロケール（ja -> ja, zh -> zh, それ以外 -> en）
    """
    if _CURRENT in ACTIVE_LANGS:
        return _CURRENT
    env_lang = normalize_lang(os.environ.get("HALO_LANG"))
    if env_lang is not None:
        return env_lang
    cfg_lang = _read_config_lang()
    if cfg_lang is not None:
        return cfg_lang
    ed_lang = _read_edition_lang(root=root)
    if ed_lang is not None:
        return ed_lang
    return _detect_os_lang()


def is_en(root=None):
    """現在が英語モードなら True。"""
    return get_lang(root=root) == "en"


def is_ja(root=None):
    """現在が日本語モードなら True。"""
    return get_lang(root=root) == "ja"


def is_zh(root=None):
    """現在が簡体字中国語モードなら True。"""
    return get_lang(root=root) == "zh"


def set_lang(lang, persist=False):
    """表示言語を切り替え、子プロセス継承のため HALO_LANG も更新する。"""
    global _CURRENT
    norm = normalize_lang(lang)
    if norm is None:
        allowed = ", ".join(ACTIVE_LANGS)
        raise ValueError(f"Unsupported language: {lang!r} (expected one of: {allowed})")
    _CURRENT = norm
    os.environ["HALO_LANG"] = norm
    if persist:
        path = config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"lang": norm}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return norm


def reset_lang():
    """プロセス内の上書き状態を解除する（主にテスト用）。"""
    global _CURRENT
    _CURRENT = None


def toggle_lang(persist=True):
    """ACTIVE_LANGS の順（en -> ja -> zh -> en）に言語を切り替え、HALO_LANG と必要なら設定ファイルを更新する。"""
    cur = get_lang()
    idx = ACTIVE_LANGS.index(cur) if cur in ACTIVE_LANGS else 0
    nxt = ACTIVE_LANGS[(idx + 1) % len(ACTIVE_LANGS)]
    return set_lang(nxt, persist=persist)


def lang_label(lang=None):
    """言語コードを表示名へ変換する。"""
    cur = normalize_lang(lang) if lang is not None else get_lang()
    if cur is None and isinstance(lang, str):
        return LANG_LABELS.get(lang.strip().lower(), lang)
    return LANG_LABELS.get(cur, "English")


def t(ja, en=None, zh=None, **fmt):
    """現在言語に応じた文字列を返す。zh 省略時は CATALOG_ZH -> CATALOG_EN_TO_ZH -> en -> ja。"""
    lang = get_lang()
    if lang == "en":
        text = en if en is not None else CATALOG_EN.get(ja, ja)
    elif lang == "zh":
        text = (
            zh
            if zh is not None
            else (
                CATALOG_ZH.get(ja)
                or (CATALOG_EN_TO_ZH.get(en) if en is not None else None)
                or en
                or ja
            )
        )
    else:
        text = ja
    if fmt:
        return text.format(**fmt)
    return text
