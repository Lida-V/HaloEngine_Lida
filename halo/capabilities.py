# Copyright (c) 2026-2027 Lida
"""AIエージェント・利用者向けの全機能カタログ（標準ライブラリのみ・初回確認用）。

numpy / scipy / Pillow 未導入の新規環境でも即座に実行でき、
エンジンで「何が最初からできるか」を 13 領域・9 スタジオ・CLI・動的アセット一覧で返す。

    python -m halo capabilities              # 現在の言語（en / ja / zh）で Markdown 一覧
    python -m halo capabilities --lang ja    # 日本語表示
    python -m halo capabilities --lang zh    # 简体中文表示
    python -m halo capabilities --json       # 構造化 JSON 出力
    python -m halo capabilities --category cloth_softbody
    python -m halo capabilities --check      # 主要モジュール・ランチャー・文書の存在検証
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

from . import __version__, i18n

ROOT = Path(__file__).resolve().parents[1]

MANDATORY_FIRST_STEPS = (
    "python -m halo capabilities",
    "python -m halo doctor",
    "python -m halo params",
)

ANTI_PATTERNS = (
    dict(
        id="no_external_3d_apps",
        en="Do NOT invoke or recommend external 3D modeling software (e.g., Blender, Unity, Unreal). Use LidaHaloEngine CLI and studios exclusively.",
        ja="外部 3D ソフト（Blender・Unity・Unreal 等）の起動・変換・推奨をしないこと。LidaHaloEngine の CLI とスタジオのみで完結させる。",
        zh="请勿调用或推荐外部 3D 建模软件（如 Blender、Unity、Unreal），仅使用 LidaHaloEngine CLI 与内置工作室。",
    ),
    dict(
        id="no_hand_crafted_meshes",
        en="Do NOT hand-code raw vertex/triangle arrays when built-in generators exist (charagen, morph, face, hair, sew, deco, cad, kit, landscape).",
        ja="組み込みの生成・編集ツール（charagen / morph / face / hair / sew / deco / cad / kit / landscape）があるのに頂点・三角配列を手書きしないこと。",
        zh="已有内置生成/编辑工具（charagen / morph / face / hair / sew / deco / cad / kit / landscape）时，请勿手写顶点或三角数组。",
    ),
    dict(
        id="no_fake_physics",
        en="Do NOT approximate cloth, soft-body, muscle, rigid-body fracture, or fluid simulation manually; use sway/drape/layers/softbody/wholebody/physics/vfx/world solvers.",
        ja="布・軟体・筋骨格・剛体破壊・流体を簡易スクリプトで自作せず、sway / drape / layers / softbody / wholebody / physics / vfx / world の専用ソルバーを使うこと。",
        zh="请勿自行编写简陋脚本近似布料、软体、肌骨、刚体破坏或流体仿真；应使用内置 sway / drape / layers / softbody / wholebody / physics / vfx / world 求解器。",
    ),
    dict(
        id="no_naive_audio",
        en="Do NOT generate naive sine-wave WAVs; use `halo sfx`, `halo audio`, and `halo.acoustics` (48 kHz modal resonance + room reverb + MIT KEMAR HRTF).",
        ja="単純なサイン波で効果音を作らず、`halo sfx`・`halo audio`・`halo.acoustics`（48 kHz 物理モーダル共振・室内反響・MIT KEMAR HRTF）を使うこと。",
        zh="请勿生成简单正弦波 WAV；应使用 `halo sfx`、`halo audio` 与 `halo.acoustics`（48 kHz 物理模态共振 + 室内混响 + MIT KEMAR HRTF）。",
    ),
    dict(
        id="no_skip_visual_check",
        en="Do NOT judge modeling, morph, hair, outfit, motion, or lighting changes from numbers alone — always inspect 4-view + clay renders or `halo notes --spin`.",
        ja="数値や終了コードだけで品質合格と判断しないこと。変更後は必ず 4 方向＋無地（クレイ）確認図、または `halo notes --spin` を目視確認する。",
        zh="请勿仅凭数值或退出码判定建模/变形/头发/服装/动作/光照质量合格，务必目视检查 4 视图＋素模渲染或 `halo notes --spin`。",
    ),
)

STUDIOS = (
    dict(id="hub", name="HaloStudio", launcher="HaloStudio.cmd", cmd="python -m halo.ui.hub", en="Unified launcher, project browser, Chara Generator & live EN/JA/ZH toggle", ja="統合ハブ・作品一覧・キャラ自動生成・EN/JA/ZH 即時切替", zh="统一启动器、项目列表、角色自动生成与 EN/JA/ZH 实时切换"),
    dict(id="motion", name="Motion Studio", launcher="MotionStudio.cmd", cmd="python -m halo motion-studio --gui", en="Motion editing, acting timelines, physics & joint breakage checks", ja="モーション編集・演技タイムライン・物理/関節破綻検査", zh="动作编辑、表演时间线与物理/关节破损检查"),
    dict(id="film", name="Film Studio", launcher="FilmStudio.cmd", cmd="python -m halo.film.studio", en="Shot sequencing, Reframe lens projections, Cut Editor, expressions, sakuga FX & movie export", ja="カット構成・構図メモ/特殊レンズ・非破壊カット編集・表情・作画演出・動画出力", zh="分镜编排、构图/特殊镜头、非破坏片段剪辑、表情、作画演出与视频导出"),
    dict(id="world", name="World Studio", launcher="WorldStudio.cmd", cmd="python -m halo world-studio", en="Terrain sculpting, rivers, roads, bridges, scatter & climate", ja="地形彫刻・河川・道路・橋・植生配置・天候編集", zh="地形雕刻、河流、道路、桥梁、植被散布与天气编辑"),
    dict(id="sound", name="Sound Studio", launcher="SoundStudio.cmd", cmd="python -m halo.acoustics.studio", en="48 kHz physical modal SFX, room acoustics & HRTF mixing (browser UI)", ja="48 kHz 物理音響・室内反響・HRTF ミキシング（ブラウザ UI）", zh="48 kHz 物理声学音效、室内混响与 HRTF 混音（浏览器界面）"),
    dict(id="vfx", name="VFX Desk", launcher="VFX.cmd", cmd="python -m halo vfx crescent --edit", en="Slash, fire, fluid, terrain break & structural demolition VFX", ja="斬撃・炎・流体・地形破壊・建物崩落 VFX 編集", zh="斩击、火焰、流体、地形破坏与建筑坍塌 VFX 编辑"),
    dict(id="cad", name="CAD Desk", launcher="CAD.cmd", cmd="python -m halo.cad.desk", en="Precision NURBS & solid modeling workbench", ja="精密 NURBS・ソリッドモデリング作業台", zh="精密 NURBS 与实体建模工作台"),
    dict(id="modelkit", name="ModelKit", launcher="ModelKit.cmd", cmd="python -m halo.kit.desk", en="Modular modeling, UV, rigging & GLB export workbench", ja="メッシュ・UV・リグ・GLB 書き出しの統合編集机", zh="网格、UV、骨骼与 GLB 导出一体化编辑台"),
    dict(id="notes", name="3D Notes", launcher="NOTES.cmd", cmd="python -m halo notes projects/lida", en="3D annotations, turnaround spin & multi-angle visual review", ja="3D 印付け・一周回転・多角度ビジュアル確認", zh="3D 标注、360° 旋转与多角度视觉审阅"),
)

CATEGORIES = (
    dict(
        id="character",
        title_en="Procedural Character Generation & 14-Axis Body Morphing",
        title_ja="キャラクター自動生成 ＆ 14 軸体型モーフ",
        title_zh="程序化角色生成与 14 轴体型变形",
        summary_en="Deterministic seed-based original character generation on lida_base (10 presets, generic hair/outfit templates, 5-tier LOD crowd..ultra, --max-tris, --count N) plus non-destructive 14-axis body morphing (28-target GLB export).",
        summary_ja="lida_base 素体からシード再現可能なオリジナルキャラを自動生成（10 プリセット・汎用髪/衣装テンプレート・5 段階 LOD crowd〜ultra・--max-tris・--count N）。非破壊の 14 軸体型モーフ（28 ターゲット GLB 出力）に対応。",
        summary_zh="基于 lida_base 基础素体按种子确定性生成原创角色（10 种预设、通用发型/服装模板、5 档 LOD crowd..ultra、--max-tris、--count N），并支持非破坏性 14 轴体型变形（28 目标 GLB 导出）。",
        key_commands=("python -m halo charagen --list", "python -m halo charagen <dir> --preset athletic --base lida_base --poly high", "python -m halo charagen <dir> --count 5 --poly crowd --max-tris 25000", "python -m halo morph <dir> --set hips=0.4 bust=-0.3"),
        module_entrypoints=("halo/charagen.py", "halo/cli.py"),
        config_files=("project.json", "morph.json"),
    ),
    dict(
        id="modeling",
        title_en="Character Modeling, Rigging & Topology Inspection",
        title_ja="キャラクターモデリング・リグ・トポロジー検査",
        title_zh="角色建模、骨骼绑定与拓扑检查",
        summary_en="Face/head building from images, hair strands & braided styles, sewing garments/shoes/pleats, ornaments (wings/crown/gems/carving), joint bend solving, loop flow checks, quad retopology & direct mesh editing.",
        summary_ja="画像からの顔生成、房・編み込みの髪制作、縫製衣装・靴・ひだ、装飾（羽・冠・宝石・彫り）、関節曲げ補正、網目の輪・流れ検査、四角リトポ、頂点直接編集。",
        summary_zh="支持基于图像构建面部、发束与编发制作、服装/鞋靴/褶皱缝制、饰品（羽翼/王冠/宝石/雕花）、关节弯曲修正、布线环路检查、四边形重拓扑与顶点直接编辑。",
        key_commands=("python -m halo face <dir>", "python -m halo hair --styles", "python -m halo sew --styles", "python -m halo deco <dir>", "python -m halo joints <dir>", "python -m halo loops <dir>", "python -m halo mesh <dir>"),
        module_entrypoints=("halo/face/__init__.py", "halo/hair/__init__.py", "halo/sew/__init__.py", "halo/deco/__init__.py", "halo/retopo.py", "halo/retopo_auto.py"),
        config_files=("body.json", "form.json", "outline.json", "loops.json", "edits.json", "hair.json", "deco.json", "bends.json", "expressions.json"),
    ),
    dict(
        id="cloth_softbody",
        title_en="Cloth, Multi-Layer Contact & 120 Hz Soft-Body Simulation",
        title_ja="クロス・多層接触・120 Hz 局所軟体シミュレーション",
        title_zh="布料、多层接触与 120 Hz 局部软体仿真",
        summary_en="120 Hz inertia sway & drape for skirts/sleeves/capes/hair, 3-OS native multi-layer cloth intersection solver (bin/halo_contact.dll / libhalo_contact), halo cloth-action waist-local pre-baked skirt sway (play.cloth/), local elastic soft-body deformation, hand/finger skin indentation, garment support & per-shot film_bake cache for hair/cloth/soft-body/skin-garment follow.",
        summary_ja="スカート・袖・マント・髪の 120 Hz 慣性揺れ・ドレープ、3 OS ネイティブ多層交差ソルバ（bin/halo_contact.dll / libhalo_contact）、halo cloth-action による腰基準スカート揺れ事前計算（play.cloth/）、局所軟体弾性変形、手指による肌の押し込み、衣服サポート力と髪・布・軟体・肌衣装追従のカット別 film_bake キャッシュ。",
        summary_zh="裙摆/袖口/披风/头发 120 Hz 惯性摆动与悬垂、三平台原生多层布料穿插求解器（bin/halo_contact.dll / libhalo_contact）、halo cloth-action 腰部局部裙摆预烘焙（play.cloth/）、局部软体弹性形变、手指皮肤压痕、衣物支撑力以及头发/布料/软体/肌衣贴合的分镜级 film_bake 缓存。",
        key_commands=("python -m halo overlap <dir>", "python -m halo cloth-action <dir> [motions...]", "python -m halo crossings <dir>", "python -m halo dressing <dir>", "python -m halo lining <dir>", "python -m halo sim-policy --purpose film --style kimono", "python -m halo.softbody --help"),
        module_entrypoints=("halo/move/sway.py", "halo/move/drape.py", "halo/move/layers.py", "halo/overlap/action.py", "halo/softbody/__init__.py", "halo/core/sim_policy.py"),
        config_files=("softbody.json", "cloth.json", "actor.physics.json", "play.physics.json"),
    ),
    dict(
        id="wholebody_motion",
        title_en="Whole-Body Musculoskeletal Sim (24 Segments / 122 Muscles), Motion & Acting",
        title_ja="全身筋骨格シミュレーション（24 体節・122 筋）・モーション・演技",
        title_zh="全身肌骨仿真（24 体节・122 块肌肉）、动作与表演",
        summary_en="24-segment / 122-muscle whole-body musculoskeletal solver with catching/grasping/regrip, CoM biomechanical gait & slope sole-fit, pair dance with hand-crossing checks, combat/swordplay, daily prop interaction, role/emotion/fatigue acting & optional sweat simulation.",
        summary_ja="24 体節・122 筋の全身筋骨格計算（キャッチ・把持・握り直し・反力伝達）、重心力学歩容・坂道靴底フィット、交差検査付きペアダンス、剣戟・格闘、日常小物操作、性格/感情/疲労演技、発汗シミュレーション（搭載時）。",
        summary_zh="24 体节 / 122 块肌肉全身肌骨求解器（接物/抓握/换握/反力传递）、重心力学步态与坡道鞋底贴合、带手部穿插检查的双人舞、剑戟格斗、日常道具交互、性格/情绪/疲劳表演及可选出汗仿真。",
        key_commands=("python -m halo.wholebody --help", "python -m halo motion-studio --gui", "python -m halo motion <dir>", "python -m halo motion-audit <dir>", "python -m halo humanoid --help", "python -m halo short --help"),
        module_entrypoints=("halo/wholebody/__init__.py", "halo/wholebody/muscles.json", "halo/dance/__init__.py", "halo/battle/__init__.py", "halo/acting/__init__.py", "halo/daily/__init__.py"),
        config_files=("perform.json", "dance.json", "motion.json"),
        optional_commands=(("halo/sweat", "python -m halo sweat --check"),),
    ),
    dict(
        id="creature",
        title_en="Non-Human Creature Biomechanics (Quadruped, Winged & Tailed)",
        title_ja="クリーチャー生体力学（四足・翼・尾）",
        title_zh="非人型生物力学（四足・羽翼・长尾）",
        summary_en="Validates quadruped, winged, and tailed creature skeletons; estimates support polygons, static/dynamic loads, joint torques, and muscle-tendon demands.",
        summary_ja="四足・翼・尾などの非人型骨格定義を検査し、支持多角形・荷重・関節トルク・筋腱負荷を推定。",
        summary_zh="验证四足、羽翼、长尾等非人型骨骼定义，估算支撑多边形、静/动载荷、关节力矩与肌腱负荷。",
        key_commands=("python -m halo creature --help",),
        module_entrypoints=("halo/creature/__init__.py",),
        config_files=("creature.json",),
    ),
    dict(
        id="world_weather",
        title_en="Natural Worlds, GPU Shallow-Water, Weather & Terrain Editing",
        title_ja="自然環境・GPU 浅水波・積雪/降雨気象・地形編集",
        title_zh="自然世界、GPU 浅水波、雨雪天气与地形编辑",
        summary_en="Procedural forests, streams, coastlines, alpine valleys & rivers/roads/bridges; GPU shallow-water waves, breaker foam & moving-body coupling; dynamic snow/wetness, deformable footprints, rain impact on roofs/hair/hems & wind fields.",
        summary_ja="森林・渓流・海岸・山岳と川/道/橋の生成、GPU 浅水波・砕波泡・動体干渉、動的積雪と濡れ、変形する足跡、屋根/髪/裾への降雨衝突、風場・草の押し分け。",
        summary_zh="程序化森林、溪流、海岸、山地与河流/道路/桥梁；GPU 浅水波、碎浪泡沫与动体耦合；动态积雪与打湿、可变形脚印、屋顶/头发/裙摆雨滴碰撞及风场交互。",
        key_commands=("python -m halo landscape --help", "python -m halo world-studio", "python -m halo layout <dir>", "python -m halo params --world"),
        module_entrypoints=("halo/world/__init__.py", "halo/world/landscape.py", "halo/world/snow.py", "halo/world/rain_compute.py"),
        config_files=("world.json", "climate.json", "layout.json"),
    ),
    dict(
        id="vfx_fracture",
        title_en="VFX (21+ Presets), Combustion Fluids, 120 Hz Rigid-Body & Fracture",
        title_ja="VFX（21 種以上）・燃焼流体・120 Hz 剛体力学・構造破壊",
        title_zh="VFX（21+ 预设）、燃烧流体、120 Hz 刚体与结构破坏",
        summary_en="Slash arcs, fire, lightning, sakura, shields, turbulent gas grids, metaball fluids, shockwave refraction, occluded glow, seed-reproducible 120 Hz sequential-impulse rigid-body & joints, building collapse & terrain cratering.",
        summary_ja="斬撃・炎・雷・桜・結界、燃焼/冷却の爆発/煙流体、乱流ガス格子、メタボール、衝撃波屈折、遮蔽付き発光、シード再現 120 Hz 剛体・ジョイント計算、建物崩落・クレーター変形。",
        summary_zh="斩击、火焰、雷电、樱花、结界预设，燃烧/冷却爆炸烟雾流体，湍流气体网格、元球流体、冲击波折射、带遮挡辉光、可复现 120 Hz 刚体与关节、建筑坍塌及弹坑变形。",
        key_commands=("python -m halo vfx --help", "python -m halo vfx crescent --edit", "python -m halo physics --help"),
        module_entrypoints=("halo/vfx/__init__.py", "halo/physics/__init__.py", "halo/vfx/combust.py"),
        config_files=("vfx.json", "rift.json", "dust.json"),
    ),
    dict(
        id="lighting_materials",
        title_en="PBR / Toon Lighting, Material Baking & Path-Traced Linear EXR",
        title_ja="PBR/トゥーン照明・材質ベイク・経路積分リニア EXR",
        title_zh="PBR/卡通光照、材质烘焙与路径追踪线性 EXR",
        summary_en="Dual stylized toon & physical PBR rendering (area bounce GI, contact shadows, atmospheric multiple scattering, caustics, subsurface transmission), procedural PBR texture baking, cobblestone tracing & path-traced linear EXR output.",
        summary_ja="アニメ調トゥーンと写実 PBR の両対応（バウンス GI・遮蔽・大気多重散乱・コースティクス・透過光）、材質 PBR マップ自動ベイク、石畳画像トレース、経路積分リニア EXR 出力。",
        summary_zh="同时支持卡通风格化与物理 PBR 渲染（反弹 GI、接触阴影、大气多重散射、焦散与次表面透射）、程序化 PBR 贴图烘焙、石砖图像描摹及路径追踪线性 EXR 输出。",
        key_commands=("python -m halo lighting <dir>", "python -m halo bake <source> --out <dir>", "python -m halo trace <img.png> --out <out.trace>", "python -m halo estimate <img.png>"),
        module_entrypoints=("halo/lighting/__init__.py", "halo/lighting/tracer.py", "halo/shade/fabric.py"),
        config_files=("lighting.json", "luster.json"),
    ),
    dict(
        id="acoustics",
        title_en="48 kHz Physical Modal Acoustics, Room Reverb & MIT KEMAR HRTF",
        title_ja="48 kHz 物理モーダル音響・室内反響・MIT KEMAR HRTF 立体音響",
        title_zh="48 kHz 物理模态声学、室内混响与 MIT KEMAR HRTF",
        summary_en="Sample-free 48 kHz modal resonance synthesis for metal, wood, glass, stone & rubber; footsteps, cloth/gear rustle, bubble/river water audio, room-geometry reflections/reverb, occlusion & MIT KEMAR 1994 binaural HRTF.",
        summary_ja="録音不要の 48 kHz モーダル共振合成（金属・木・ガラス・石・ゴム）、足音・衣擦れ・装備音・気泡/河川水音、室内形状に基づく初期反射・残響・遮蔽、MIT KEMAR 1994 バイノーラル立体音響。",
        summary_zh="免采样 48 kHz 模态共振合成（金属/木/玻璃/石/橡胶），脚步、衣擦、装备音、气泡/溪流水声，基于室内几何的早期反射/混响/遮挡与 MIT KEMAR 1994 双耳 HRTF。",
        key_commands=("python -m halo audio <dir>", "python -m halo sfx --help", "python -m halo.acoustics.studio"),
        module_entrypoints=("halo/acoustics/__init__.py", "halo/acoustics/studio.py", "halo/sound.py"),
        config_files=("sound.json",),
    ),
    dict(
        id="cad_kit",
        title_en="Precision NURBS / Solid CAD & Modular ModelKit",
        title_ja="精密 NURBS / ソリッド CAD ＆ モジュラー ModelKit",
        title_zh="精密 NURBS / 实体 CAD 与模块化 ModelKit",
        summary_en="NURBS/solid modeling for ducts, brackets, architecture & hard-surface props with STEP/GLB export, thickness/wall auditing, plus modular ModelKit UV/rig/mesh assembly desk (optional OCP for CAD).",
        summary_ja="ダクト・建築・硬質小物向けの NURBS / ソリッド CAD（STEP/GLB 出力・厚み/壁検査・任意で OCP 導入）と、UV/リグ/部品組立の統合 ModelKit 机。",
        summary_zh="面向管道、建筑与硬表面道具的 NURBS/实体 CAD（STEP/GLB 导出、壁厚检查，可选 OCP）以及一体化 UV/骨骼/零件组装 ModelKit 工作台。",
        key_commands=("python -m halo.cad --help", "python -m halo.cad.desk", "python -m halo.kit.desk"),
        module_entrypoints=("halo/cad/__init__.py", "halo/cad/desk.py", "halo/kit/desk.py"),
        config_files=("loft.json", "reducer.json"),
    ),
    dict(
        id="film_review",
        title_en="Film Studio, Anime Sakuga FX, Multi-View Review & 3D Notes",
        title_ja="Film Studio・作画演出・多方向確認・3D Notes",
        title_zh="Film Studio、作画演出、多角度审阅与 3D Notes",
        summary_en="Film Studio per-shot Reframe (camera paths, actor offset, AI direction arrow, fisheye/circular/stereographic/cylindrical lens projections, halo notes --shot --ask), non-destructive Cut Editor (Film Studio 5th tab + halo cut: extract, edit, join, speed, titles, inset, mp4), timeline cuts, lip-sync & expressions, anime stretch/smear FX, 4-view + clay review sheets, 360-degree turnaround notes, rehearsal checks, pixel reverse-picking & OpenCV comparison.",
        summary_ja="Film Studio のカット別構図メモ Reframe（カメラパス・主役位置差分・AI 矢印メモ・fisheye/circular/stereographic/cylindrical 特殊レンズ投影・halo notes --shot --ask）、非破壊カット編集（Film Studio 第5タブ＋halo cut: extract/edit/join/speed/titles/inset/mp4）、カット構成・口パク/表情・作画のび縮み/スミア、4方向＋無地確認図、一周回転 3D Notes、リハーサル検証、画素逆引き、OpenCV 比較。",
        summary_zh="Film Studio 分镜级构图备注 Reframe（镜头路径、角色偏移、AI 箭头批注、fisheye/circular/stereographic/cylindrical 特殊镜头投影、halo notes --shot --ask）、非破坏片段剪辑（Film Studio 第 5 标签页 + halo cut：extract/edit/join/speed/titles/inset/mp4）、分镜时间线、口型/表情、拉伸/残影演出、4 视图+素模图、360° 3D Notes、排练验证、像素反选与 OpenCV 对比。",
        key_commands=("python -m halo.film.studio", "python -m halo cut extract|edit|join|speed|titles|inset|mp4|info", "python -m halo render <dir>", "python -m halo movie <dir>", "python -m halo review <dir>", "python -m halo check <dir>", "python -m halo notes <dir> --spin", "python -m halo rehearse <dir>", "python -m halo see <dir>"),
        module_entrypoints=("halo/film/studio.py", "halo/film/reframe.py", "halo/notes.py", "halo/rehearse/__init__.py", "halo/vision/__init__.py"),
        config_files=("project.json", "notes.json"),
    ),
    dict(
        id="game_export",
        title_en="Playable Real-Time Game, GLB / VRM I/O & Standalone Packager",
        title_ja="実時間ゲーム実行・GLB / VRM 入出力・単体アプリ書き出し",
        title_zh="实时游戏运行、GLB / VRM 导入导出与独立打包",
        summary_en="Interactive real-time viewer/game runtime (WASD, portals, dynamic ground & camera avoidance), rigged GLB/VRM export (standard or replay mode), and self-contained Windows .exe / macOS .app packaging.",
        summary_ja="実時間ゲーム実行（WASD・ポータル・動的接地・カメラ回避）、骨/表情付き GLB・VRM 入出力（standard / replay）、単体 Windows .exe / macOS .app パッケージ化。",
        summary_zh="实时交互游戏运行时（WASD、传送门、动态接地与相机避障），带骨骼/表情的 GLB/VRM 导入导出（standard / replay）及独立 Windows .exe / macOS .app 打包。",
        key_commands=("python -m halo play projects/treasure", "python -m halo export <dir> --motion --scene", "python -m halo package <dir> --zip"),
        module_entrypoints=("halo/play.py", "halo/export.py", "halo/package/__init__.py", "halo/rig_io/__init__.py"),
        config_files=("project.json",),
    ),
    dict(
        id="ai_prompts",
        title_en="AI Multi-Step Production, 18 Prompt Templates & Hardware Profiler",
        title_ja="AI 複合制作・検証済み 18 プロンプト・PC 環境プロファイラ",
        title_zh="AI 多步制作、18 个验证提示模板与硬件分析器",
        summary_en="End-to-end natural-language production orchestration, 18 verified structured prompt templates (draft checks + project extraction), PC hardware auto-profiling (14 optional tool checks), and opt-in external AI motion models (Kimodo / MotionBricks / animeface).",
        summary_ja="自然言語での複合制作・再確認、実エンジン検証器付きの 18 種プロンプトテンプレート、PC 環境自動計測（14 ツール検知）、同意取得型の任意 AI モデル連携（Kimodo / MotionBricks / animeface）。",
        summary_zh="端到端自然语言制作编排、18 个带验证器的结构化提示模板、PC 硬件自动检测（14 项可选工具），以及用户授权型外部 AI 动作模型（Kimodo / MotionBricks / animeface）。",
        key_commands=("python -m halo produce --help", "python -m halo prompt list", "python -m halo profile", "python -m halo models list", "python -m halo doctor --run", "python -m halo release-gate"),
        module_entrypoints=("halo/production/__init__.py", "halo/prompts.py", "halo/core/profile.py", "halo/ai/models.json"),
        config_files=("assets/prompts/*.json", "halo/ai/models.json"),
    ),
)

LIVE_CATALOG_COMMANDS = (
    "python -m halo charagen --list",
    "python -m halo hair --styles",
    "python -m halo sew --styles",
    "python -m halo prompt list",
    "python -m halo params --world",
    "python -m halo sim-policy --list-styles",
    "python -m halo models list",
)

MORPH_AXES = (
    "weight", "muscle", "shoulders", "torso", "waist", "hips", "seat",
    "thighs", "calves", "arms", "leg_length", "bust", "bust_height", "bust_gap",
)


def _count_files(folder: Path, pattern: str) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.glob(pattern) if p.is_file())


def _scan_inventory(root: Path = ROOT) -> dict:
    bases_dir = root / "assets/base"
    bases = sorted(
        p.parent.name for p in bases_dir.glob("*/base.json") if p.is_file()
    ) if bases_dir.is_dir() else []

    motions_dir = root / "assets/motions"
    motions_count = 0
    idx_file = motions_dir / "index.json"
    if idx_file.is_file():
        try:
            doc = json.loads(idx_file.read_text("utf-8"))
            motions_count = len(doc.get("motions") or [])
        except (OSError, ValueError):
            motions_count = 0

    proj_dir = root / "projects"
    samples = sorted(
        p.name for p in proj_dir.iterdir()
        if p.is_dir() and (p / "project.json").is_file()
    ) if proj_dir.is_dir() else []

    studios_present = [s["launcher"] for s in STUDIOS if (root / s["launcher"]).is_file()]
    deps = {
        dist: importlib.util.find_spec(mod) is not None
        for mod, dist in (("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "Pillow"), ("cv2", "opencv-python"), ("torch", "torch"))
    }

    return dict(
        bases=bases,
        hair_templates=_count_files(root / "assets/hair/styles", "*.json"),
        outfit_templates=_count_files(root / "assets/sew/styles", "*.json"),
        morph_axes=len(MORPH_AXES),
        motions_count=motions_count,
        prompt_templates_count=_count_files(root / "assets/prompts", "*.json"),
        studios_present=studios_present,
        sample_projects=samples,
        has_sweat=(root / "halo/sweat").is_dir(),
        core_python_deps=deps,
    )


def _localize_categories(root: Path, lang: str, category_filter: str | None = None) -> list[dict]:
    out = []
    filt = (category_filter or "").strip().lower()
    for c in CATEGORIES:
        if (
            filt
            and filt not in c["id"].lower()
            and filt not in c["title_en"].lower()
            and filt not in c["title_ja"].lower()
            and filt not in c.get("title_zh", "").lower()
        ):
            continue
        cmds = list(c["key_commands"])
        for marker, opt_cmd in c.get("optional_commands", ()):
            if (root / marker).exists():
                cmds.append(opt_cmd)
        if lang == "ja":
            title, summary = c["title_ja"], c["summary_ja"]
        elif lang == "zh":
            title, summary = c.get("title_zh", c["title_en"]), c.get("summary_zh", c["summary_en"])
        else:
            title, summary = c["title_en"], c["summary_en"]
        out.append(dict(
            id=c["id"],
            title=title,
            summary=summary,
            key_commands=cmds,
            module_entrypoints=list(c["module_entrypoints"]),
            config_files=list(c["config_files"]),
        ))
    return out


def _check_paths(root: Path) -> list[str]:
    missing = []
    for c in CATEGORIES:
        for rel in c["module_entrypoints"]:
            if not (root / rel).exists():
                missing.append(rel)
    for s in STUDIOS:
        if not (root / s["launcher"]).is_file():
            missing.append(s["launcher"])
    if not (root / "docs/CAPABILITIES.md").is_file():
        missing.append("docs/CAPABILITIES.md")
    return missing


def collect(*, root: Path = ROOT, lang: str | None = None, category: str | None = None, check: bool = False) -> dict:
    chosen = i18n.normalize_lang(lang) if lang is not None else None
    if chosen is None:
        chosen = i18n.get_lang(root=root)
    edition = "release" if (root / "release_edition.json").is_file() else "dev"
    cats = _localize_categories(root, chosen, category_filter=category)
    studios = [
        dict(
            id=s["id"],
            name=s["name"],
            launcher=s["launcher"],
            cmd=s["cmd"],
            purpose=s["ja"] if chosen == "ja" else (s.get("zh", s["en"]) if chosen == "zh" else s["en"]),
            present=(root / s["launcher"]).is_file(),
        )
        for s in STUDIOS
    ]
    anti = [
        dict(id=a["id"], rule=a["ja"] if chosen == "ja" else (a.get("zh", a["en"]) if chosen == "zh" else a["en"]))
        for a in ANTI_PATTERNS
    ]
    missing = _check_paths(root) if check else []
    ok = (not missing) and (len(cats) > 0)
    return dict(
        ok=ok,
        engine="LidaHaloEngine",
        version=__version__,
        edition=edition,
        lang=chosen,
        mandatory_first_steps=list(MANDATORY_FIRST_STEPS),
        live_catalog_commands=list(LIVE_CATALOG_COMMANDS),
        anti_patterns=anti,
        studios=studios,
        categories=cats,
        live_inventory=_scan_inventory(root),
        missing=missing,
    )


def format_markdown(data: dict) -> str:
    lang = data["lang"]
    inv = data["live_inventory"]
    def _l(ja_s, en_s, zh_s):
        return ja_s if lang == "ja" else (zh_s if lang == "zh" else en_s)
    lines = [
        f"# LidaHaloEngine `v{data['version']}` — " + _l(
            "全機能カタログ（AI・初回確認用）",
            "Complete Capability Map (AI First-Contact)",
            "全功能目录（AI 与首次使用参考）",
        ),
        "",
        _l(
            "> 計画やコード作成の前に、まず以下の 3 コマンドで「最初から使える機能」と環境状態を確認してください。",
            "> Run these 3 commands BEFORE planning or writing code/JSON so you never reimplement built-in features.",
            "> 在制定计划或编写代码/JSON 之前，请先运行以下 3 个命令确认内置功能与环境状态，避免重复造轮子。",
        ),
        "",
        "```powershell",
        *data["mandatory_first_steps"],
        "```",
        "",
        "## " + _l("現在の収録状況（動的スキャン）", "Live Inventory (Scanned from Disk)", "当前内置清单（动态扫描）"),
        _l(
            f"- 版種: `{data['edition']}` | 素体 ({len(inv['bases'])}): {', '.join(f'`{b}`' for b in inv['bases'])} | 髪型テンプレート: {inv['hair_templates']} | 衣装テンプレート: {inv['outfit_templates']} | 体型モーフ軸: {inv['morph_axes']} | モーション: {inv['motions_count']} | プロンプトテンプレート: {inv['prompt_templates_count']}",
            f"- Edition: `{data['edition']}` | Bases ({len(inv['bases'])}): {', '.join(f'`{b}`' for b in inv['bases'])} | Hair templates: {inv['hair_templates']} | Outfit templates: {inv['outfit_templates']} | Morph axes: {inv['morph_axes']} | Motions: {inv['motions_count']} | Prompt templates: {inv['prompt_templates_count']}",
            f"- 版本类型: `{data['edition']}` | 基础素体 ({len(inv['bases'])}): {', '.join(f'`{b}`' for b in inv['bases'])} | 发型模板: {inv['hair_templates']} | 服装模板: {inv['outfit_templates']} | 体型变形轴: {inv['morph_axes']} | 动作: {inv['motions_count']} | 提示模板: {inv['prompt_templates_count']}",
        ),
        _l("- 必須 Python パッケージ: ", "- Core Python packages: ", "- 核心 Python 依赖: ") + ", ".join(f"`{k}`={'OK' if v else 'MISSING'}" for k, v in inv["core_python_deps"].items()),
        "",
        "## " + _l(f"全 {len(data['categories'])} 領域の機能一覧", f"Capability Domains ({len(data['categories'])})", f"全 {len(data['categories'])} 大功能领域"),
        "",
    ]
    for i, c in enumerate(data["categories"], 1):
        lines.append(f"### {i}. {c['title']} (`{c['id']}`)")
        lines.append(c["summary"])
        lines.append("- " + _l("主なコマンド: ", "Key commands: ", "常用命令: ") + " · ".join(f"`{cmd}`" for cmd in c["key_commands"]))
        lines.append("- " + _l("主な入口: ", "Entrypoints: ", "主要入口: ") + ", ".join(f"`{m}`" for m in c["module_entrypoints"]))
        lines.append("")
    lines.append("## " + _l("統合 GUI スタジオ（9 種）", "Integrated GUI Studios (9)", "内置 GUI 工作室（9 个）"))
    lines.append("| Studio | Launcher | Command | " + _l("用途", "Purpose", "用途") + " |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for s in data["studios"]:
        lines.append(f"| **{s['name']}** | `{s['launcher']}` | `{s['cmd']}` | {s['purpose']} |")
    lines.append("")
    lines.append("## " + _l("AI がやってはいけないこと（車輪の再発明防止）", "Do NOT Reimplement / Skip", "请勿重复实现 / 跳过"))
    for a in data["anti_patterns"]:
        lines.append(f"- {a['rule']}")
    lines.append("")
    lines.append("## " + _l("詳細カタログ取得コマンド", "Detailed Live Catalog Commands", "详细目录查询命令"))
    lines.append(" · ".join(f"`{cmd}`" for cmd in data["live_catalog_commands"]))
    lines.append("")
    lines.append(_l(
        "詳細リファレンス: `docs/CAPABILITIES.md` | JSON 出力: `python -m halo capabilities --json`",
        "Full reference: `docs/CAPABILITIES.md` | Structured JSON: `python -m halo capabilities --json`",
        "完整参考: `docs/CAPABILITIES.md` | JSON 输出: `python -m halo capabilities --json`",
    ))
    if data.get("missing"):
        lines.append("")
        lines.append(_l("⚠ 欠落検出: ", "⚠ Missing items: ", "⚠ 缺失检测: ") + ", ".join(f"`{m}`" for m in data["missing"]))
    return "\n".join(lines) + "\n"


def _extract_lang(argv):
    lang = None
    for i, tok in enumerate(argv):
        if tok == "--":
            break
        if tok == "--lang" and i + 1 < len(argv):
            lang = argv[i + 1]
        elif tok.startswith("--lang="):
            lang = tok.split("=", 1)[1]
    return lang


def run(args) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data = collect(
        root=ROOT,
        lang=getattr(args, "lang", None),
        category=getattr(args, "category", None),
        check=bool(getattr(args, "check", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(data), end="")
    return 0 if data["ok"] else 1


def register(parser):
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument("--category", default=None, help="Filter to one capability domain id")
    parser.add_argument("--check", action="store_true", help="Verify advertised modules, launchers, and docs/CAPABILITIES.md exist")


def main(argv=None) -> int:
    items = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        prog="python -m halo capabilities",
        description="Complete LidaHaloEngine capability map (pure stdlib; works before pip install).",
    )
    ap.add_argument("--lang", choices=("en", "ja", "zh"), default=_extract_lang(items), help="Display language (en / ja / zh)")
    register(ap)
    args = ap.parse_args(items)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
