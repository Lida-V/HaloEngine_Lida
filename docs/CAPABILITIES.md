# LidaHaloEngine — Complete Capability Map / 全機能カタログ

**English** | [日本語](#日本語) | [简体中文](#简体中文)

> **MANDATORY FIRST STEP FOR AI AGENTS:** Run `python -m halo capabilities` (or `python -m halo capabilities --json`) and `python -m halo doctor` **before** planning, coding, or generating assets. `halo capabilities` uses **zero external packages** (works even before `pip install -r requirements.txt`) and reports every built-in subsystem and live asset count on disk.

```powershell
python -m halo capabilities          # Categorized capability map (EN/JA/ZH)
python -m halo capabilities --json   # Machine-readable JSON with live inventory
python -m halo doctor                # Fast OS readiness check
python -m halo params                # All project.json parameters & valid ranges
```

---

## English

### 13 Integrated Capability Domains

| # | Domain (`--category`) | What LidaHaloEngine Already Includes | Primary Commands |
| :---: | :--- | :--- | :--- |
| 1 | **Character Generation & Morphing** (`character`) | Deterministic `halo charagen` on `lida_base` (10 presets, generic hair & sewing outfit templates, 5-tier pure-Python LOD `crowd`..`ultra`, `--max-tris`, `--count N`) + 14-axis non-destructive body morphing (`morph.json`, 28-target GLB export). | `charagen --list`, `charagen`, `morph` |
| 2 | **Character Modeling & Topology** (`modeling`) | Face/head building from images, hair strands/braids, sewing outfits/shoes/pleats, ornaments (wings/crown/gems/carving), bend solving, loop flow checks, quad retopology & direct mesh editing. | `face`, `hair`, `sew`, `deco`, `joints`, `hips`, `bends`, `loops`, `mesh`, `edit`, `modifiers`, `halo.retopo` |
| 3 | **Cloth & 120 Hz Soft-Body** (`cloth_softbody`) | Zero-setup 3-OS native multi-layer cloth solver (`bin/halo_contact.dll` / `libhalo_contact.so`/`.dylib`), 120 Hz sway & drape, multi-layer intersection & lining repair, local elastic soft-body, hand indentation, `halo cloth-action` (`play.cloth/` 60 Hz waist-local skirt sway interpolated at 120 Hz), and per-shot `film_bake` cache (cloth/hair/soft-body/VFX/120 Hz fracture). | `cloth-action`, `overlap`, `crossings`, `dressing`, `lining`, `sim-policy`, `python -m halo.softbody` |
| 4 | **Whole-Body Musculoskeletal & Motion** (`wholebody_motion`) | 24-segment / 122-muscle whole-body solver (catching, grasping, regrip, reaction transfer), CoM biomechanical gait & slope sole-fit, pair dance w/ crossing checks, swordplay/combat, daily props & role/emotion/fatigue acting. | `python -m halo.wholebody`, `motion-studio --gui`, `motion`, `motion-audit`, `humanoid`, `short` |
| 5 | **Creature Biomechanics** (`creature`) | Quadruped, winged & tailed skeleton validation, support polygon, static/dynamic loads, joint torques & muscle-tendon estimation. | `creature` |
| 6 | **Natural Worlds & Weather** (`world_weather`) | Procedural forests, streams, coastlines, valleys, rivers/roads/bridges; GPU shallow-water waves, breaker foam & moving-body coupling; dynamic snow/wetness, deformable footprints, rain impact on roofs/hair/hems & wind fields. | `landscape`, `world-studio`, `layout`, `params --world` |
| 7 | **VFX, Fluids & 120 Hz Fracture** (`vfx_fracture`) | 21+ VFX presets (slash, fire, lightning, sakura, shield), combustion/cooling fire-smoke fluid sim, turbulent gas grids, metaballs, shockwave refraction, 120 Hz rigid-body & joints, building collapse & terrain craters. | `vfx`, `physics`, `halo.vfx.combust` |
| 8 | **Lighting, Baking & Path Tracing** (`lighting_materials`) | Toon & PBR rendering (bounce GI, contact shadows, spectral atmospheric multiple scattering, caustics, subsurface transmission), procedural PBR texture baking, cobblestone tracing & path-traced linear EXR output. | `lighting`, `bake`, `trace`, `estimate` |
| 9 | **48 kHz Physical Acoustics & HRTF** (`acoustics`) | Sample-free 48 kHz modal resonance synthesis (metal, wood, glass, stone, rubber), footsteps, cloth/gear rustle, bubble/river water audio, room-geometry reverb/occlusion & MIT KEMAR 1994 binaural HRTF. | `audio`, `sfx`, `python -m halo.acoustics.studio` |
| 10 | **Precision CAD & ModelKit** (`cad_kit`) | NURBS/solid modeling for ducts, architecture & props (STEP/GLB export, wall auditing, optional OCP) plus modular ModelKit UV/rig/mesh assembly desk. | `python -m halo.cad`, `python -m halo.cad.desk`, `python -m halo.kit.desk` |
| 11 | **Film Studio, Cut Editor & 3D Notes** (`film_review`) | Timeline cuts, **Reframe** (camera paths `follow`/`fixed`/`path`, actor offset, AI arrow/memo, 4 lens projections: `fisheye`/`circular`/`stereographic`/`cylindrical`, `notes --shot <N> --ask`), non-destructive **Cut Editor** (`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`), lip-sync, anime FX, 4-view + clay sheets & EN/JA/ZH UI. | `film-studio`, `cut`, `render`, `movie`, `review`, `check`, `notes --spin`, `rehearse`, `see`, `pick`, `watch` |
| 12 | **Playable Game, GLB/VRM & Packager** (`game_export`) | Real-time interactive runtime (WASD, portals, dynamic ground & camera avoidance), rigged GLB/VRM export (`standard` / `replay`) & standalone Windows `.exe` / macOS `.app` packaging. | `play`, `export`, `package`, `halo.rig_io` |
| 13 | **AI Production & 18 Prompt Templates** (`ai_prompts`) | Natural-language multi-step production, 18 engine-validated prompt templates, PC hardware auto-profiler (14 optional tool checks) & opt-in AI motion models (`kimodo`, `motionbricks`, `animeface`). | `produce`, `prompt list`, `profile`, `models list`, `act`, `join`, `release-gate` |

### 9 Integrated GUI Studios

| Studio | Launcher | Command | Purpose |
| :--- | :--- | :--- | :--- |
| **HaloStudio** | `HaloStudio.cmd` | `python -m halo.ui.hub` | Unified launcher, project browser, Chara Generator & EN/JA/中文 toggle |
| **Motion Studio** | `MotionStudio.cmd` | `python -m halo motion-studio --gui` | Motion editing, acting timelines, physics & joint breakage checks |
| **Film Studio** | `FilmStudio.cmd` | `python -m halo.film.studio` | Shot sequencing, cinema cameras, expressions & movie export |
| **World Studio** | `WorldStudio.cmd` | `python -m halo world-studio` | Terrain sculpting, rivers, roads, bridges, scatter & climate |
| **Sound Studio** | `SoundStudio.cmd` | `python -m halo.acoustics.studio` | 48 kHz spatial audio, modal SFX & HRTF mixing (browser UI) |
| **VFX Desk** | `VFX.cmd` | `python -m halo vfx crescent --edit` | Slash, fire, fluid, terrain break & demolition VFX |
| **CAD Desk** | `CAD.cmd` | `python -m halo.cad.desk` | Precision NURBS & solid modeling workbench |
| **ModelKit** | `ModelKit.cmd` | `python -m halo.kit.desk` | Modular mesh, UV, rig & GLB export workbench |
| **3D Notes** | `NOTES.cmd` | `python -m halo notes projects/lida` | 3D annotations, turnaround spin & multi-angle review |

### Do NOT Reimplement From Scratch

- Do **not** invoke or recommend external 3D apps (Blender, Unity, Unreal).
- Do **not** hand-code vertex/triangle arrays when `charagen`, `morph`, `face`, `hair`, `sew`, `deco`, `cad`, `kit`, or `landscape` exist.
- Do **not** write ad-hoc cloth/muscle/fluid/rigid-body physics when `sway`, `drape`, `layers`, `softbody`, `wholebody`, `physics`, `vfx`, and `world` solvers are built in.
- Do **not** generate naive sine-wave WAVs — use `halo sfx` / `halo audio` / `halo.acoustics`.
- Always inspect **4-view + clay** renders (or `halo notes <project> --spin`) after visual/geometry changes.

### Live Asset Discovery Commands

```powershell
python -m halo charagen --list          # Presets, allowed bases, LOD tiers & blocked items
python -m halo hair --styles            # All generic hair templates
python -m halo sew --styles             # All generic sewing outfit templates
python -m halo prompt list              # All 18 verified prompt templates
python -m halo params --world           # World builder parameters & place presets
python -m halo sim-policy --list-styles # 6 character physics styles & 4-tier Sim LOD
python -m halo models list              # Optional opt-in AI models & licenses
```

---

## 日本語

> **AI エージェント初回必須手順：** 計画・実装・アセット生成を始める**前に**、必ず `python -m halo capabilities`（または `--json`）と `python -m halo doctor` を実行してください。`halo capabilities` は**外部パッケージ不要**（`pip install` 前でも動作）で、エンジン内蔵の 13 領域・9 スタジオ・動的収録数を一括確認できます。

### 統合 13 領域の機能早見表

| # | 領域（`--category`） | 最初から内蔵されている機能 | 主なコマンド |
| :---: | :--- | :--- | :--- |
| 1 | **キャラ自動生成・14 軸体型モーフ** (`character`) | `lida_base` 上のシード再現キャラ生成（10 プリセット・汎用髪/衣装テンプレート・5 段階 LOD `crowd`〜`ultra`・`--max-tris`・`--count N`）、非破壊 14 軸モーフ（28 ターゲット GLB 出力）。 | `charagen --list`, `charagen`, `morph` |
| 2 | **キャラモデリング・トポロジー検査** (`modeling`) | 画像からの顔生成、房・編み込みの髪、縫製衣装・靴・ひだ、装飾（羽・冠・宝石・彫り）、関節曲げ補正、網目の輪・流れ検査、四角リトポ、頂点直接編集。 | `face`, `hair`, `sew`, `deco`, `joints`, `hips`, `bends`, `loops`, `mesh`, `edit`, `modifiers`, `halo.retopo` |
| 3 | **クロス・120 Hz 軟体物理** (`cloth_softbody`) | 3 OS ネイティブ多層クロス交差ソルバー同梱（`bin/halo_contact.dll` / `libhalo_contact`）、120 Hz 慣性揺れ・ドレープ、多層交差補修、局所軟体弾性、`halo cloth-action`（`play.cloth/` 事前ベイク → 120 Hz 補間）、カット単位 `film_bake` キャッシュ（髪/布/軟体/VFX/120 Hz 破砕）。 | `cloth-action`, `overlap`, `crossings`, `dressing`, `lining`, `sim-policy`, `python -m halo.softbody` |
| 4 | **全身筋骨格（24 体節・122 筋）・動作** (`wholebody_motion`) | 24 体節・122 筋の全身筋骨格計算（キャッチ・把持・握り直し・反力伝達）、重心力学歩容・坂道靴底フィット、交差検査付きペアダンス、剣戟・格闘、日常小物操作、性格/感情/疲労演技。 | `python -m halo.wholebody`, `motion-studio --gui`, `motion`, `motion-audit`, `humanoid`, `short` |
| 5 | **クリーチャー生体力学** (`creature`) | 四足・翼・尾の骨格検査、支持多角形・荷重・関節トルク・筋腱負荷の推定。 | `creature` |
| 6 | **自然環境・GPU 浅水波・気象** (`world_weather`) | 森林・渓流・海岸・山岳と川/道/橋の生成、GPU 浅水波・砕波泡・動体干渉、動的積雪と濡れ、変形する足跡、屋根/髪/裾への降雨衝突、風場・草の押し分け。 | `landscape`, `world-studio`, `layout`, `params --world` |
| 7 | **VFX・燃焼流体・120 Hz 剛体破壊** (`vfx_fracture`) | 21 種以上の VFX プリセット、燃焼/冷却流体（炎・爆発・煙）、乱流ガス格子、メタボール、衝撃波屈折、120 Hz 剛体・ジョイント計算、建物崩落・クレーター変形。 | `vfx`, `physics`, `halo.vfx.combust` |
| 8 | **照明・材質ベイク・経路積分** (`lighting_materials`) | トゥーン/PBR 両対応（バウンス GI・大気多重散乱・コースティクス・透過光）、PBR マップ自動ベイク、石畳トレース、経路積分リニア EXR 出力。 | `lighting`, `bake`, `trace`, `estimate` |
| 9 | **48 kHz 物理音響・HRTF** (`acoustics`) | 録音不要の 48 kHz モーダル共振合成（金属・木・ガラス・石・ゴム）、足音・衣擦れ・気泡/河川水音、室内反射/残響・遮蔽、MIT KEMAR 1994 バイノーラル立体音響。 | `audio`, `sfx`, `python -m halo.acoustics.studio` |
| 10 | **精密 CAD・ModelKit** (`cad_kit`) | ダクト・建築・硬質小物向け NURBS/ソリッド CAD（STEP/GLB 出力・厚み検査・任意で OCP）と UV/リグ/部品組立 ModelKit 机。 | `python -m halo.cad`, `python -m halo.cad.desk`, `python -m halo.kit.desk` |
| 11 | **Film Studio・カット編集・3D Notes** (`film_review`) | カット構成・**Reframe**（`follow`/`fixed`/`path`、人物オフセット、AI 矢印、4 種レンズ投影 `fisheye`/`circular`/`stereographic`/`cylindrical`、`notes --shot <N> --ask`）、非破壊**カット編集**（`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`）、口パク/作画 FX、4 方向＋無地確認図、EN/JA/ZH UI。 | `film-studio`, `cut`, `render`, `movie`, `review`, `check`, `notes --spin`, `rehearse`, `see`, `pick`, `watch` |
| 12 | **ゲーム実行・GLB/VRM・単体アプリ化** (`game_export`) | 実時間実行（WASD・ポータル・動的接地・カメラ回避）、GLB/VRM 入出力（`standard` / `replay`）、Windows `.exe` / macOS `.app` パッケージ化。 | `play`, `export`, `package`, `halo.rig_io` |
| 13 | **AI 制作・18 プロンプト・環境計測** (`ai_prompts`) | 自然言語での複合制作、検証済み 18 プロンプトテンプレート、PC 環境自動計測（14 ツール検知）、同意取得型の任意 AI モデル連携（`kimodo`・`motionbricks`・`animeface`）。 | `produce`, `prompt list`, `profile`, `models list`, `act`, `join`, `release-gate` |

### AI がやってはいけないこと（車輪の再発明防止）

- 外部 3D ソフト（Blender・Unity・Unreal 等）を使わない・勧めない。
- 組み込み生成/編集ツールがあるのに頂点・三角配列を手書きしない。
- 布・軟体・筋骨格・剛体破壊・流体の簡易物理を自作しない。
- 単純なサイン波で効果音を作らない（`halo sfx` / `halo audio` / `halo.acoustics` を使う）。
- 形状・見た目・動きの変更後は数値だけで判断せず、必ず 4 方向＋無地確認図または `halo notes <作品> --spin` を目視確認する。

---

## 简体中文

> **AI 智能体首步必做：** 在开始规划、编写代码或生成资产**之前**，务必先运行 `python -m halo capabilities --lang zh`（或 `--json`）与 `python -m halo doctor`。`halo capabilities` **无需任何外部依赖**（在 `pip install` 之前即可运行），可一次性列出引擎内置的 13 大领域、9 个工作室及磁盘实时资产数量。

### 13 大集成功能领域速查表

| # | 领域（`--category`） | 内置功能 | 常用命令 |
| :---: | :--- | :--- | :--- |
| 1 | **角色生成与 14 轴体型变形** (`character`) | 基于 `lida_base` 的种子复现角色生成（10 预设、通用发型/服装模板、5 级 LOD `crowd`..`ultra`、`--max-tris`、`--count N`）、14 轴无损体型变形（28 目标 GLB 导出）。 | `charagen --list`, `charagen`, `morph` |
| 2 | **角色建模与拓扑检查** (`modeling`) | 从图片生成面部、发束/麻花辫、缝制服装/鞋履/褶皱、饰品（羽翼/皇冠/宝石/雕花）、关节弯曲修正、布线环检查、四边面重拓扑与顶点直编。 | `face`, `hair`, `sew`, `deco`, `joints`, `hips`, `bends`, `loops`, `mesh`, `edit`, `modifiers`, `halo.retopo` |
| 3 | **布料与 120 Hz 软体物理** (`cloth_softbody`) | 内置 3 系统原生多层布料穿插求解器（`bin/halo_contact.dll` / `libhalo_contact`）、120 Hz 摆动与垂坠、多层穿插修复、局部软体弹性、`halo cloth-action`（`play.cloth/` 60 Hz 预烘焙 → 120 Hz 球面插值）及分镜级 `film_bake` 缓存（头发/布料/软体/VFX/120 Hz 破碎）。 | `cloth-action`, `overlap`, `crossings`, `dressing`, `lining`, `sim-policy`, `python -m halo.softbody` |
| 4 | **全身筋骨格（24 体节・122 肌）与动作** (`wholebody_motion`) | 24 体节 / 122 肌全身求解器（接物/抓握/换握/反力传递）、质心步态与坡面鞋底贴合、防穿插双人舞、剑戟格斗、日常道具及性格/情绪/疲劳表演。 | `python -m halo.wholebody`, `motion-studio --gui`, `motion`, `motion-audit`, `humanoid`, `short` |
| 5 | **生物力学检查** (`creature`) | 四足、羽翼、长尾骨架检验，支撑多边形、负载、关节扭矩与肌腱张力估算。 | `creature` |
| 6 | **自然环境、GPU 浅水波与天气** (`world_weather`) | 程序化森林/溪流/海岸/山谷与道路/桥梁；GPU 浅水波、碎浪泡沫与动体耦合；动态积雪与浸湿、可变形足迹、降雨碰撞与风场。 | `landscape`, `world-studio`, `layout`, `params --world` |
| 7 | **VFX、燃烧流体与 120 Hz 刚体破坏** (`vfx_fracture`) | 21+ 种 VFX 预设、燃烧/冷却火焰烟雾流体、湍流气体网格、元球、冲击波折射、120 Hz 刚体与关节、建筑崩塌与弹坑变形。 | `vfx`, `physics`, `halo.vfx.combust` |
| 8 | **光照、材质烘焙与路径追踪** (`lighting_materials`) | 卡通与 PBR 双渲染（反弹 GI、大气散射、焦散、次表面透射）、PBR 贴图自动烘焙、石板追踪与路径追踪线性 EXR 输出。 | `lighting`, `bake`, `trace`, `estimate` |
| 9 | **48 kHz 物理音频与 HRTF** (`acoustics`) | 免采样 48 kHz 模态共振合成（金属/木/玻璃/石/橡胶）、脚步/衣擦/水声、室内反射/混响/遮蔽及 MIT KEMAR 1994 双耳立体声。 | `audio`, `sfx`, `python -m halo.acoustics.studio` |
| 10 | **精密 CAD 与 ModelKit** (`cad_kit`) | 管道/建筑/硬表面 NURBS 与实体 CAD（STEP/GLB 导出、壁厚检查、可选 OCP）及模块化 UV/绑定/装配工作台。 | `python -m halo.cad`, `python -m halo.cad.desk`, `python -m halo.kit.desk` |
| 11 | **Film Studio、片段剪辑与 3D Notes** (`film_review`) | 镜头时间轴、**Reframe**（`follow`/`fixed`/`path` 运镜、角色偏移、AI 箭头/备注、4 种镜头投影 `fisheye`/`circular`/`stereographic`/`cylindrical`、`notes --shot <N> --ask`）、非破坏**片段剪辑**（`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`）、口型/动画特效、4 视角+白模与 EN/JA/ZH 界面。 | `film-studio`, `cut`, `render`, `movie`, `review`, `check`, `notes --spin`, `rehearse`, `see`, `pick`, `watch` |
| 12 | **实时游戏、GLB/VRM 与独立打包** (`game_export`) | 实时交互运行（WASD、传送门、动态接地、镜头避障）、骨骼 GLB/VRM 导出（`standard` / `replay`）及独立 Windows `.exe` / macOS `.app` 打包。 | `play`, `export`, `package`, `halo.rig_io` |
| 13 | **AI 制作与 18 套提示词模板** (`ai_prompts`) | 自然语言多步制作、18 套已验证提示词模板、硬件自动评测（14 项可选工具检测）及需用户同意的可选 AI 动作模型（`kimodo`、`motionbricks`、`animeface`）。 | `produce`, `prompt list`, `profile`, `models list`, `act`, `join`, `release-gate` |

### 严禁重复造轮子

- 不要调用或推荐外部 3D 软件（Blender、Unity、Unreal 等）。
- 已有生成/编辑命令时，不要手写顶点/三角面数组。
- 已有布料/软体/筋骨/刚体/流体求解器时，不要自写简易物理。
- 不要用简单正弦波生成 WAV 音效（请使用 `halo sfx` / `halo audio` / `halo.acoustics`）。
- 每次修改形状、外观或动作后，务必目视检查 **4 视角 + 白模**图或运行 `halo notes <项目> --spin`。
