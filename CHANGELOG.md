# Changelog / 変更履歴

All notable changes to **LidaHaloEngine** are documented in this file.
Check the active version anytime with `python -m halo version`.

**LidaHaloEngine** の主な変更履歴です。現在のバージョンは `python -m halo version` で確認できます。

---

## 1.2.0.2 (2027-01-02)

- **Commercial Tool Embedding & Attribution Update:** Commercial use (with a valid Commercial License) now covers both creating works AND incorporating/embedding engine tools or modules into custom tools, applications, or services (including commercial offering and sales). **Creative works** themselves do **NOT** require crediting `LidaHaloEngine` (except when using bundled completed **Lida** or **Elyse** as herself, which requires both character name and `LidaHaloEngine`). **Custom tools, apps, services, and derivative tools/embedded software** incorporating engine tools or modules **MUST** clearly credit `LidaHaloEngine` (non-commercial or commercial, incl. sales). Redistributing, reselling, lending, or sublicensing the engine itself as-is remains prohibited even with a Commercial License.

- **商用ライセンス（独自ツール組込・販売）および出典表記ルールの改定：** 有効な商用ライセンス保有時の商用利用に、作品制作に加えて**独自ツール・アプリ・サービスへのツール／モジュール組込利用・提供（有償提供・販売を含む）**が含まれることを明記しました。本エンジン（または組込ツール）を用いた一般の**制作作品**自体への出典（`LidaHaloEngine`）記載は**不要**（同梱完成モデル **リダ**／**エリース本人** 使用時のみキャラクター名＋`LidaHaloEngine` 必須）とし、ツールやモジュールを組み込んだ**独自ツール・アプリ・サービスおよびその派生物（派生ツール・組込ソフトウェア等）**は非商用・商用・有償販売を問わず**必ず出典（`LidaHaloEngine`）を明記**する規定に整理しました。エンジン本体そのままの再配布・転売・貸与・サブライセンスは引き続き禁止です。

- **商用许可（自有工具集成与销售）及署名规则更新：** 持有有效商用许可证时，商用范围现已同时涵盖作品创作以及**将引擎工具或模块集成至自有工具、应用或服务中进行商用使用与提供（含付费提供与销售）**。一般**制作作品**本身**无需注明出处（`LidaHaloEngine`）**（仅在使用内置成品角色 **莉达** / **爱丽丝本人** 时须同时标注角色名与 `LidaHaloEngine`）；集成引擎工具或模块的**自有工具、应用、服务及其派生物（派生工具、嵌入式软件等）**无论非商用、商用或付费销售均**必须明确注明出处（`LidaHaloEngine`）**。原样再分发、转售、出借或再授权引擎本体仍被禁止。

## 1.2.0.1 (2027-01-02)

- **Derivative Source Attribution:** Clarified that applications and tools incorporating engine tools or modules, **as well as any derivatives resulting from embedding them** (derivative works, generated outputs, deliverables, etc.), must clearly credit **`LidaHaloEngine`** as the source (whether non-commercial or commercial). Selling tools, applications, SDKs, or services incorporating the engine or its internal tools/modules remains prohibited even with a Commercial License.
- **4-Digit Versioning Policy Update:** Clarified `MINOR` = new features, `PATCH` = existing updates/fixes, `BUILD` = micro/doc/license tweaks.

- **派生物の出典表記義務の明確化：** エンジン内のツールやモジュール等を組み込んだアプリ・ツール開発に加え、**ツール・モジュール等の組み込みによる派生物（派生作品・生成物・出力成果物等）**を公開・配布・利用する場合も、非商用・商用を問わず**必ず出典（`LidaHaloEngine`）を明記**する規定を明文化しました（エンジン本体や内部ツール・モジュールを組み込んだ別ツール・アプリ・SDK・サービスの販売は商用ライセンス保有時も禁止）。
- **4 桁バージョン方針の明確化：** `MINOR`＝新機能追加、`PATCH`＝既存機能の更新・修正、`BUILD`＝微細な調整・文書/ライセンス更新。

- **明确衍生品署名义务：** 除集成引擎内部工具或模块的应用/工具开发外，**因集成或嵌入该等工具/模块所产生的任何衍生品（衍生作品、生成物与交付成果等）**在公开、分发或使用时，无论非商用或商用，**均必须明确注明出处（`LidaHaloEngine`）**（即使持有商用许可证，仍禁止出售集成引擎本体或内部工具/模块的其他工具、应用、SDK 或服务）。
- **明确 4 位版本号规则：** `MINOR`＝新增功能，`PATCH`＝现有功能更新与修复，`BUILD`＝微调、文档或授权条款更新。

## 1.2.0.0 (2027-01-02)

- **Cloth Simulation Upgrade:** Bundled Windows `bin/halo_contact.dll` alongside Linux/macOS `libhalo_contact.so`/`.dylib` for zero-setup 3-OS native multi-layer cloth intersection solving; added **`halo cloth-action`** (pre-baked waist-local 60 Hz skirt sway cached in `play.cloth/` and spherically interpolated at 120 Hz for local-game action moves); added per-shot **`film_bake`** physics cache for hair, cloth, soft-body/skin-garment follow, VFX particles/gas, and 120 Hz fracture segments (instant re-renders on unchanged shots; Rust-accelerated rubble transform).
- **Film Studio Video Editing Upgrade:** Added per-shot **Reframe / Shot Composition Memo** (`follow`/`fixed`/`path` camera paths, actor offset/turn, AI direction arrow & memo, 4 special lens projections: `fisheye` equidistant, `circular`, `stereographic`, `cylindrical`, plus `halo notes --shot <N> --ask`); added non-destructive **Cut Editor** (`Film Studio` 5th tab + **`halo cut`** CLI: `extract`, `edit`, `join`, `speed`, `titles`, `inset`, `mp4`, `info`); completed full **EN / JA / 简体中文** localization across `Film Studio`, `Reframe`, and `Cut Editor`.

- **クロスシミュレーション強化：** Windows 用 `bin/halo_contact.dll` を Linux/macOS 版（`libhalo_contact.so`/`.dylib`）と併せて標準同梱し、セットアップ不要の 3 OS ネイティブ多層クロス交差ソルバーに対応しました。ゲーム用 **`halo cloth-action`**（腰ローカル 60 Hz スカート揺れを `play.cloth/` に事前ベイクし、120 Hz 球面補間）と、カット単位の **`film_bake`** 物理キャッシュ（髪・布・軟体・肌衣装追従・VFX 粒子/ガス・120 Hz 破砕区間、Rust 高速化）を追加しました。
- **Film Studio 映像編集機能強化：** カット別 **Reframe / 構図メモ**（`follow`/`fixed`/`path` カメラ経路、人物オフセット/回転、AI 演出矢印・メモ、4 種特殊レンズ投影 `fisheye` 等距離 / `circular` / `stereographic` / `cylindrical`、`halo notes --shot <N> --ask`）と、非破壊 **カット編集**（Film Studio 第 5 タブ ＋ **`halo cut`** CLI：`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`）を追加し、`Film Studio`・`Reframe`・`Cut Editor` を **EN / JA / 简体中文** にフル対応しました。

- **布料仿真升级：** 随包内置 Windows `bin/halo_contact.dll`（与 Linux/macOS `libhalo_contact.so`/`.dylib` 并列），实现零配置 3 系统原生多层布料穿插求解；新增 **`halo cloth-action`**（腰部局部 60 Hz 裙摆预烘焙至 `play.cloth/` 并在本地游戏中 120 Hz 球面插值）；新增分镜级 **`film_bake`** 物理缓存（头发、布料、软体/肌衣跟随、VFX 粒子/气体及 120 Hz 破碎段，Rust 加速碎片变换）。
- **Film Studio 视频剪辑升级：** 新增逐镜 **Reframe / 构图备注**（`follow`/`fixed`/`path` 运镜路径、角色偏移/朝向、AI 指示箭头与备注、4 种特殊镜头投影：`fisheye` 等距 / `circular` / `stereographic` / `cylindrical`、`halo notes --shot <N> --ask`）以及非破坏**片段剪辑**（Film Studio 第 5 标签页 + **`halo cut`** CLI：`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`），全面完成 `Film Studio`、`Reframe` 与 `Cut Editor` 的 **EN / JA / 简体中文** 本地化。

## 1.1.0.0 (2027-01-02)

- **Full Simplified Chinese (`zh`) Localization:** Added trilingual support (`EN` / `JA` / `简体中文`) across CLI, `halo.i18n`, `halo.license`, `halo capabilities`, Studios (`EN / JA / 中文` toggle), hair/outfit/world aliases, natural-language parsers, `LICENSE`, `README.zh-CN.md`, `CHANGELOG.md`, and `docs/CAPABILITIES.md`.
- **AI First-Contact Capability Discovery:** Bundled `python -m halo capabilities` (zero external deps, 13 domains / 9 studios), `docs/CAPABILITIES.md`, `.cursorrules`, and `.github/copilot-instructions.md`.

- **簡体字中国語（`zh`）フル対応：** CLI・`halo.i18n`・`halo.license`・`halo capabilities`・各スタジオ（`EN / JA / 中文` 切替）・髪型/衣装/背景エイリアス・自然言語入力・`LICENSE`・`README.zh-CN.md`・`CHANGELOG.md`・`docs/CAPABILITIES.md` を英日中の 3 言語に対応しました。
- **AI 向け初回機能発見：** 外部パッケージ不要の `python -m halo capabilities`（13 領域・9 スタジオ）、`docs/CAPABILITIES.md`、`.cursorrules`、`.github/copilot-instructions.md` を同梱しました。

- **完整简体中文（`zh`）本地化：** CLI、`halo.i18n`、`halo.license`、`halo capabilities`、全部工作室（`EN / JA / 中文` 切换）、发型/服装/场景别名、自然语言解析、`LICENSE`、`README.zh-CN.md`、`CHANGELOG.md` 与 `docs/CAPABILITIES.md` 现已全面支持英 / 日 / 简体中文三语。
- **AI 智能体零依赖能力发现：** 内置 `python -m halo capabilities`（无需额外依赖，13 大领域 / 9 个工作室）、`docs/CAPABILITIES.md`、`.cursorrules` 与 `.github/copilot-instructions.md`。

## 1.0.2.0 (2027-01-02)

- Corrected native library loading on macOS and Linux, project storage outside the engine, and detection of external tools.
- Added the Apple Silicon HaloStudio.app download. Back up projects kept inside older installations before updating.
- macOS・Linux の計算ライブラリの読み込み、作品の外部保存、ツール検出を修正しました。
- Apple Silicon 用の HaloStudio.app を追加しました。旧版のフォルダ内にある作品は更新前に保全してください。

## 1.0.1.0 (2027-01-01)

- The three-shot demo preserves Elyse Body63 and her original outfit. The demo now changes only the motion and expressions.
- Random character generation uses updated hair colors and reserves the Japanese name リダ. Reusing an output folder with conflicting hair or clothing now stops before writing.
- For an existing installation, extract the update into a new folder. Existing projects and generated previews are preserved.

- 3カットの動作見本では、エリース Body63 の髪と衣装を維持し、動作と表情だけを変更します。
- 自動生成の髪色を更新し、リダ名義での別人物の生成を防ぎました。出力先に異なる髪や衣装が残っている場合は、書き込み前に停止します。
- 更新時は新しいフォルダに展開してください。既存の作品や生成済みのプレビューはそのまま残ります。

## 1.0.0.0 (2027-01-01)

Initial public release of **LidaHaloEngine**. / **LidaHaloEngine** 初回公開版。

### Highlights (English)

- **Bilingual EN / JA Localization:** Default English release edition (`release_edition.json`) with live switching via `HALO_LANG=en|ja`, `python -m halo --lang en|ja`, `python -m halo lang en|ja --save`, and the `EN / JA` header button across HaloStudio and studio windows. Architecture reserves a `zh` slot for future Chinese support.
- **Free Edition (GitHub) & Commercial Licensing (FANBOX) + Tripo Partner Perks:** Free for non-commercial use via GitHub (`https://github.com/Lida-V/HaloEngine_Lida`). Personal and Corporate Commercial Licenses (`v1` includes all `v1.x.y.z` updates) available via official **FANBOX** (`https://lida-vt.fanbox.cc/plans`) using `halo_license.json`. Free edition displays optional Tripo 3D partner perks (automatically hidden on commercial licenses).
- **Procedural Character Generator (`halo charagen`):** Deterministic seed-based original character creation on **`lida_base`** (completed Lida's sculpted body & face base — no dress/heels/nails/wings/tiara, with `small` / `standard` / `tall` stature profiles), 10 presets, parametric and 16 generic hair templates, parametric and 4 generic sewing outfit templates, **5-tier low-poly LOD & bulk batch generation** (`--poly crowd|low|medium|high|ultra`, `--max-tris`, `--count`, pure-Python `slim.json`/`slim.npz` mesh thinning protecting `Head` and `Hand` weights), classic standard toon shader (`look.preset="toon"`, `bloom=0.0`, no `luster.json` / `gloss`), 4-view preview rendering, GLB export (`--sliders`), and HaloStudio **CHARA GENERATOR** dialog. Strictly blocks `elyse*`, `lida_face`, Lida's outfit (`gown`), wings, head-wings, tiara, and Lida's hair.
- **14-Axis Body Morphing (`halo morph`):** Non-destructive spatial deformation (`weight`, `muscle`, `shoulders`, `torso`, `waist`, `hips`, `seat`, `thighs`, `calves`, `arms`, `leg_length`, `bust`, `bust_height`, `bust_gap`) saved in `morph.json`, with 360°/sheet previews and 28-slider GLB export (`extras.haloMorph`).
- **Clean Bundled Models & Modeling Guidance:** Public `assets/base/` includes `lida_base` (sculpted Lida body & face base for `halo charagen` and original character creation), `lida_face` (internal assembly input for canonical `projects/lida`), and `elyse` / `elyse_body63` (completed Elyse model — use as Elyse herself and functional/regression testing only; do **NOT** use as a modeling, topology, or structural reference due to quality issues), alongside completed canonical **Lida** (`projects/lida`, ~200k-poly 72-part model including tiara, wings, and exclusive dress — the sole 3D topology / structural reference). Using Lida or Elyse (as herself) in any work requires crediting **both character name (`"Lida"` / `"Elyse"`) and source (`LidaHaloEngine`)**. Any other acts or uses deemed prohibited by the developer are prohibited. No private reference screenshots or turnaround videos included.
- **9 Integrated Studios & Launchers:** `HaloStudio.cmd`, `MotionStudio.cmd`, `WorldStudio.cmd`, `FilmStudio.cmd`, `SoundStudio.cmd`, `VFX.cmd`, `CAD.cmd`, `ModelKit.cmd`, and `NOTES.cmd`.
- **Customizable `engine/` Sources:** Full C++, C, Rust, and HLSL source files and build scripts documented in `docs/CUSTOM_BUILD_GUIDE.md`.
- **AI-Ready Plug & Play Package:** Includes `requirements.txt`, `VERSION`, `AGENTS.md`, `CLAUDE.md`, `.agents/skills/lida-halo-engine/SKILL.md`, and `python -m halo version`.
- **Clean Third-Party Notices & Motions:** Includes original pose (`P*`), martial arts (`K*`), sword (`S*`, `PROP_sword`), and CC BY 4.0 sports (`packs/sports/` `SP_*`) motions with required-only attributions in `THIRD_PARTY_LICENSES.txt` (including Booca All Sports CC BY 4.0, MIT KEMAR 1994, and **Lumbar_C_210** MIT trunk muscle parameters).

### 主な内容（日本語）

- **英語・日本語（EN / JA）対応：** 公開版初期言語は英語（`release_edition.json`）。`HALO_LANG=en|ja`、`python -m halo --lang en|ja`、`python -m halo lang en|ja --save`、および HaloStudio・各スタジオ右上の `EN / JA` ボタンで即時切替可能。将来の中国語（`zh`）拡張用スロットを確保。
- **無料版（GitHub）・商用ライセンス（FANBOX）・Tripo パートナー特典：** 非商用は無償（GitHub: `https://github.com/Lida-V/HaloEngine_Lida`）。商用利用（個人・法人、`v1` は `v1.x.y.z` 全アップデート含む）は公式 **FANBOX**（`https://lida-vt.fanbox.cc/plans`）で提供し、`halo_license.json` で有効化。無料版では Tripo 3D パートナー案内を表示（有効な商用ライセンス配置時は非表示）。
- **キャラクター自動生成（`halo charagen`）：** **`lida_base`**（完成リダの造形済み素体・顔ベース。専用ドレス・ヒール傾斜・ネイル・翼・ティアラなし。`small` / `standard` / `tall` 体型プロファイル）からシード再現可能なオリジナルキャラを生成。10 プリセット、パラメトリック＆汎用髪型テンプレート 16 種、パラメトリック＆汎用衣装テンプレート 4 種、**5 段階ローポリ LOD ＆一括生成**（`--poly crowd|low|medium|high|ultra`・`--max-tris`・`--count`、`Head`・`Hand` ウェイトを保護する純 Python `slim.json`/`slim.npz` 削減）、従来の標準トゥーンシェーダー（`look.preset="toon"`・`bloom=0.0`、`luster.json` / `gloss` 不使用）、4 方向プレビュー、GLB 書き出し（`--sliders`）、HaloStudio の「キャラ自動生成」ボタンに対応。`elyse*`、`lida_face`、リダの衣装（`gown`）・翼・頭羽・ティアラ・髪は厳格にブロック。
- **14 軸体型モーフ（`halo morph`）：** 肌・服・骨・揺れの当たりをまとめて動かす非破壊モーフ（`weight`・`muscle`・`shoulders`・`torso`・`waist`・`hips`・`seat`・`thighs`・`calves`・`arms`・`leg_length`・`bust`・`bust_height`・`bust_gap`）。`morph.json` 保存、一周図・比較シート、28 モーフ付き GLB 出力（`extras.haloMorph`）に対応。
- **クリーン同梱モデルとモデリング指針：** 公開版の `assets/base/` には `lida_base`（`halo charagen`・オリジナルキャラ制作用の造形済みリダ素体・顔ベース）、`lida_face`（正本 `projects/lida` 組み立て用の内部入力）、および `elyse` / `elyse_body63`（完成エリース。本人利用および必要時の機能・回帰テスト用途限定。造形クオリティに課題があるためモデリング・トポロジー・構造の参考利用は不可）を収録し、正本完成モデル **Lida（リダ）**（`projects/lida`、ティアラ・翼・専用ドレスを含む約 20 万ポリゴン 72 部品 — 唯一の 3D トポロジー・構造参考）を同梱。作品でリダまたはエリース（本人）を使用する際は、**キャラクター名（「リダ」／`Lida`、または「エリース」／`Elyse`）と出典（`LidaHaloEngine`）の両方**を明記必須（完成モデルの改変販売・再配布は禁止。その他、開発者が禁止と認めたものは禁止）。非公開の設定画や回転動画は非同梱。
- **統合スタジオ＆ランチャー：** `HaloStudio.cmd`・`MotionStudio.cmd`・`WorldStudio.cmd`・`FilmStudio.cmd`・`SoundStudio.cmd`・`VFX.cmd`・`CAD.cmd`・`ModelKit.cmd`・`NOTES.cmd`。
- **改変・再ビルド可能な `engine/` ソース：** C++ / C / Rust / HLSL ソースとビルド手順を `docs/CUSTOM_BUILD_GUIDE.md` に収録。
- **AI エージェント対応・すぐ使える構成：** `requirements.txt`・`VERSION`・`AGENTS.md`・`CLAUDE.md`・`.agents/skills/lida-halo-engine/SKILL.md`・`python -m halo version` を同梱。
- **必須通知のみに整理したライセンス・モーション：** ポーズ（`P*`）・格闘（`K*`）・剣（`S*`・`PROP_sword`）・スポーツ（`packs/sports/` `SP_*`、CC BY 4.0）を収録し、必須出典のみを `THIRD_PARTY_LICENSES.txt` に整理（Booca All Sports CC BY 4.0、MIT KEMAR 1994、**Lumbar_C_210** MIT 体幹筋パラメータ等）。
