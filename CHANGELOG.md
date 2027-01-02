# Changelog / 変更履歴

All notable changes to **LidaHaloEngine** are documented in this file.
Check the active version anytime with `python -m halo version`.

**LidaHaloEngine** の主な変更履歴です。現在のバージョンは `python -m halo version` で確認できます。

---

## 1.0.2.0 (2027-01-02)

- Corrected native library loading on macOS and Linux, project storage outside the engine, and detection of external tools.
- Added the Apple Silicon HaloStudio.app download. Back up projects kept inside older installations before updating.
- macOS・Linux の計算ライブラリの読み込み、作品の外部保存、ツール検出を修正しました。
- Apple Silicon 用の HaloStudio.app を追加しました。旧版のフォルダ内にある作品は更新前に保全してください。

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
