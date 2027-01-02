<p align="center">
  <img src="assets/ui/halo_hub_hero_banner.png" alt="LidaHaloEngine" width="100%" />
</p>

<h1 align="center">LidaHaloEngine</h1>

<p align="center">
  <strong>スタンドアロン AI ネイティブ 3D エンジン</strong> — キャラクター・マルチフィジックス・流体・空間音響・映像・CAD・単体ゲーム<br />
  外部 3D モデリングソフト不要で完結。
</p>

<p align="center">
  <a href="https://github.com/Lida-V/HaloEngine_Lida/releases/tag/v1.2.0.2"><img src="https://img.shields.io/badge/release-v1.2.0.2-e2b86b?style=flat-square" alt="Release v1.2.0.2" /></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-8fb8f8?style=flat-square" alt="Platform Windows | macOS | Linux" />
  <img src="https://img.shields.io/badge/lang-EN%20%7C%20JA%20%7C%20%E4%B8%AD%E6%96%87-3a8f6e?style=flat-square" alt="Languages EN | JA | 中文" />
  <a href="https://lida-halo-engine.bang-band-produce.workers.dev/?lang=ja"><img src="https://img.shields.io/badge/%E5%85%AC%E5%BC%8FLP-Visit%20Site-161920?style=flat-square&amp;labelColor=2a3140" alt="Official LP" /></a>
  <a href="https://lida-vt.fanbox.cc/plans"><img src="https://img.shields.io/badge/%E5%95%86%E7%94%A8%E3%83%A9%E3%82%A4%E3%82%BB%E3%83%B3%E3%82%B9-FANBOX-ff675c?style=flat-square" alt="FANBOX Commercial License" /></a>
  <a href="https://discord.gg/JdCBCNhVcc"><img src="https://img.shields.io/badge/%E5%85%AC%E5%BC%8F-Discord-5865F2?style=flat-square" alt="Official Discord" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>日本語 (Japanese)</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

---

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/studio-hub.png" alt="HaloStudio 統合ランチャー" width="100%" /><br />
      <sub><strong>HaloStudio</strong> — 全スタジオ・キャラ自動生成・EN / JA / 中文 ライブ切替の統合ハブ</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/world-landscape.png" alt="自然環境とライティング" width="100%" /><br />
      <sub><strong>自然環境・ライティング</strong> — 河川・浅水波・草木・大気散乱・動的バウンス GI</sub>
    </td>
  </tr>
</table>

---

> **人物制作を始める前に** [部位別の必須検査と引き継ぎ](docs/キャラクターモデリングガイド/README.md)を確認してください。原則1部位1セッションで、形状検査・回転図の目視・動作シミュレーションの結果を残します。

## LidaHaloEngine とは

**LidaHaloEngine**（`v1.2.0.2`）は、キャラクター制作・ワールド構築・マルチフィジックス・流体 VFX・空間音響・CAD・映像制作・単体ゲーム書き出しを **単一のエンジンに統合** した、人間にも AI エージェントにも扱いやすい独自 3D エンジンです。

- **外部 3D ソフト不要** — Windows は C++ / Direct3D 11、Linux・macOS は SDL_GPU、制御・計算は Python / NumPy / SciPy で動作します。
- **同一座標空間での一貫計算** — キャラクター、多層衣装、剛体破壊、GPU 流体、気象、光学、48 kHz 音響をすべて同じ空間で連動させます。
- **GUI スタジオと AI 自動化の両対応** — 直感的なデスクトップスタジオと、Claude Code / Codex 等から扱いやすい CLI・JSON パイプラインを両立しています。
- **改変可能な `engine/` ソース同梱** — C++ / C / Rust / HLSL ソースとビルドスクリプトを収録し、独自拡張や再ビルドが可能です。

---

## 統合マルチフィジックス・流体・気象・空間音響シミュレーション

| 領域 | 主なシミュレーション機能 |
| :--- | :--- |
| **120 Hz 衣装・軟体物理** | 3 OS 対応ネイティブ多層クロス交差ソルバーを標準同梱（Windows `bin/halo_contact.dll` ＋ Linux/macOS `libhalo_contact.so`/`.dylib`、セットアップ不要）。固定刻みの布・髪慣性スウェイ・多層 IPC 接触補正、`halo cloth-action`（腰ローカル 60 Hz 事前ベイク → ゲーム内 120 Hz 球面補間、`play.cloth/`）、およびカット単位の物理ベイクキャッシュ `film_bake`（髪・布・軟体・VFX・120 Hz 破砕、Rust 高速化）を搭載。 |
| **全身筋骨格・重心力学モーション** | **24 体節・122 筋の全身筋骨格計算**（`halo.wholebody`：キャッチ・把持・握り直し・反力伝達）。接地位置と床反力からの重心軌道計算、骨盤・胸郭・肩甲骨の連動、自然な指振り、坂道への靴底追従、交差回避付きペアダンス手つなぎ、剣戟・戦闘・日用小物操作。 |
| **剛体力学・構造破壊** | シード再現可能な 120 Hz 逐次インパルス剛体・ジョイント計算（倍精度ソルバー選択可）。建物崩落、破片の飛散・衝突・静止、クレーターおよび地形変形。 |
| **GPU 浅水波・積雪・降雨** | 勾配駆動の河川流、海岸の浅水波・砕波泡、動体と水面の GPU 連成、動的積雪・濡れ表現、足跡による雪面・地面変形、屋根・髪・裾への降雨衝突、風場と草の押し分け。 |
| **48 kHz 物理音響・HRTF** | 金属・木・ガラス・石・ゴムのモーダル共振合成、弾性衝突・足音・衣擦れ・気泡/河川水音合成、室内形状からの初期反射・残響、遮蔽減衰、**MIT KEMAR 1994** バイノーラル立体音響。 |
| **燃焼流体 VFX・経路積分光学** | 燃焼・冷却の炎/爆発/煙流体シミュレーション、乱流ガス格子、メタボール流体、衝撃波屈折、遮蔽付きボリュメトリック発光、大気多重散乱、動的バウンス GI、水面・氷のコースティクス、経路積分リニア EXR 出力。 |

---

## クイックスタート

### Windows

```powershell
git clone https://github.com/Lida-V/HaloEngine_Lida.git
cd HaloEngine_Lida
python -m halo capabilities     # 最初に実行：全13領域の機能・収録アセット一覧（依存不要）
python -m pip install -r requirements.txt
python -m halo version          # 現在のバージョン確認 (1.2.0.2)
python -m halo doctor --run     # OS ごとの利用可能機能・不足項目を診断
```

**`HaloStudio.cmd`** をダブルクリック（または `python -m halo.ui.hub`）すると統合ランチャーが開きます。

### macOS（Apple Silicon）

[HaloStudio.app をダウンロード](https://github.com/Lida-V/HaloEngine_Lida/releases/download/v1.2.0.0/LidaHaloEngine-v1.2.0.0-macOS-arm64.zip)（macOS 15.0 以降、Apple Silicon）。ZIP を展開し、`HaloStudio.app` を「アプリケーション」に移して開きます。Python・Tk・NumPy・SciPy・Pillow・SDL3・MoltenVK は同梱しています。MP4 の出力・検査には別途 FFmpeg と ffprobe が必要です。

アドホック署名済みです。Apple の Developer ID 署名と公証は未実施のため、初回起動時に macOS がブロックする場合があります。[Apple の案内](https://support.apple.com/ja-jp/guide/mac-help/mh40616/mac)もご確認ください。新規作品の既定の保存先は書類フォルダ内の `LidaHaloProjects` です。旧版で作った作品は旧フォルダを削除する前に別の場所に保管してください。

#### ソース版を使う場合

Intel Mac 用の計算・描画ライブラリは含みません。Python 3.13（arm64、Tk 付き）と Homebrew がある環境で、リポジトリ直下から実行します。

```sh
brew install sdl3 molten-vk ffmpeg
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import tkinter, numpy, scipy, PIL'
sh engine/HaloStudio.sh --check
sh engine/HaloStudio.sh
```

### Linux (x86_64)

Python 3.13、Tk、SDL3、Vulkan、動画用の FFmpeg を用意し、上と同じ仮想環境と依存パッケージを準備します。`sh engine/HaloStudio.sh --check` で確認し、`sh engine/HaloStudio.sh` で起動します。計算ライブラリの再ビルドが必要な場合は C++17 対応の g++ を用意し、`sh engine/HaloStudio.sh --build-calc` を実行してください。

新規作品はエンジンの外に保存します。`python -m halo new MyProject` は既定の外部フォルダ（`HALO_PROJECTS_DIR` で変更可）を使います。以下の例はエンジンと同じ階層の `../LidaHaloProjects` を明示しています。

### 統合スタジオ・ツール一覧

| スタジオ / ツール | ランチャー | コマンド | 用途 |
| :--- | :--- | :--- | :--- |
| <img src="assets/ui/cards/motion.png" width="22" align="absmiddle" /> **Motion Studio** | `MotionStudio.cmd` | `python -m halo motion-studio --gui` | モーション編集・演技・関節破綻検査 |
| **Film Studio** | `FilmStudio.cmd` | `python -m halo.film.studio` | カット構成・**Reframe**（カメラ経路・4 種特殊レンズ投影・AI 演出矢印）・非破壊 **カット編集**（`halo cut`）・表情・動画出力（EN / JA / 中文） |
| <img src="assets/ui/cards/layout.png" width="22" align="absmiddle" /> **World Studio** | `WorldStudio.cmd` | `python -m halo world-studio` | 地形彫刻・河川・道路・橋・配置・天候編集 |
| <img src="assets/ui/cards/sound.png" width="22" align="absmiddle" /> **Sound Studio** | `SoundStudio.cmd` | `python -m halo.acoustics.studio projects/sound_studio --open` | 48 kHz 空間音響・効果音ミキシング（ブラウザ UI） |
| <img src="assets/ui/cards/vfx.png" width="22" align="absmiddle" /> **VFX Desk** | `VFX.cmd` | `python -m halo vfx crescent --edit` | 斬撃・炎・流体・地形破壊・建物崩落 VFX |
| <img src="assets/ui/cards/cad.png" width="22" align="absmiddle" /> **CAD Desk** | `CAD.cmd` | `python -m halo.cad.desk work/cad_editor/cad.json --new` | 精密 NURBS・ソリッドモデリング環境 |
| <img src="assets/ui/cards/modelkit.png" width="22" align="absmiddle" /> **ModelKit** | `ModelKit.cmd` | `python -m halo.modelkit desk` | 小物・部品向けの統合モデリングツール |
| <img src="assets/ui/cards/notes.png" width="22" align="absmiddle" /> **3D Notes** | `NOTES.cmd` | `python -m halo notes projects/lida` | 3D 印付け・ターンアラウンド・多角度確認 |
| **ゲーム書き出し** | CLI | `python -m halo package <dir> --zip` | `halo play` 作品を独立アプリ（Windows `.exe` / macOS `.app`）化 |

### 基本 CLI コマンド

```powershell
python -m halo new ../LidaHaloProjects/my_character          # 見本から新規作品を作成
python -m halo review ../LidaHaloProjects/my_character       # 多方向・無地・表情確認図を出力
python -m halo check ../LidaHaloProjects/my_character        # 形状・ウェイト・貫通検査
python -m halo render ../LidaHaloProjects/my_character       # 静止画レンダリング（renders/）
python -m halo movie ../LidaHaloProjects/my_character        # 動画レンダリング（mp4）
python -m halo play projects/treasure                        # プレイ可能デモ（WASD・ドラッグ・ホイール）
python -m halo export ../LidaHaloProjects/my_character       # 骨・表情付き GLB 出力（--motion, --scene, --mode standard|replay）
python -m halo package ../LidaHaloProjects/my_character      # 単体ゲームアプリにパッケージ化
python -m halo cloth-action ../LidaHaloProjects/my_character # ゲーム用 60 Hz スカート揺れを事前ベイク（play.cloth/）
python -m halo cut extract input.mp4 out_cut                 # 非破壊カット編集（edit|join|speed|titles|inset|mp4|info）
python -m halo params                                        # project.json の設計値一覧と範囲
```

---

## キャラクター自動生成（`halo charagen`）＆ 14 軸体型モーフ（`halo morph`）

<p align="center">
  <img src="docs/images/charagen-lida-toon.png" alt="lida_base から生成したオリジナルキャラクター3体" width="100%" />
</p>

**`lida_base`**（完成リダの造形済み素体・顔ベース。専用ドレス・ヒール傾斜・ネイル・翼・ティアラなし）を使い、CLI または **HaloStudio** の **「キャラ自動生成」** ボタンからシード再現可能なオリジナルキャラクターを生成できます。

- **5 段階ポリゴン LOD ＆一括生成** — `--poly crowd|low|medium|high|ultra`（`Head`・`Hand` ウェイトを保護する純 Python `slim.json`/`slim.npz` 削減）や `--max-tris` でポリゴン数を最適化し、`--count N` で群衆・モブキャラを一括生成できます。
- **10 種のスタイルプリセット** — `balanced`・`slender`・`athletic`・`petite`・`tall_model`・`curvy`・`cool`・`energetic`・`classic`・`random`。
- **髪型 16 種・衣装 4 種テンプレート** — パラメトリック生成に加え、汎用髪型 16 種（英語別名・日本語名の両対応）と汎用衣装 4 種（`casual` / `travel` / `blouse` / `kimono`）を収録。
- **クリーンなトゥーン描画** — ゲームや映像プレビューにそのまま使いやすい明快なセルシェーディング（`bloom=0.0`）で出力します。
- **権利保護ガードレール** — 自動生成は `lida_base` のみ使用でき、`elyse*`・`lida_face`・リダの衣装（`gown`）・翼・頭羽・ティアラ・髪はブロックされます。生成したオリジナルキャラは自作ゲーム・動画等に使用できます（単体 3D アセット販売・再配布およびエンジン本体の再配布・転売は禁止）。

```powershell
# プリセット・テンプレート・LOD・14軸モーフ・ブロック項目を JSON で確認
python -m halo charagen --list

# 4方向プレビュー付きで単体生成
python -m halo charagen ../LidaHaloProjects/heroine_01 `
  --preset athletic `
  --seed 42 `
  --base lida_base `
  --poly high `
  --height 1.72 `
  --hair ponytail `
  --outfit travel `
  --morph shoulders=0.2 waist=0.35 leg_length=0.25 `
  --preview ../LidaHaloProjects/heroine_01/preview.png

# 上限ポリゴン指定で群衆用5体を一括生成
python -m halo charagen ../LidaHaloProjects/crowd --count 5 --poly crowd --max-tris 25000 --seed 100

# 28モーフターゲット＋骨オフセット付き GLB 出力
python -m halo charagen ../LidaHaloProjects/heroine_02 --preset classic --seed 7 --glb hero.glb --sliders
```

### 14 軸・非破壊体型モーフ

<p align="center">
  <img src="docs/images/morph-lida-toon.png" alt="14軸体型モーフの比較シート（weight / waist / hips）" width="88%" />
</p>

`morph.json`（`-1.0`〜`+1.0`、`0` が元の形）でいつでも非破壊に体型を調整できます。肌・衣装・ボーン・物理判定がまとめて連動する **全 14 スライダー**：

`weight`（肉づき）· `muscle`（筋肉）· `shoulders`（肩幅）· `torso`（胴）· `waist`（くびれ）· `hips`（腰幅）· `seat`（お尻）· `thighs`（もも）· `calves`（すね）· `arms`（腕）· `leg_length`（脚の長さ）· `bust`（胸の大きさ）· `bust_height`（胸の高さ）· `bust_gap`（胸の間隔）

```powershell
python -m halo morph ../LidaHaloProjects/my_character                               # 現在値の一覧
python -m halo morph ../LidaHaloProjects/my_character --set hips=0.4 bust=-0.3      # 値の設定（英語・日本語・中国語対応）
python -m halo morph ../LidaHaloProjects/my_character --look                        # 元形と比較した一周図
python -m halo morph ../LidaHaloProjects/my_character --sheet hips bust waist       # -1 / 0 / +1 比較シート
python -m halo morph ../LidaHaloProjects/my_character --glb out.glb --sliders       # 28モーフ付き GLB 出力
python -m halo morph ../LidaHaloProjects/my_character --reset                       # すべて 0 に戻す
```

---

## 同梱キャラクターモデル（Lida / Elyse）

<p align="center">
  <img src="docs/images/lida-showcase.png" alt="正本72部品リダの4方向ターンアラウンド" width="100%" />
</p>

| モデル / ベース | 配置場所 | 用途 | 利用条件 |
| :--- | :--- | :--- | :--- |
| **Lida（リダ）**（正本 約 20 万ポリゴン・72 部品） | `projects/lida` | ティアラ・翼・専用ドレス込みの完成モデル。映像・ゲームでの本人登場、およびトポロジー・多角度構造の唯一の 3D リファレンス。**正本リダは `projects/lida` のみ。** | リダ本人としての利用・構造参考のみ許可。**作品（動画・画像・ゲーム・配信等、非商用・商用を問わない）で使用する場合は、必ず使用キャラクター名（「リダ」／`Lida`）と出典（`LidaHaloEngine`）の両方を明記してください。完成モデルの改変販売・再配布は禁止。** |
| **`lida_base`**（造形済み素体・顔ベース） | `assets/base/lida_base` | `halo charagen` およびオリジナルキャラ制作用の素体・顔ベース（専用ドレス・ヒール傾斜・ネイル・翼・ティアラなし）。 | 生成キャラは自作作品で利用可。単体 3D アセット販売・再配布は禁止。 |
| **`lida_face`** | `assets/base/lida_face` | 正本 `projects/lida` 組み立て用の内部入力データ。 | `halo charagen` では不使用。 |
| **Elyse（エリース）** | `assets/base/elyse`、`assets/base/elyse_body63` | 完成キャラクターモデル（本人としての利用および必要時の機能・回帰テスト用途に限定）。 | **造形クオリティに課題があるため、モデリング・トポロジー・構造の参考には使用不可。** 作品で使用する場合（非商用・商用を問わない）は、**必ず使用キャラクター名（「エリース」／`Elyse`）と出典（`LidaHaloEngine`）の両方を明記してください。完成モデルの改変販売・再配布は禁止。** |

> **モデリング方針：** オリジナルキャラを制作する際は、**常に対象キャラクターの設定画（シルエット・頭身・顔立ち・特徴的な造形）を最優先**し、トポロジーや不足角度の 3D 参考は**正本リダ（`projects/lida`）のみ**を使用してください（エリースは造形クオリティに課題があるため参考利用禁止）。その他、開発者が禁止と認めたものは禁止です。詳細は [キャラクターモデリングガイド](docs/キャラクターモデリングガイド/README.md)（英語：[CHARACTER_MODELING_GUIDE.md](docs/CHARACTER_MODELING_GUIDE.md)）を参照してください。

---

## 言語切替（EN / JA / 中文）

公開版の初期言語は **英語** です（`release_edition.json`）。**English・日本語・简体中文** の 3 言語をいつでも切り替えられます。

| 方法 | 例 | 適用範囲 |
| :--- | :--- | :--- |
| **環境変数** | `$env:HALO_LANG="zh"; python -m halo --help`（`ja` / `en` 可） | 現在のシェル・プロセス |
| **CLI グローバル引数** | `python -m halo --lang zh license` | その 1 回のみ |
| **CLI 永続切替** | `python -m halo lang zh --save` | ユーザー設定に保存 |
| **GUI ヘッダーボタン** | HaloStudio・各スタジオ右上の **`EN / JA / 中文`** ボタン | 保存して UI を即時切替 |

*優先順位：* `--lang` / `HALO_LANG` → ユーザー設定（`lang.json`）→ `release_edition.json` → OS ロケール。

---

## AI コーディングエージェント対応

**Claude Code**・**Codex**・**Cursor**・**GitHub Copilot** などからすぐに使える構成を標準同梱しています。

- **`python -m halo capabilities`**（[docs/CAPABILITIES.md](docs/CAPABILITIES.md)） — 外部パッケージ不要の初回確認コマンド。**内蔵 13 領域・9 スタジオ・車輪の再発明防止ルール・動的アセット一覧**を一括表示します（`--json`・`--lang en|ja|zh`・`--check`）。
- **`AGENTS.md` / `CLAUDE.md` / `.cursorrules` / `.github/copilot-instructions.md`** — 初回に必ず `halo capabilities` を実行させる指示書に加え、外部 3D ソフト不要ルール、主要 CLI、モデリング方針、権利ガード、4 方向＋無地目視チェック手順を収録。
- **`.agents/skills/lida-halo-engine/SKILL.md`** — `.agents/skills/` 自動読込ツール向けのスキル定義。
- **映像編集パイプライン強化（`v1.2.0.0`）：** Film Studio にカット別 **Reframe**（`follow`/`fixed`/`path` カメラ経路、人物オフセット/回転、AI 演出矢印・メモ、4 種特殊レンズ投影 `fisheye` 等距離 / `circular` / `stereographic` / `cylindrical`、`halo notes --shot <N> --ask`）と、非破壊 **カット編集** 第 5 タブ・**`halo cut`** CLI（`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`：動画切り出し・トリム/並替/クロスフェード結合・変速/逆再生/静止・UTF-8 SRT 字幕焼込・PiP 合成）を統合し、**EN / JA / 简体中文** にフル対応しました。

---

## ネイティブ `engine/` ソースの改変・再ビルド

Windows・Linux・macOS 向けに C++ / C / Rust / HLSL ソースとビルドスクリプトを `engine/` に収録しています。DLL・クロスプラットフォーム計算ライブラリ・D3D11 / SDL_GPU シェーダーの再ビルド手順は [カスタムビルドガイド (EN / JA)](docs/CUSTOM_BUILD_GUIDE.md) を参照してください。

---

## 同梱モーションと必須出典表示

決めポーズ（`P001`〜`P005`）、格闘（`K001`〜`K004`）、剣・小道具（`S001`〜`S005`、`PROP_sword`）、スポーツモーション（`packs/sports/`）を収録しています。

**`SP_*` スポーツモーション**（**Booca All Sports**, CC BY 4.0）を使った作品を公開する際は、以下の出典表示が必要です。

> Motions: Booca All Sports, booca.org, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), changed

動画書き出し時には `<出力名>.credits.txt` が自動生成されます。**MIT KEMAR 1994** HRTF データセットおよび **Lumbar_C_210**（MIT License、体幹筋パラメータ）を含む必須出典は [assets/motions/README.md](assets/motions/README.md) と [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) を参照してください。

---

## ライセンス・商用利用（FANBOX）・Tripo パートナー特典

- **無料版・非商用利用：** **GitHub** より無償で入手できます — **https://github.com/Lida-V/HaloEngine_Lida**
- **商用利用：** 公式 **FANBOX** にて **個人商用ライセンス** または **法人商用ライセンス** の取得が必要です — [https://lida-vt.fanbox.cc/plans](https://lida-vt.fanbox.cc/plans)
  - **1 回の支援**で **`v1.x.y.z`** の全アップデートが含まれます（**`v2.0.0.0` 以降**は別途更新。継続課金不要）。
  - 商用利用には、本エンジンを用いた作品制作に加え、**独自ツール・アプリ・サービスに本エンジンのツールやモジュールを組み込んで行う利用・提供（有償提供・販売を含む）**も含まれます（有効な商用ライセンスで利用・販売可）。
  - 本エンジン（または組込ツール）を用いて制作した一般の**制作作品**（画像・動画・音声・ゲーム・オリジナルキャラ作品等）自体への出典（`LidaHaloEngine`）の記載は**不要**です（同梱完成モデル **リダ**／**エリース本人** を使用する場合のみキャラクター名＋`LidaHaloEngine` 必須）。一方、ツールやモジュールを組み込んだ**独自ツール・アプリ・サービスおよびその派生物（派生ツール・組込ソフトウェア等）**を公開・配布・提供（非商用・商用・有償販売を含む）する場合は、**必ず出典（`LidaHaloEngine`）を明記**してください。
  - エンジン本体そのまま（コード・DLL・シェーダー・同梱アセット・サンプル・ライセンスパッチファイル等）の再配布・転売・貸与・サブライセンスは、商用ライセンス保有時も禁止です。
  - 同梱の **リダ（`Lida`）**・**エリース（`Elyse` 本人）** を作品で使用する際は（非商用・商用を問わず）、**キャラクター名と出典（`LidaHaloEngine`）の両方**を明記してください。
  - サポートは月額支援特典の **Discord サポートチャンネル** で提供しています。無料版で事前にお試しいただけるため、**返金はありません**。
  - その他、開発者が禁止と認めたものは禁止です。
  - 発行された `halo_license.json` をリポジトリ直下に配置し、`python -m halo license` で状態を確認できます。
- **変更履歴・ライセンス：** [CHANGELOG.md](CHANGELOG.md)・[LICENSE](LICENSE)。

### 無料版向けパートナー特典（Tripo 3D）

無料版では、HaloStudio および `python -m halo license` に Tripo 3D パートナー特典が表示されます：

- **Tripo のご登録はこちら！**（**500 クレジット獲得** ＋ Pro / Max プラン初月 **60% OFF** ＋ **1,000 API クレジット付与**）：
  https://tripo.pxf.io/c/7830352/3975844/55781?p.invite_code=VQRZ86
- **API クレジット追加購入 10% OFF**：
  https://developers.tripo3d.ai/?invite=U2UHUNVKWZ

---

## コミュニティ・サポート

- **公式 LP：** https://lida-halo-engine.bang-band-produce.workers.dev/?lang=ja
- **公式 Discord：** https://discord.gg/JdCBCNhVcc — 質問・要望・作品共有・リリース案内はこちら。

---

<p align="center"><sub>Copyright &copy; 2026–2027 Lida. All Rights Reserved.</sub></p>
