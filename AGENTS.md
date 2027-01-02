# LidaHaloEngine — AI Agent Guide

Standalone proprietary 3D engine for character creation, worlds, motion, VFX, audio, CAD, stills, movies, and playable games (current release: `v1.2.0.2`).
**Do NOT use or recommend external 3D modeling software** for conversion, editing, rigging, or inspection — use LidaHaloEngine's own CLI and studios.

---

## 0. MANDATORY FIRST STEP — Discover All Engine Capabilities

**BEFORE planning, coding, or generating assets, ALWAYS run:**

```powershell
python -m halo capabilities          # Complete 13-domain capability map (works even before pip install!)
python -m halo capabilities --json   # Structured JSON + live disk inventory (bases, templates, motions, prompts)
python -m halo doctor                # Check OS feature readiness & missing dependencies
```

Do **NOT** assume a feature is missing, and do **NOT** hand-craft raw meshes, naive sine-wave WAVs, or ad-hoc physics scripts without checking `python -m halo capabilities` and [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md) first.

| # | Domain (`--category`) | Built-In Capabilities | Primary CLI |
| :---: | :--- | :--- | :--- |
| 1 | `character` | `halo charagen` (`lida_base`, 10 presets, generic hair/outfit templates, 5-tier LOD `crowd`..`ultra`, `--max-tris`, `--count`) + 14-axis `halo morph` (28-target GLB) | `charagen`, `morph` |
| 2 | `modeling` | Face from image, hair strands/braids, sewing outfits/shoes/pleats, ornaments/carving, bend solver, loop check, quad retopo & direct mesh edit | `face`, `hair`, `sew`, `deco`, `joints`, `loops`, `mesh`, `halo.retopo` |
| 3 | `cloth_softbody` | 3-OS native cloth solver (`halo_contact`), 120 Hz sway/drape, multi-layer intersection repair, soft-body, `halo cloth-action` (`play.cloth/`), per-shot `film_bake` cache | `cloth-action`, `overlap`, `crossings`, `dressing`, `lining`, `sim-policy`, `halo.softbody` |
| 4 | `wholebody_motion` | **24-segment / 122-muscle whole-body musculoskeletal solver** (catch/grasp/regrip), CoM gait & slope sole-fit, pair dance, swordplay/combat, daily props & acting | `python -m halo.wholebody`, `motion-studio`, `motion`, `humanoid`, `short` |
| 5 | `creature` | Quadruped, winged & tailed skeleton validation, loads, joint torques & muscle-tendon estimation | `creature` |
| 6 | `world_weather` | Procedural forests/streams/coasts/valleys, rivers/roads/bridges, GPU shallow-water waves & breakers, snow/wetness, footprints, rain impact & wind | `landscape`, `world-studio`, `layout`, `params --world` |
| 7 | `vfx_fracture` | 21+ VFX presets, combustion/cooling fire-smoke fluids, gas grids, metaballs, shockwave refraction, 120 Hz rigid-body, building collapse & craters | `vfx`, `physics`, `halo.vfx.combust` |
| 8 | `lighting_materials` | Toon & PBR lighting (bounce GI, atmospheric scattering, caustics, subsurface), procedural PBR baking, stone tracing & path-traced linear EXR | `lighting`, `bake`, `trace`, `estimate` |
| 9 | `acoustics` | Sample-free 48 kHz modal resonance (metal/wood/glass/stone/rubber), footsteps, cloth/gear, water audio, room reverb/occlusion & MIT KEMAR HRTF | `audio`, `sfx`, `halo.acoustics.studio` |
| 10 | `cad_kit` | Precision NURBS/solid CAD (STEP/GLB, wall audit, optional OCP) & modular ModelKit UV/rig/assembly desk | `halo.cad`, `halo.cad.desk`, `halo.kit.desk` |
| 11 | `film_review` | Film Studio timeline, **Reframe** (camera paths, 4 lens projections, AI direction arrows, `notes --shot --ask`), non-destructive **Cut Editor** (`halo cut`), 4-view + clay sheets & EN/JA/ZH UI | `film-studio`, `cut`, `render`, `movie`, `review`, `notes --spin`, `see`, `pick` |
| 12 | `game_export` | Real-time playable game (WASD, portals, camera avoidance), rigged GLB/VRM export & standalone `.exe`/`.app` packaging | `play`, `export`, `package`, `halo.rig_io` |
| 13 | `ai_prompts` | Multi-step natural-language production, 18 engine-validated prompt templates, PC profiler (14 tool checks) & opt-in AI motion models | `produce`, `prompt list`, `profile`, `models list`, `act`, `join` |

---

## Character modeling · One part per session

Before editing, read `docs/CHARACTER_MODELING_GUIDE.md` or `docs/キャラクターモデリングガイド/README.md` from the repository root. Start from the last handoff. Default to one part per session. Keep other approved parts fixed.

After shape edits, run `python -m halo check <project>`, `python -m halo mesh <project>` and the guide’s part-specific tests. Inspect `python -m halo notes <project> --spin` and four views with clay. Run `python -m halo rehearse <project> --all --build --sheet review --movie` for motion. Verify body motion first. Only record `--ok-body` with the user's actual approval before testing clothes and hair. Never self-approve.

For character modeling, run `python -m halo rehearse <project> --stage 体 --pose status` on resume. Follow `docs/キャラクターモデリングガイド/ポーズ検証.md` for focus, full, review and retry. A focused check alone cannot close the task. Inspect every sheet and movie before recording observations. Repeat with `--stage 服` only after user approval of body motion.

**人物制作は原則1部位1セッション。** 着手前に上記ガイドを読み、変更前後の数値・目視結果・動作シミュレーションの証拠・残件・次の部位を引き継ぐ。必須検査の未実施、失敗、承認待ちを完了扱いにしない。Fix and retest regressions. Report missing checks as pending and leave evidence paths for the next session.

## First Checks

Before creating or modifying projects, run:

```powershell
python -m halo capabilities     # Discover all 13 built-in domains & live asset inventory
python -m halo version          # Check installed version (v1.2.0.2)
python -m halo doctor --run     # Check OS feature readiness & missing dependencies
python -m halo params           # Inspect project.json parameter names and valid ranges
```

Switch CLI output language at any time:

```powershell
python -m halo --lang en ...          # Single command in English (default)
python -m halo --lang ja ...          # Single command in Japanese
python -m halo --lang zh ...          # Single command in Simplified Chinese
python -m halo lang zh --save         # Persist language preference (en | ja | zh)
# Or set env var: HALO_LANG=en | HALO_LANG=ja | HALO_LANG=zh
```

---

## Core Commands

| Task | Command |
|---|---|
| Generate original character | `python -m halo charagen <out_dir> --preset <name> --seed <int> --base lida_base --poly crowd\|low\|medium\|high\|ultra [--max-tris <int>] [--count <N>] --hair <style> --outfit <style> [--morph key=val ...] [--preview out.png] [--glb out.glb --sliders]` |
| List charagen options & blocks | `python -m halo charagen --list` |
| Adjust 14-axis body morph | `python -m halo morph <project> --set hips=0.4 bust=-0.3` (`--look`, `--sheet`, `--glb out.glb --sliders`, `--reset`) |
| New project / render / movie | `python -m halo new <dir>`, `python -m halo render <dir>`, `python -m halo movie <dir>` |
| Play real-time / package app | `python -m halo play <dir>`, `python -m halo package <dir> [--title <name> --zip]` |
| Export GLB | `python -m halo export <dir> [--motion] [--scene] [--mode standard\|replay]` |
| Hair / outfit templates | `python -m halo hair --styles`, `python -m halo hair <dir> --style <name>`, `python -m halo sew --styles`, `python -m halo sew <dir> --style <name>` |
| Geometry & bend inspection | `python -m halo mesh <dir> [--mend]`, `python -m halo bends <dir> [--mend]`, `python -m halo joints <dir>`, `python -m halo hips <dir>`, `python -m halo loops <dir>`, `python -m halo check <dir>` |
| 3D inspection & turnaround | `python -m halo review <dir>`, `python -m halo notes <dir> --spin`, `python -m halo layout <dir>` |
| Lighting / audio / VFX / CAD | `python -m halo lighting <dir>`, `python -m halo audio <dir>`, `python -m halo vfx <name> --edit`, `python -m halo.cad <file.json>` |
| License status | `python -m halo license` |

---

## Modeling Philosophy & Rights Rules (Mandatory)

1. **Prioritize the target character design sheet FIRST.**
   Silhouette, head-to-body ratio, face, and distinctive traits must follow the target character you are building. Do **not** let bundled models or base bodies pull the design away from the target character. **Work one part per session** — inspect required views/checks for that part and hand off cleanly before moving on (see `docs/CHARACTER_MODELING_GUIDE.md`).
2. **Use canonical Lida (`projects/lida`) strictly as the sole topology & missing-angle 3D reference.**
   The public release `assets/base/` contains ONLY **`lida_base`** (completed Lida's sculpted body & face base — no dress/heels/nails/wings/tiara — used by `halo charagen` and original character creation), **`lida_face`** (internal assembly input for canonical `projects/lida`), and **`elyse` / `elyse_body63`** (completed Elyse model), alongside the canonical completed project **`projects/lida`** (~200k-poly, 72 parts incl. tiara, wings, exclusive dress). Only `projects/lida` is canonical Lida. Use **`projects/lida`** to inspect edge flow, joint loops, and 3D volume for angles missing from reference sheets. **Do NOT use Elyse (`elyse` / `elyse_body63`) as a modeling, topology, or structural reference** due to modeling quality issues.
3. **Rights & usage terms:**
   - **Lida** completed model is allowed **for use as Lida herself** and as the sole topology/structural reference. **When using completed Lida or Elyse (as herself) in any work (videos, images, games, livestreams, etc., non-commercial or commercial), you MUST clearly credit BOTH the character name (`"Lida"` / 「リダ」, or `"Elyse"` / 「エリース」) AND the source (`LidaHaloEngine`).**
   - **Elyse** (`elyse` / `elyse_body63`) is limited to **use as Elyse herself and functional/regression testing where needed**; do **NOT** use Elyse as a modeling, topology, or structural reference.
   - **Modifying and selling or redistributing completed Lida or Elyse models is prohibited.**
   - **Any other acts or uses deemed prohibited by the developer are prohibited.**
   - **Commercial embedding & attribution rules:** Commercial use covers both creating works AND incorporating/embedding engine tools or modules into custom tools, applications, or services (including commercial offering and sales) with a valid **Commercial License**. **Creative works** made with the engine or embedded tools (images, videos, audio, games, original character works, etc.) do **NOT** require crediting `LidaHaloEngine` (except when using bundled completed **Lida** or **Elyse** as herself, which requires both character name and `LidaHaloEngine`). **Custom tools, apps, services, and derivative tools/embedded software** incorporating engine tools or modules **MUST** clearly credit `LidaHaloEngine` (non-commercial or commercial, incl. sales). Redistributing, reselling, lending, or sublicensing the engine itself as-is remains prohibited even with a Commercial License.
   - `halo charagen` generates original characters exclusively from **`lida_base`** (stature profiles `small`/`standard`/`tall`) with pure-Python 5-tier LOD thinning (`slim.json`/`slim.npz` for `crowd`/`low`/`medium`) and the classic standard toon shader (`look.preset="toon"`, `bloom=0.0`, no `luster.json` / `gloss`).
   - `halo charagen` **strictly blocks** `elyse*`, `lida_face`, non-`lida_base` bases, Lida's outfit (`gown`, `gown_*`), Lida's wings (`wings.on`, `crown.head_wings`, `crown.tiara`), and Lida's hair. Never try to bypass these guards.
   - Original characters generated via `halo charagen` may be used in your own works (games, videos, etc.), but standalone 3D asset resale and engine redistribution are prohibited.
   - When publishing videos using `SP_*` sports motions (`assets/motions/packs/sports/`), include the **Booca All Sports CC BY 4.0** credit (see `THIRD_PARTY_LICENSES.txt`, which also lists **MIT KEMAR 1994** and **Lumbar_C_210** MIT notices).

---

## Visual Verification Rule (Mandatory)

Numeric checks alone are **not** sufficient for character or scene quality.
After any modeling, hair, outfit, morph, or lighting change:

- Render **4-view (front / 3/4 / side / back) + clay (unshaded)** previews or run `python -m halo notes <project> --spin`.
- Visually inspect the rendered images before reporting success.
- Check both `ok` / exit code and the JSON response from every CLI call.

---

## Links

- **Free Edition & Source (GitHub):** `https://github.com/Lida-V/HaloEngine_Lida`
- **Commercial License (Official FANBOX):** `https://lida-vt.fanbox.cc/plans`

---

## 日本語クイック指針

- **外部 3D ソフト禁止：** 変換・編集・検査を含め外部の 3D ソフトを使わず、LidaHaloEngine の CLI / スタジオのみで完結させます。
- **最初に必ず実行（機能一覧の確認）：** `python -m halo capabilities`（JSON: `--json`／詳細: `docs/CAPABILITIES.md`）→ `python -m halo version`（`v1.2.0.2`） / `python -m halo doctor --run` / `python -m halo params`。内蔵 13 領域（24 体節・122 筋の全身筋骨格計算・3 OS ネイティブクロス/`halo cloth-action`/`film_bake`・Film Studio Reframe/非破壊 `halo cut`・GPU 浅水/積雪/降雨・48 kHz 物理音響・CAD・VFX 等）を確認し、既存機能があるのに自作しないこと。
- **言語切替：** `--lang en|ja|zh`、`HALO_LANG=en|ja|zh`、`python -m halo lang zh --save`。
- **モデリング方針：** 常に対象キャラクターの設定画を最優先。**1 セッション 1 部位**（部位別の必須検査と引き継ぎを守ること）。トポロジーと不足角度の 3D 参考は **正本リダ（`projects/lida`）のみ** とし、元の形に引っ張られないこと。**エリース（`elyse` / `elyse_body63`）は造形クオリティに課題があるため、モデリング・トポロジー・構造の参考には使用禁止。**
- **権利と `charagen`：** 公開版の `assets/base/` は `lida_base`（`halo charagen`・オリジナル制作用の造形済みリダ素体・顔ベース）、`lida_face`（正本 `projects/lida` 組み立て用の内部入力）、`elyse` / `elyse_body63`（完成エリース）のみです。正本リダは `projects/lida`（72 部品）のみ。リダ完成モデルまたはエリース（本人）を作品（動画・画像・ゲーム・配信等、非商用・商用を問わない）で使用する場合は、**必ず使用キャラクター名（「リダ」／`Lida`、または「エリース」／`Elyse`）と出典（`LidaHaloEngine`）の両方を明記してください**。商用利用には作品制作に加え、**独自ツール・アプリ・サービスに本エンジンのツールやモジュールを組み込んで行う利用・提供（有償提供・販売を含む）**も含まれます（有効な商用ライセンスで利用・販売可）。一般の**制作作品**自体への出典（`LidaHaloEngine`）記載は**不要**ですが、ツールやモジュールを組み込んだ**独自ツール・アプリ・サービスおよびその派生物（派生ツール・組込ソフトウェア等）**は非商用・商用・有償販売を問わず**必ず出典（`LidaHaloEngine`）を明記**してください。エンジン本体そのままの再配布・転売・貸与・サブライセンス、およびその他、開発者が禁止と認めたものは禁止です。エリースは本人利用および必要時の機能・回帰テスト用途に限定（参考利用不可）。Lida / Elyse 完成モデルの改変販売・再配布は禁止。`halo charagen` は **`lida_base` ベース**のみ許可し、5 段階 LOD（`--poly crowd|low|medium|high|ultra`、純 Python `slim.json`/`slim.npz` 削減）・`--max-tris`・`--count`・従来の標準トゥーン（`bloom=0.0`、`luster.json` 不使用）に対応します。`elyse*`・`lida_face`・リダの衣装（`gown`）・翼・頭羽・ティアラ・髪は厳格にブロックされます。生成キャラは自作作品で利用可能ですが、単体 3D アセット販売・再配布は禁止です。
- **目視検査必須：** 変更後は必ず **4 方向（正面・斜め・横・後ろ）＋無地（クレイ）** または `python -m halo notes <作品> --spin` で確認図を見てから完了報告してください。
- **配布窓口：** 無料版・ソースは GitHub（`https://github.com/Lida-V/HaloEngine_Lida`）、商用ライセンスは公式 FANBOX（`https://lida-vt.fanbox.cc/plans`）。
