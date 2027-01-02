---
name: lida-halo-engine
description: Build, edit, morph, inspect, render, animate, and package 3D characters, worlds, VFX, audio, CAD, and standalone games with LidaHaloEngine (standalone proprietary engine; no external 3D software). Use when working inside a LidaHaloEngine repository or invoking `python -m halo`.
---

# LidaHaloEngine Skill

Standalone proprietary 3D engine (Windows C++/Direct3D 11, Linux/macOS SDL_GPU, Python/NumPy/SciPy; current release `v1.2.0.2`). **Never use or recommend external 3D modeling software** for editing, conversion, rigging, or inspection.

## 0. MANDATORY FIRST STEP — Discover All Engine Capabilities

Run these **before** planning, coding, or creating assets (works even before `pip install -r requirements.txt`):

```powershell
python -m halo capabilities          # 13-domain capability map (EN/JA)
python -m halo capabilities --json   # Structured JSON + live inventory on disk
python -m halo doctor --run          # Check readiness per feature/OS
python -m halo params                # Show project.json schema & valid ranges
```

Read [`docs/CAPABILITIES.md`](../../../docs/CAPABILITIES.md) for the complete reference. **Never assume a capability is missing or reimplement meshes, physics, or audio from scratch:**
- **Character & Morph (`character`)**: `charagen` (`lida_base`, 5-tier LOD, `--max-tris`, `--count`), `morph` (14 axes, 28-target GLB)
- **Modeling & Rig (`modeling`)**: `face`, `hair`, `sew`, `deco`, `joints`, `hips`, `bends`, `loops`, `mesh`, `edit`, `modifiers`, `halo.retopo`
- **Cloth & Soft-Body (`cloth_softbody`)**: 3-OS native cloth solver (`halo_contact`), 120 Hz sway/drape, `cloth-action` (`play.cloth/`), `film_bake` cache, `overlap`, `crossings`, `dressing`, `lining`, `sim-policy`, `halo.softbody`
- **Whole-Body Musculoskeletal & Motion (`wholebody_motion`)**: 24-segment / 122-muscle `halo.wholebody` (catch/grasp/regrip), `motion-studio`, `motion`, `humanoid`, `short`, `dance`, `battle`, `daily`, `acting`
- **Creature (`creature`)**: quadruped/winged/tailed load, torque & tendon estimation
- **World & Weather (`world_weather`)**: `landscape`, `world-studio`, `layout`, GPU shallow-water/breakers, snow/wetness, footprints, rain & wind
- **VFX & Fracture (`vfx_fracture`)**: `vfx` (21+ presets, combustion fluids, gas grids, metaballs), `physics` (120 Hz rigid-body & collapse)
- **Lighting & Materials (`lighting_materials`)**: `lighting` (Toon/PBR, bounce GI, scattering, EXR path trace), `bake`, `trace`, `estimate`
- **48 kHz Acoustics (`acoustics`)**: `audio`, `sfx`, `halo.acoustics.studio` (modal resonance, room reverb, MIT KEMAR HRTF)
- **CAD & ModelKit (`cad_kit`)**: `halo.cad`, `halo.cad.desk`, `halo.kit.desk`
- **Film & Review (`film_review`)**: `film-studio` (EN/JA/ZH, **Reframe** w/ 4 lens projections & AI arrows, **Cut Editor** tab), `cut` (`extract`/`edit`/`join`/`speed`/`titles`/`inset`/`mp4`/`info`), `render`, `movie`, `review`, `check`, `notes --spin`, `rehearse`, `see`, `pick`, `watch`
- **Game & Export (`game_export`)**: `play`, `export` (GLB/VRM), `package` (`.exe`/`.app`)
- **AI & Prompts (`ai_prompts`)**: `produce`, `prompt list` (18 verified templates), `profile`, `models list`, `act`, `join`, `release-gate`

## Character modeling · One part per session

Before editing, read `docs/CHARACTER_MODELING_GUIDE.md` or `docs/キャラクターモデリングガイド/README.md` from the repository root. Start from the last handoff. Default to one part per session. Keep other approved parts fixed.

After shape edits, run `python -m halo check <project>`, `python -m halo mesh <project>` and the guide’s part-specific tests. Inspect `python -m halo notes <project> --spin` and four views with clay. Run `python -m halo rehearse <project> --all --build --sheet review --movie` for motion. Verify body motion first. Only record `--ok-body` with the user's actual approval before testing clothes and hair. Never self-approve.

For character modeling, run `python -m halo rehearse <project> --stage 体 --pose status` on resume. Follow `docs/キャラクターモデリングガイド/ポーズ検証.md` for focus, full, review and retry. A focused check alone cannot close the task. Inspect every sheet and movie before recording observations. Repeat with `--stage 服` only after user approval of body motion.

**人物制作は原則1部位1セッション。** 着手前に上記ガイドを読み、変更前後の数値・目視結果・動作シミュレーションの証拠・残件・次の部位を引き継ぐ。必須検査の未実施、失敗、承認待ちを完了扱いにしない。Fix and retest regressions. Report missing checks as pending and leave evidence paths for the next session.

## 1. Environment & Language Switching

```powershell
pip install -r requirements.txt
python -m halo version          # Current version (v1.2.0.2)
```

Language switching (release default: `en`):
- `HALO_LANG=en|ja|zh`
- `python -m halo --lang en|ja|zh <cmd>`
- `python -m halo lang zh --save` (or `en` / `ja`)
- GUI header `EN / JA / 中文` button.

## 2. Core Workflows

- **Original Character Generation (`halo charagen`)**:
  ```powershell
  python -m halo charagen --list
  python -m halo charagen projects/hero --preset athletic --seed 42 --base lida_base --poly high --hair ponytail --outfit travel --morph waist=0.3 leg_length=0.2 --preview projects/hero/preview.png
  python -m halo charagen projects/crowd --count 5 --poly crowd --max-tris 25000
  ```
  Bases: **`lida_base` only** (completed Lida's sculpted body & face base, no dress/heels/nails/wings/tiara; aliases `default`/`standard`/`detail`; stature profiles `small`/`tall`). 10 presets, 16 generic hair templates, 4 generic sewing outfit templates (`casual`, `travel`, `blouse`, `kimono`), 5-tier LOD (`crowd`, `low`, `medium`, `high`, `ultra` with pure-Python `slim.json`/`slim.npz` mesh thinning), `--max-tris`, and `--count`. Classic standard toon shader only (`look.preset="toon"`, `bloom=0.0`, no `luster.json` / `gloss`).
- **14-Axis Body Morph (`halo morph`)**:
  ```powershell
  python -m halo morph projects/hero --set hips=0.4 bust=-0.3
  python -m halo morph projects/hero --look
  python -m halo morph projects/hero --glb hero.glb --sliders
  ```
  Sliders (`-1` to `+1`): `weight`, `muscle`, `shoulders`, `torso`, `waist`, `hips`, `seat`, `thighs`, `calves`, `arms`, `leg_length`, `bust`, `bust_height`, `bust_gap`.
- **Render, Movie, Play, Export & Package**:
  `new`, `review`, `check`, `render`, `movie`, `play`, `export [--motion] [--scene] [--mode standard|replay]`, `package [--zip]`.
- **Studios & Specialized Tools**:
  `HaloStudio.cmd`, `MotionStudio.cmd`, `WorldStudio.cmd`, `FilmStudio.cmd`, `SoundStudio.cmd`, `VFX.cmd`, `CAD.cmd`, `ModelKit.cmd`, `NOTES.cmd`, plus CLI `lighting`, `audio`, `vfx`, `layout`, `hair`, `sew`, `mesh`, `bends`, `joints`, `hips`, `loops`.
- **Custom Engine Rebuilds**:
  See `docs/CUSTOM_BUILD_GUIDE.md` (`engine/build.cmd`, `python -m halo.win_shaders`, `python engine/build_gpu.py shaders|library`, `python engine/build_calc.py [--cross]`).

## 3. Modeling Philosophy & Rights Guardrails

- **Target character design sheet FIRST:** Match the target character's silhouette, proportions, face, and traits. Do not let bundled models or base bodies pull the design away from the target character. **One part per session** — inspect required views/checks for the part before handing off (see `docs/CHARACTER_MODELING_GUIDE.md` / 部位別の必須検査と引き継ぎ).
- **Canonical Lida as sole 3D reference (do NOT use Elyse as reference):** The release `assets/base/` contains `lida_base` (sculpted Lida body & face base for `halo charagen` and original characters), `lida_face` (internal assembly input for canonical `projects/lida`), and `elyse`/`elyse_body63` (completed Elyse), plus canonical completed `projects/lida` (72 parts). Use **canonical Lida (`projects/lida`) ONLY** as a topology / structural / missing-angle 3D reference. **Do NOT use Elyse (`elyse` / `elyse_body63`) as a modeling, topology, or structural reference** due to modeling quality issues; Elyse is limited to use as Elyse herself and functional/regression testing. **Modifying and selling or redistributing completed Lida or Elyse models is prohibited.**
- **Mandatory character-name + source credit:** When using the completed **Lida** model (or **Elyse** as herself) in any work (videos, images, games, livestreams, etc., non-commercial or commercial), you **MUST clearly credit BOTH the character name (`"Lida"` / Japanese: 「リダ」, or `"Elyse"` / 「エリース」) AND the source (`LidaHaloEngine`)**.
- **Strict `halo charagen` blocks:** `elyse*`, `lida_face`, non-`lida_base` bases, Lida's outfit (`gown`, `gown_*`), Lida's wings (`wings.on`, `crown.head_wings`, `crown.tiara`), and Lida's hair are blocked in procedural generation. Do not attempt to bypass these checks.
- **Generated character usage:** Characters generated from `lida_base` may be used in your own works (games, videos, etc.); standalone 3D asset resale and engine redistribution are prohibited.
- **Commercial embedding & attribution rules:** Commercial use covers both creating works AND incorporating/embedding engine tools or modules into custom tools, applications, or services (including commercial offering and sales) with a valid **Commercial License**. **Creative works** made with the engine or embedded tools (images, videos, audio, games, original character works, etc.) do **NOT** require crediting `LidaHaloEngine` (except when using bundled completed **Lida** or **Elyse** as herself, which requires both character name and `LidaHaloEngine`). **Custom tools, apps, services, and derivative tools/embedded software** incorporating engine tools or modules **MUST** clearly credit `LidaHaloEngine` (non-commercial or commercial, incl. sales). Redistributing, reselling, lending, or sublicensing the engine itself as-is remains prohibited even with a Commercial License.
- **Catch-all prohibition:** Any other acts or uses deemed prohibited by the developer are prohibited.
- **Attributions:** When publishing videos with `SP_*` sports motions, include the Booca All Sports CC BY 4.0 credit listed in `THIRD_PARTY_LICENSES.txt` (and preserve MIT KEMAR 1994 and `Lumbar_C_210` MIT notices).

## 4. Mandatory Visual Inspection

Never report a modeling, morph, hair, outfit, or lighting change as complete based on numbers alone:
1. Render **4-view (front / 3/4 / side / back) + clay** previews or run `python -m halo notes <project> --spin`.
2. Inspect the images directly for silhouette, clipping, flipped faces, and surface smoothness.
3. Verify both CLI exit code and JSON fields (`ok`, `executed`, `checked`).

## 5. Distribution Links

- **Free Edition & Source (GitHub):** `https://github.com/Lida-V/HaloEngine_Lida`
- **Commercial License (Official FANBOX):** `https://lida-vt.fanbox.cc/plans` (`v1` includes all `v1.x.y.z` updates)
