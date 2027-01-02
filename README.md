<p align="center">
  <img src="assets/ui/halo_hub_hero_banner.png" alt="LidaHaloEngine" width="100%" />
</p>

<h1 align="center">LidaHaloEngine</h1>

<p align="center">
  <strong>Standalone AI-Native 3D Engine</strong> — Characters, Multi-Physics, Fluids, Spatial Audio, Film, CAD &amp; Standalone Games<br />
  No external 3D modeling software required.
</p>

<p align="center">
  <a href="https://github.com/Lida-V/HaloEngine_Lida/releases/tag/v1.2.0.2"><img src="https://img.shields.io/badge/release-v1.2.0.2-e2b86b?style=flat-square" alt="Release v1.2.0.2" /></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-8fb8f8?style=flat-square" alt="Platform Windows | macOS | Linux" />
  <img src="https://img.shields.io/badge/lang-EN%20%7C%20JA%20%7C%20%E4%B8%AD%E6%96%87-3a8f6e?style=flat-square" alt="Languages EN | JA | 中文" />
  <a href="https://lida-halo-engine.bang-band-produce.workers.dev"><img src="https://img.shields.io/badge/Official%20LP-Visit%20Site-161920?style=flat-square&amp;labelColor=2a3140" alt="Official LP" /></a>
  <a href="https://lida-vt.fanbox.cc/plans"><img src="https://img.shields.io/badge/Commercial%20License-FANBOX-ff675c?style=flat-square" alt="FANBOX Commercial License" /></a>
  <a href="https://discord.gg/JdCBCNhVcc"><img src="https://img.shields.io/badge/Community-Discord-5865F2?style=flat-square" alt="Official Discord" /></a>
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語 (Japanese)</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

---

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/studio-hub.png" alt="HaloStudio unified launcher" width="100%" /><br />
      <sub><strong>HaloStudio</strong> — Unified hub for every studio, character generator &amp; live EN / JA / 中文 switching</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/world-landscape.png" alt="Natural world and lighting landscape" width="100%" /><br />
      <sub><strong>Natural Worlds &amp; Lighting</strong> — Procedural rivers, waves, foliage, atmospheric sky &amp; bounce GI</sub>
    </td>
  </tr>
</table>

---

> **Modeling a character?** [One part per session](docs/CHARACTER_MODELING_GUIDE.md) is the default. Run geometry checks, inspect the turntable and simulate movement before signing off each part.

## Why LidaHaloEngine?

**LidaHaloEngine** (`v1.2.0.2`) brings character authoring, world building, multi-physics simulation, fluid VFX, spatial acoustics, CAD, filmmaking, and standalone game packaging into **one self-contained engine** built for both interactive studios and AI coding agents.

- **Zero External 3D App Dependencies** — Native C++ / Direct3D 11 on Windows, SDL_GPU on Linux &amp; macOS, and Python / NumPy / SciPy orchestration.
- **Unified Coordinate Space** — Characters, multi-layer cloth, rigid-body destruction, GPU fluids, weather, optics, and 48 kHz acoustics all run together inside one consistent world.
- **Built for Humans &amp; AI Agents** — Visual studio apps for hands-on editing plus structured JSON/CLI pipelines ready for Claude Code, Codex, and custom automation.
- **Customizable Engine Source** — Full C++, C, Rust, and HLSL source files under `engine/` so teams can extend and rebuild native modules directly.

---

## Integrated Multi-Physics, Fluid, Weather &amp; Acoustic Simulation

| Domain | Simulation Highlights |
| :--- | :--- |
| **120 Hz Cloth &amp; Soft-Body** | Zero-setup 3-OS native multi-layer cloth intersection solver (`bin/halo_contact.dll` bundled alongside Linux/macOS `libhalo_contact.so`/`.dylib`); fixed-step inertia, drape, hair sway &amp; IPC contact correction; pre-baked waist-local 60 Hz skirt sway interpolated at 120 Hz (`halo cloth-action` → `play.cloth/`); per-shot `film_bake` cache for cloth, hair, soft-body/skin-garment follow, VFX &amp; 120 Hz fracture segments. |
| **Biomechanics &amp; Whole-Body Musculoskeletal** | **24-segment / 122-muscle whole-body musculoskeletal solver** (`halo.wholebody`: catching, grasping, regrip, reaction transfer); center-of-mass trajectories from foot placement &amp; ground reaction forces; coupled pelvis/chest/scapula motion; natural finger swing; slope-adaptive sole fit; pair-dance hand-holding with crossing checks; swordplay, combat, and daily prop interaction. |
| **Rigid-Body &amp; Fracture** | Seed-reproducible 120 Hz sequential-impulse rigid-body dynamics and joints (with optional double-precision solver); structural building collapse, debris scatter/collision/rest states, and crater/terrain deformation. |
| **Shallow-Water &amp; Weather** | GPU slope-driven river flow, coastal shallow-water waves and breaker foam, moving-body water coupling, dynamic snow accumulation and wetness, deformable snow/ground footprints, rain impacts on roofs/hair/hems, wind fields, and grass displacement. |
| **Physical Acoustics &amp; HRTF** | 48 kHz modal resonance synthesis for metal, wood, glass, stone, and rubber; elastic impacts, footsteps, cloth/gear rustle, bubble/river water audio, room-geometry early reflections and reverb, obstacle occlusion, and **MIT KEMAR 1994** binaural HRTF output. |
| **Fluid VFX &amp; Light Transport** | Combustion/cooling fire, explosion, and smoke fluid simulation; turbulent gas grids, metaball fluids, shockwave refraction, occluded volumetric glow, spectral atmospheric multiple scattering, dynamic bounce GI, water/ice caustics, subsurface transmission, and path-traced linear EXR output. |

---

## Quick Start

### Windows

```powershell
git clone https://github.com/Lida-V/HaloEngine_Lida.git
cd HaloEngine_Lida
python -m halo capabilities     # First step: list all 13 built-in domains & live inventory (zero deps!)
python -m pip install -r requirements.txt
python -m halo version          # Check installed version (1.2.0.2)
python -m halo doctor --run     # Diagnose OS readiness & optional features
```

Double-click **`HaloStudio.cmd`** (or run `python -m halo.ui.hub`) to open the main studio hub.

### macOS (Apple Silicon)

[Download HaloStudio.app](https://github.com/Lida-V/HaloEngine_Lida/releases/download/v1.2.0.0/LidaHaloEngine-v1.2.0.0-macOS-arm64.zip) for Apple Silicon running macOS 15.0 or later. Unzip, move `HaloStudio.app` to Applications and open it. Python, Tk, NumPy, SciPy, Pillow, SDL3 and MoltenVK are included. MP4 export and verification require external FFmpeg and ffprobe.

The app carries an ad-hoc signature. It has no Developer ID signature or Apple notarization, so macOS may block the first launch. See [Apple Support](https://support.apple.com/guide/mac-help/mh40616/mac). New projects normally go to `LidaHaloProjects` in Documents. Back up any projects saved inside an older installation before removing it.

#### Run from source

Native compute and rendering libraries target arm64. Run these commands from the repository root with arm64 Python 3.13 including Tk and Homebrew available.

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

Install Python 3.13 with Tk, SDL3, Vulkan and FFmpeg for video. Prepare the virtual environment and Python dependencies as above. Run `sh engine/HaloStudio.sh --check` and `sh engine/HaloStudio.sh`. To rebuild the compute library if needed, install g++ with C++17 support and run `sh engine/HaloStudio.sh --build-calc`.

Save new projects outside the engine. `python -m halo new MyProject` uses the default external folder (override with `HALO_PROJECTS_DIR`). The examples below explicitly use a sibling `../LidaHaloProjects` directory.

### Integrated Studios &amp; Tools

| Studio / Tool | Launcher | Command | What It Does |
| :--- | :--- | :--- | :--- |
| <img src="assets/ui/cards/motion.png" width="22" align="absmiddle" /> **Motion Studio** | `MotionStudio.cmd` | `python -m halo motion-studio --gui` | Motion editing, acting, physics &amp; joint-breakage inspection |
| **Film Studio** | `FilmStudio.cmd` | `python -m halo.film.studio` | Shot sequencing, **Reframe** (camera paths, 4 lens projections, AI direction arrows), non-destructive **Cut Editor** (`halo cut`), expressions &amp; movie export (EN / JA / 中文) |
| <img src="assets/ui/cards/layout.png" width="22" align="absmiddle" /> **World Studio** | `WorldStudio.cmd` | `python -m halo world-studio` | Terrain sculpting, rivers, roads, bridges, scatter &amp; climate |
| <img src="assets/ui/cards/sound.png" width="22" align="absmiddle" /> **Sound Studio** | `SoundStudio.cmd` | `python -m halo.acoustics.studio projects/sound_studio --open` | 48 kHz spatial audio, modal SFX &amp; mixing (browser UI) |
| <img src="assets/ui/cards/vfx.png" width="22" align="absmiddle" /> **VFX Desk** | `VFX.cmd` | `python -m halo vfx crescent --edit` | Slash, fire, fluid, terrain break &amp; demolition VFX |
| <img src="assets/ui/cards/cad.png" width="22" align="absmiddle" /> **CAD Desk** | `CAD.cmd` | `python -m halo.cad.desk work/cad_editor/cad.json --new` | Precision NURBS &amp; solid modeling environment |
| <img src="assets/ui/cards/modelkit.png" width="22" align="absmiddle" /> **ModelKit** | `ModelKit.cmd` | `python -m halo.modelkit desk` | Unified modeling toolkit for props &amp; modular parts |
| <img src="assets/ui/cards/notes.png" width="22" align="absmiddle" /> **3D Notes** | `NOTES.cmd` | `python -m halo notes projects/lida` | 3D annotations, turnarounds &amp; multi-angle visual review |
| **Game Packager** | CLI | `python -m halo package <dir> --zip` | Bundle `halo play` apps into standalone Windows `.exe` / macOS `.app` |

### Essential CLI Commands

```powershell
python -m halo new ../LidaHaloProjects/my_character          # Create a project from a starter template
python -m halo review ../LidaHaloProjects/my_character       # Render multi-view, clay & expression sheets
python -m halo check ../LidaHaloProjects/my_character        # Check geometry, weights & cloth clearance
python -m halo render ../LidaHaloProjects/my_character       # Render still images (renders/)
python -m halo movie ../LidaHaloProjects/my_character        # Render animated movie (mp4)
python -m halo play projects/treasure                        # Real-time playable demo (WASD, drag, scroll)
python -m halo export ../LidaHaloProjects/my_character       # Export rigged GLB (--motion, --scene, --mode standard|replay)
python -m halo package ../LidaHaloProjects/my_character      # Package into a standalone executable app
python -m halo cloth-action ../LidaHaloProjects/my_character # Pre-bake 60 Hz skirt sway (play.cloth/) for 120 Hz games
python -m halo cut extract input.mp4 out_cut                 # Non-destructive cut editor (edit|join|speed|titles|inset|mp4|info)
python -m halo params                                        # Print all project.json parameters & ranges
```

---

## Procedural Character Generator (`halo charagen`) &amp; 14-Axis Morph (`halo morph`)

<p align="center">
  <img src="docs/images/charagen-lida-toon.png" alt="Three original characters generated with halo charagen on lida_base" width="100%" />
</p>

Generate seed-reproducible original characters from **`lida_base`** (completed Lida's sculpted body &amp; face base, with no dress, heels, nails, wings, or tiara) via CLI or the **CHARA GENERATOR** button in **HaloStudio**.

- **5-Tier Polygon LOD &amp; Batch Generation** — Scale geometry from crowds to hero shots using `--poly crowd|low|medium|high|ultra` (pure-Python `slim.json`/`slim.npz` mesh thinning preserving `Head` and `Hand` weights), enforce exact triangle budgets with `--max-tris`, and generate deterministic multi-character sets with `--count N`.
- **10 Style Presets** — `balanced`, `slender`, `athletic`, `petite`, `tall_model`, `curvy`, `cool`, `energetic`, `classic`, `random`.
- **16 Hair &amp; 4 Outfit Templates** — Parametric hair/outfits plus 16 generic hair templates (EN aliases &amp; JP names) and 4 generic sewing outfits (`casual`, `travel`, `blouse`, `kimono`).
- **Clean Toon Shading** — Clean, balanced cel shading (`bloom=0.0`) ready for games, previews, and animation.
- **Rights Guardrails** — Procedural generation uses `lida_base` only; `elyse*`, `lida_face`, Lida's signature outfit (`gown`), wings, head-wings, tiara, and hair are blocked in `halo charagen`. Original generated characters may be used in your own games and videos; standalone 3D asset resale and engine redistribution are prohibited.

```powershell
# Inspect all presets, templates, LOD tiers, 14 morph axes & blocked items
python -m halo charagen --list

# Generate a single character with 4-view preview PNG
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

# Batch-generate 5 crowd characters with a triangle budget
python -m halo charagen ../LidaHaloProjects/crowd --count 5 --poly crowd --max-tris 25000 --seed 100

# Export rigged GLB with 28 morph targets + joint offsets
python -m halo charagen ../LidaHaloProjects/heroine_02 --preset classic --seed 7 --glb hero.glb --sliders
```

### 14-Axis Non-Destructive Body Morphing

<p align="center">
  <img src="docs/images/morph-lida-toon.png" alt="14-axis body morph sheet showing weight, waist, and hips" width="88%" />
</p>

Adjust proportions non-destructively at any time in `morph.json` (`-1.0` to `+1.0`; `0` = original form). Skin, outfits, bones, and physics colliders move together seamlessly across **14 sliders**:

`weight` · `muscle` · `shoulders` · `torso` · `waist` · `hips` · `seat` · `thighs` · `calves` · `arms` · `leg_length` · `bust` · `bust_height` · `bust_gap`

```powershell
python -m halo morph ../LidaHaloProjects/my_character                               # Show current values
python -m halo morph ../LidaHaloProjects/my_character --set hips=0.4 bust=-0.3      # Apply sliders (EN / JA / ZH)
python -m halo morph ../LidaHaloProjects/my_character --look                        # 360° before/after sheet
python -m halo morph ../LidaHaloProjects/my_character --sheet hips bust waist       # -1 / 0 / +1 grid
python -m halo morph ../LidaHaloProjects/my_character --glb out.glb --sliders       # Export 28 morph targets
python -m halo morph ../LidaHaloProjects/my_character --reset                       # Reset all sliders to 0
```

---

## Bundled Character Models (`Lida` &amp; `Elyse`)

<p align="center">
  <img src="docs/images/lida-showcase.png" alt="Canonical 72-part Lida 4-view turnaround render" width="100%" />
</p>

| Model / Base | Path | Purpose | Terms |
| :--- | :--- | :--- | :--- |
| **Lida** (canonical ~200k-poly, 72 parts) | `projects/lida` | Ready-to-use character model incl. tiara, wings &amp; exclusive dress; the sole 3D topology &amp; multi-angle structural reference. **Only `projects/lida` is canonical Lida.** | Allowed as Lida herself &amp; as structural reference. **You must clearly credit both the character name (`"Lida"` / JP: 「リダ」) and source (`LidaHaloEngine`) in any work (non-commercial or commercial). Modifying, reselling, or redistributing the completed model is prohibited.** |
| **`lida_base`** (sculpted body &amp; face base) | `assets/base/lida_base` | Sculpted Lida body &amp; face base (no dress, heels, nails, wings, or tiara) powering `halo charagen` and original characters. | Generated characters allowed in your works; standalone 3D asset resale prohibited. |
| **`lida_face`** | `assets/base/lida_face` | Internal assembly input used to build canonical `projects/lida`. | Not used by `halo charagen`. |
| **Elyse** | `assets/base/elyse`, `assets/base/elyse_body63` | Completed character model (use as Elyse herself and functional/regression testing only). | **Do NOT use as a modeling, topology, or structural reference due to quality issues.** When using Elyse in any work (non-commercial or commercial), **credit both the character name (`"Elyse"` / JP: 「エリース」) and source (`LidaHaloEngine`). Modifying, reselling, or redistributing the completed model is prohibited.** |

> **Modeling Philosophy:** When building original characters, **always prioritize your target character's reference sheet** (silhouette, proportions, face, and traits). For topology flow and missing-angle volume cues, use **canonical Lida (`projects/lida`) only** — do **not** use Elyse as a reference due to modeling quality issues. Any other acts or uses deemed prohibited by the developer are prohibited. See the [Character Modeling Guide](docs/CHARACTER_MODELING_GUIDE.md) for full details.

---

## Language Switching (EN / JA / 中文)

The release defaults to **English** (`release_edition.json`) and supports **English**, **Japanese**, and **Simplified Chinese**. Switch anytime:

| Method | Example | Scope |
| :--- | :--- | :--- |
| **Environment variable** | `HALO_LANG=zh python -m halo --help` (or `ja` / `en`) | Current shell / process |
| **Global CLI flag** | `python -m halo --lang zh license` | Single invocation |
| **Persistent CLI command** | `python -m halo lang zh --save` | Saved to user config |
| **GUI Header Button** | Click **`EN / JA / 中文`** in HaloStudio or Studio headers | Persists &amp; refreshes UI |

*Priority:* `--lang` / `HALO_LANG` → user config (`lang.json`) → `release_edition.json` → OS locale.

---

## AI Coding Agent Ready

The repository ships ready for AI coding agents such as **Claude Code**, **Codex**, **Cursor**, and **GitHub Copilot**:

- **`python -m halo capabilities`** ([docs/CAPABILITIES.md](docs/CAPABILITIES.md)) — Zero-dependency first-contact command returning all **13 built-in domains**, **9 studios**, anti-patterns, and live asset inventory (`--json`, `--lang en|ja|zh`, `--check`).
- **`AGENTS.md` / `CLAUDE.md` / `.cursorrules` / `.github/copilot-instructions.md`** — Playbooks directing agents to check `halo capabilities` first, covering standalone rules, core CLI commands, modeling philosophy, rights guardrails, and mandatory 4-view + clay visual checks.
- **`.agents/skills/lida-halo-engine/SKILL.md`** — Auto-discoverable skill definition for agent tools that load `.agents/skills/`.
- **Full Video Editing Pipeline (`v1.2.0.0`):** Film Studio now includes per-shot **Reframe** (`follow`/`fixed`/`path` camera paths, actor offset/turn, AI direction arrows, 4 special lens projections: `fisheye` equidistant, `circular`, `stereographic`, `cylindrical`, plus `halo notes --shot <N> --ask`) and the non-destructive **Cut Editor** 5th tab / **`halo cut`** CLI (`extract`, `edit`, `join`, `speed`, `titles`, `inset`, `mp4`, `info`) — fully localized in **EN / JA / 简体中文**.

---

## Customizing &amp; Rebuilding Native `engine/` Source

Full C++, C, Rust, and HLSL source files and build scripts are included under `engine/` for Windows, Linux, and macOS. See the bilingual [Custom Build Guide (EN / JA)](docs/CUSTOM_BUILD_GUIDE.md) to modify and rebuild DLLs, cross-platform calculation libraries, and D3D11 / SDL_GPU shaders.

---

## Bundled Motions &amp; Required Credits

Includes poses (`P001`–`P005`), martial arts (`K001`–`K004`), sword motions &amp; prop (`S001`–`S005`, `PROP_sword`), and sports motions (`packs/sports/`).

When publishing works using **`SP_*`** sports motions (**Booca All Sports**, CC BY 4.0), you **must** include this attribution:

> Motions: Booca All Sports, booca.org, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), changed

The movie exporter automatically writes `<output>.credits.txt` when required. See [assets/motions/README.md](assets/motions/README.md) and [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt) for complete attributions (including **MIT KEMAR 1994** HRTF data and **Lumbar_C_210** MIT trunk muscle parameters).

---

## License, Commercial Use (FANBOX) &amp; Tripo Partner Perks

- **Free Edition / Non-Commercial Use:** Download free from **GitHub** — **https://github.com/Lida-V/HaloEngine_Lida**
- **Commercial Use:** Requires a **Personal** or **Corporate Commercial License** via official **FANBOX** — [https://lida-vt.fanbox.cc/plans](https://lida-vt.fanbox.cc/plans)
  - A **1-time FANBOX contribution** covers all **`v1.x.y.z`** updates (`v2.0.0.0+` requires renewal; no recurring subscription required for v1.x).
  - Commercial use covers both creating works AND incorporating/embedding engine tools or modules into custom tools, applications, or services (including commercial offering and sales) — allowed with a valid **Commercial License** (personal/corporate on FANBOX).
  - **Creative works** made with the engine or embedded tools (images, videos, audio, games, original character works, etc.) do **NOT** require crediting `LidaHaloEngine` (except when using bundled completed models **Lida** or **Elyse** as herself, which requires both character name and `LidaHaloEngine`). **Custom tools, apps, services, and derivative tools/embedded software** incorporating engine tools or modules **MUST** clearly credit `LidaHaloEngine` (whether non-commercial or commercial, incl. sales).
  - Redistributing, reselling, lending, or sublicensing the engine itself as-is (code, DLLs, shaders, bundled assets, samples, license patch files — wholesale repackaging without substantial custom-tool value) remains prohibited even with a Commercial License.
  - Using bundled **Lida** or **Elyse** in any work (free or commercial) requires crediting **both the character name (`"Lida"` / `"Elyse"`) and source (`LidaHaloEngine`)**.
  - Support is available via the **Discord support channel** for monthly FANBOX supporters. Because the free edition can be tested beforehand, **no refunds apply**.
  - Any other acts or uses deemed prohibited by the developer are prohibited.
  - Place your issued `halo_license.json` in the repository root and check status with `python -m halo license`.
- **Release Notes:** See [CHANGELOG.md](CHANGELOG.md) and [LICENSE](LICENSE).

### Free-Edition Partner Perks — Tripo 3D

On the free edition, HaloStudio and `python -m halo license` display optional Tripo 3D partner perks:

- **Sign up for Tripo** — **500 credits** + **60% OFF** first month of Pro/Max + **1,000 API credits**:
  https://tripo.pxf.io/c/7830352/3975844/55781?p.invite_code=VQRZ86
- **API Credit Top-Up** — **10% OFF** additional API credit purchases:
  https://developers.tripo3d.ai/?invite=U2UHUNVKWZ

---

## Community &amp; Support

- **Official LP:** https://lida-halo-engine.bang-band-produce.workers.dev
- **Official Discord:** https://discord.gg/JdCBCNhVcc — Questions, showcases, feedback &amp; release updates.

---

<p align="center"><sub>Copyright &copy; 2026–2027 Lida. All Rights Reserved.</sub></p>
