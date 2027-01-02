# Character Modeling Guide

[日本語ガイド (キャラクターモデリングガイド)](キャラクターモデリングガイド/README.md) | [Body Morph Design (JP)](体型モーフ設計.md) | [Custom Build Guide](CUSTOM_BUILD_GUIDE.md)

This guide explains LidaHaloEngine's character modeling philosophy, how to use the bundled reference models properly, how to generate original characters with `halo charagen`, how to shape proportions with the 14-axis `halo morph` system, and how to inspect and refine geometry, rigs, hair, outfits, and materials.

---

## One part per session

Use a separate session for each part by default. For a new character, establish proportions first, then work through the face, mouth, torso, arms, hands, legs, feet, hair, garments and accessories. Split a complex garment by layer. For a repair, start at the affected part. Finish with a whole-character session.

1. Read the last handoff and compare the current revision with its evidence. Name the part, reference views, files to change, neighboring parts to preserve and acceptance criteria. Capture a baseline before editing an existing model.
2. Rebuild the edited character. Replace `projects/my_character` with your project folder and choose a fresh output directory per revision. Run these checks after shape changes.

```sh
python -m halo check projects/my_character
python -m halo mesh projects/my_character
python -m halo notes projects/my_character --spin
python -m halo rehearse projects/my_character --stage 体 --all --build --sheet review/body01 --movie
```

Inspect the spin, front, three-quarter, side, back and clay views. Compare the full-body shaded, grayscale and wireframe motion views with the baseline. Zoom in on the worst frame. Record numerical results and visual findings separately.

| Part | Additional required evidence |
|---|---|
| Face and mouth | Run `python -m halo faces projects/my_character --show 口 --mix あ い う え お --yaw 0 45 90` for mouth edits. Use `python -m halo review projects/my_character --expression blink a smile_a_half` for expressions. Inspect eyelid closure, teeth and lip gaps as applicable. |
| Torso, arms, hands, legs and feet | Run `python -m halo bends projects/my_character`. Add `joints` for elbows and knees, `hips` for hips and `loops` for shoulders. Check the affected joint at full bend and in motion. Look for collapse, stretch, finger overlap and foot slip. |
| Hair, clothing and accessories | After body approval, run the clothing stage below. Check attachments, lag, settling and penetration during walking, squatting and the intended action. For skirts run `python -m halo sew projects/my_character --sway 歩く 走る しゃがむ`. For configured layered cloth run `python -m halo overlap projects/my_character --move 歩く しゃがむ --every 1` and compare neighboring layers. |
| Integration | Repeat applicable checks with all parts visible. Recheck dependent parts after upstream edits, including sleeves after shoulder edits. |

Only after the user has seen and approved body motion, record their exact words with `python -m halo rehearse projects/my_character --ok-body "USER_WORDS"`. Never run this placeholder or approve on their behalf. If approval is still valid, reuse it. Run `python -m halo rehearse projects/my_character --stage 服 --all --build --sheet review/cloth01 --movie` for clothing and hair.

**Handoff required.** Save a short note in the project folder as `引継.md` and read it at the start of the next session.

```text
Part / revision / changed files / preserved neighbors
Commands / motion and worst frame / measurements before and after
Image and movie paths / visual findings / body approval status
Pass or pending / reason / next part and first check
```

Fix regressions and rerun the same checks. A missing dependency, unbuilt rig, skipped simulation or missing approval leaves the affected stage pending. Explain any inapplicable check. Do not sign off dependent work until the required evidence is available.

## Core Modeling Philosophy

1. **Always prioritize the target character design (reference sheet).**
   Silhouette, head-to-body ratio, face structure, eye/mouth placement, and distinctive accessories must follow the character you are creating.
2. **Use canonical Lida (`projects/lida`) strictly as the sole topology reference and missing-angle 3D guide.**
   The bundled completed **Lida** model (`projects/lida`) shows clean edge flow, joint deformation rings, weight distribution, and 3D volume from angles that may be missing in a reference sheet or turnaround video.
   **Do NOT use Elyse (`elyse` / `elyse_body63`) as a modeling, topology, or structural reference** due to modeling quality issues; Elyse is limited to use as Elyse herself and functional/regression testing.
   **Do NOT let canonical Lida or base bodies pull your design away from the target character.** If a reference sheet disagrees with a base body, adapt the geometry to match the reference sheet — never force the design onto the base's silhouette or face.
3. **Judge quality by visual inspection across all angles.**
   Numeric checks (`halo check`, `halo mesh`, `halo bends`, `halo hips`, `halo loops`) catch broken geometry, flipped normals, bad weights, and penetration, but likeness and appeal are decided by looking at rendered front, 3/4, side, back, clay, and turntable views.
4. **Block in large forms before fine details.**
   Fix height, shoulder width, torso volume, pelvis shape, and head proportions before polishing bangs, trim, accessories, or shading.

---

## Bundled Models & Usage Terms

| Model / Base | Path | Intended Role | Usage Terms |
|---|---|---|---|
| **Lida** (canonical ~200k-poly, 72 parts incl. tiara, wings & exclusive dress) | `projects/lida`, `assets/base/lida_face` | Completed canonical Lida and the sole topology / multi-angle structural reference. `lida_face` is the internal assembly input for canonical `projects/lida`. **Only `projects/lida` is canonical Lida.** | Allowed **for use as Lida herself** and as a structural/topology reference. **You must clearly credit both the character name (`"Lida"` / JP: 「リダ」) and source (`LidaHaloEngine`) in any work (videos, images, games, livestreams, etc., non-commercial or commercial). Modifying and selling or redistributing the completed Lida model is prohibited.** |
| **`lida_base`** (sculpted Lida body & face base) | `assets/base/lida_base` | Completed Lida's sculpted body & face base (no dress, heels, nails, wings, or tiara) used by `halo charagen` and original character creation | Standalone 3D asset resale and engine redistribution prohibited |
| **Elyse** | `assets/base/elyse`, `assets/base/elyse_body63` | Completed model limited to use as Elyse herself and functional/regression testing where needed | **Do NOT use as a modeling, topology, or structural reference due to modeling quality issues.** Allowed only **for use as Elyse herself** and functional/regression testing. **When using Elyse in any work (non-commercial or commercial), credit both the character name (`"Elyse"` / JP: 「エリース」) and source (`LidaHaloEngine`). Modifying and selling or redistributing the completed Elyse model is prohibited.** |

*The public release `assets/base/` contains `lida_base` (sculpted Lida body & face base for `halo charagen` and original characters), `lida_face` (internal assembly input for canonical `projects/lida`), and `elyse` / `elyse_body63` (completed Elyse). No private reference screenshots or turnaround videos are included in this release.*

---

## Procedural Character Generator (`halo charagen`)

Generate deterministic original characters from **`lida_base`** (completed Lida's sculpted body & face base — no dress, heels, nails, wings, or tiara) via CLI or the **CHARA GENERATOR** button in **HaloStudio**.

> **Hard Rights Guardrail:** Procedural character generation **strictly blocks**:
> - `elyse*` (`elyse`, `elyse_body63`), `lida_face`, and any non-`lida_base` base
> - Lida's outfit (`gown`, any `gown_*` override, or Lida outfit model references)
> - Lida's wings and signature head ornaments (`wings.on`, `crown.head_wings`, `crown.tiara`)
> - Lida's hair (`chart="lida"`)
>
> Attempting to request any of the above raises a clear error and aborts generation. Original characters generated from `lida_base` (body/face base only) may be used in your own works (games, videos, etc.); standalone 3D asset resale and engine redistribution remain prohibited.

### Classic Toon Shader

`halo charagen` enforces the classic standard toon shader (`look.preset="toon"`, `bloom=0.0`, `shade_depth=0.45`, `shade_soft=0.03`, `outline_mm=0.9`). It does **not** write or apply `luster.json` / `gloss`.

### CLI Usage

```powershell
# Inspect all allowed bases, presets, templates, LOD tiers, 14 morph axes, and blocked items
python -m halo charagen --list

# Single hero character on sculpted lida_base + 4-view preview PNG
python -m halo charagen projects/original_01 `
  --preset balanced `
  --seed 101 `
  --base lida_base `
  --poly high `
  --height 1.63 `
  --hair short_bob `
  --outfit casual `
  --morph waist=0.3 hips=0.25 bust=0.1 `
  --preview projects/original_01/preview.png

# Low-poly bulk batch generation (char_001 .. char_005, deterministic incremented seeds)
python -m halo charagen projects/crowd `
  --count 5 `
  --poly crowd `
  --max-tris 25000 `
  --seed 300

# Generate and export directly to GLB with 28 morph sliders
python -m halo charagen projects/original_02 `
  --preset slender `
  --seed 202 `
  --base lida_base `
  --poly medium `
  --hair twin_braids `
  --outfit blouse `
  --glb projects/original_02/character.glb `
  --sliders
```

### Presets, Bases, 5-Tier LOD & Batch Options

- **Presets (`--preset`):** `random`, `balanced`, `slender`, `athletic`, `petite`, `tall_model`, `curvy`, `cool`, `energetic`, `classic`
- **Bases (`--base`):** `lida_base` ONLY (aliases `default`, `detail`, `standard`), plus stature profiles `small` / `tall` built on `lida_base`
- **5-Tier Low-Poly LOD (`--poly`):** All 5 tiers run on `lida_base` using pure-Python mesh thinning (`slim.json` / `slim.npz`, protecting `Head` and `Hand` weights at `tol=0`):
  - `crowd`: `2.2 mm` quad thinning + minimal parametric hair/outfit
  - `low`: `1.3 mm` quad thinning + moderate hair/outfit (default when `--count > 1`)
  - `medium`: `0.6 mm` quad thinning
  - `high`: light preset, no heavy thinning (single-character default)
  - `ultra`: film quality, no thinning
- **Triangle Budget (`--max-tris <int>`):** Automatically picks the highest `--poly` tier and tunes strand/pleat/`thin` settings to stay within budget
- **Batch Count (`--count <N>`):** Generates `<out_dir>/char_001` .. `char_NNN` with deterministic seeds (`seed + i`) and returns a summary JSON with seed, base, tier, and triangle count per character
- **Height (`--height`):** `1.35` – `1.92` meters
- **Seed (`--seed`):** Integer for 100% deterministic output
- **Preview (`--preview [out.png]`):** Renders a 4-view (front / 35° / 90° / 180°) preview image
- **GLB Export (`--glb <out.glb> [--sliders]`):** Exports rigged GLB; `--sliders` adds 28 glTF morph targets plus `extras.haloMorph` joint offsets

### Hair and Outfit Templates

**Parametric Hair (`--hair`):** `long`, `bob`, `twintail`, `ponytail`, `none`

**16 Generic Hair Templates (`assets/hair/styles/`, EN alias or JP name):**

| EN Alias | JP Name | Style Summary |
|---|---|---|
| `short_bob` | ショートボブ | Short inward-curled bob |
| `wolf_cut` | ウルフ | Layered wolf cut with flicked ends |
| `mash_short` | マッシュショート | Boyish very-short mushroom cut |
| `center_part_long` | センター分けロング | Straight center-parted long hair |
| `soft_wave` | ゆるふわウェーブ | Soft wavy long hair |
| `hime_cut` | 姫カット | Straight long hime cut with blunt bangs |
| `one_eye_long` | 片目隠しロング | Cool layered long hair covering one eye |
| `flicked_medium` | 外ハネミディアム | Medium-length hair with outward-flicked ends |
| `ponytail` | ポニーテール | High energetic ponytail |
| `side_tail` | サイドテール | Single-side tied tail |
| `half_up` | ハーフアップ | Half-up long hair |
| `low_chignon` | ローシニヨン | Elegant low chignon / bun |
| `twintail` | ツインテール | Classic twin tails |
| `drill_twin` | 縦ロールツイン | Spiral drill twin tails |
| `twin_buns` | ツイン団子 | Twin buns |
| `twin_braids` | 三つ編みおさげ | Twin braided pigtails |

Length presets (`eye`, `chin`, `shoulder`, `chest`, `waist` or mm) and tying ways (`fixed`, `tie`, `untie`) are supported by `halo hair`.

**Parametric Outfits (`--outfit`):** `dress`, `bodysuit`, `none` (never `gown`)

**4 Generic Sewing Outfit Templates (`assets/sew/styles/`, EN alias or JP name):**

| EN Alias | JP Name | Description |
|---|---|---|
| `casual` | 普段着 | T-shirt, jeans, and sneakers |
| `travel` | 旅装 | Adventurer tunic, cloak, and boots |
| `blouse` | ブラウス | Blouse, pleated skirt, and ribbon |
| `kimono` | 着物 | Kimono, wide sleeves, obi sash, and sandals |

When using template outfits via `halo charagen`, garment JSON files are written into `models/` with `edits.json = []` so they automatically attach and conform to the target base body.

---

## Body Morph System (`halo morph`)

`halo morph` applies a single continuous spatial displacement field to a built character — moving skin, clothing, bones, and sway colliders together so layer ordering stays intact. All values range from **`-1.0` to `+1.0`** (`0` = original form) and are stored non-destructively in `morph.json`.

### Commands

```powershell
python -m halo morph projects/my_character                                  # List all 14 sliders & current values
python -m halo morph projects/my_character --set hips=0.4 bust=-0.3         # Set sliders (EN or JP names)
python -m halo morph projects/my_character --look                           # 360° before/after comparison sheet
python -m halo morph projects/my_character --sheet hips seat thighs         # -1 / 0 / +1 comparison grid
python -m halo morph projects/my_character --glb character.glb --sliders    # Export GLB with 28 morph targets
python -m halo morph projects/my_character --reset                          # Delete morph.json / reset to 0
```

### All 14 Sliders

| Key (EN) | JP Name | `+1` Direction | `-1` Direction |
|---|---|---|---|
| `weight` | 全体の肉づき | Fuller / softer | Slimmer |
| `muscle` | 筋肉 | More muscular | Less muscular |
| `shoulders` | 肩幅 | Wider | Narrower |
| `torso` | 胴の太さ | Thicker | Thinner |
| `waist` | くびれ | Deeper waist curve | Straighter waist |
| `hips` | 腰幅 | Wider | Narrower |
| `seat` | お尻の丸み | Rounder | Flatter |
| `thighs` | ももの太さ | Thicker | Thinner |
| `calves` | すねの太さ | Thicker | Thinner |
| `arms` | 腕の太さ | Thicker | Thinner |
| `leg_length` | 脚の長さ | Longer legs | Shorter legs |
| `bust` | 胸の大きさ | Larger | Smaller |
| `bust_height` | 胸の高さ | Higher | Lower |
| `bust_gap` | 胸の間隔 | Wider apart | Closer together |

- **Fixed face/hands/feet:** Face, neck, hands, feet, nails, and shoes are preserved untouched by body morphs.
- **Constant height:** `leg_length` keeps `character.body.height` unchanged — lengthening the legs scales the overall head/torso share slightly, altering head-to-body ratio.
- **GLB `--sliders` export:** Exports 28 morph targets (`Morph.<key>.plus` and `Morph.<key>.minus`). Because glTF morph targets cannot move rest joint positions directly, joint offsets are stored in `extras.haloMorph.sliders.<name>.joints`; add `weight * offset` to joint rest positions and rebuild inverse bind matrices in downstream runtimes to match engine deformation accurately.
- **Tip for mesh/bend repair:** When running `halo mesh --mend` or `halo bends --mend`, temporarily reset `morph.json` to `0` first so repair anchors are recorded on the unmorphed base geometry.

---

## Recommended Modeling & Inspection Workflow

Adapt the construction sequence to your project. The per-part inspections, motion checks and handoff above remain required.

1. **Choose a Starting Base:** Start with `lida_base` via `halo charagen` for original characters. Consult canonical **Lida** (`projects/lida`, 72 parts) ONLY for topology reference and missing-angle volume cues (do NOT use Elyse as a modeling/topology/structural reference).
2. **Block Body Proportions & Joints:** Check and tune `body.json`, `form.json`, and `outline.json`. Inspect elbow/knee/hip deformation and loop flow:
   ```powershell
   python -m halo joints projects/my_character
   python -m halo hips projects/my_character
   python -m halo loops projects/my_character
   ```
3. **Refine Head, Face & Expressions:** Verify contours, eye depth, teeth, tongue, and expressions from front, 3/4, side, and vertical angles:
   ```powershell
   python -m halo faces projects/my_character --out faces.png
   python -m halo review projects/my_character --expression blink a smile_a_half
   ```
4. **Build or Apply Hair & Outfit:** Use `halo hair` (16 templates or custom ops) and `halo sew` (4 templates or custom `models/*.json`), checking sway and clearance:
   ```powershell
   python -m halo hair --styles
   python -m halo hair projects/my_character --style ponytail --length chest --color "#7a4a3a"
   python -m halo sew --styles
   python -m halo sew projects/my_character --style travel
   ```
5. **Inspect Mesh Health & Bending:** Detect duplicate verts, flipped faces, degenerate triangles, >4 bone weights, and bending penetrations:
   ```powershell
   python -m halo mesh projects/my_character          # Add --mend to auto-repair safe issues
   python -m halo bends projects/my_character         # Add --mend to auto-repair bending defects
   python -m halo zebra projects/my_character --out zebra.png
   ```
6. **Review Multi-Angle & Spin Views:** Always visually inspect standing and posed characters from every angle before finalizing:
   ```powershell
   python -m halo notes projects/my_character --spin
   python -m halo check projects/my_character
   ```
7. **Enable Soft-Tissue / Cloth Contact Avoidance (Optional):** Add `{"physics": {"ipc": true, "ipc_gap_mm": 3}}` in `project.json` when fine hair/cloth contact avoidance is needed.
8. **Export or Render:** Use `halo render`, `halo movie`, `halo export --mode standard|replay`, or `halo package`.

---

## Key Quality Tips

- **Check topology under motion, not just T-pose.** A shoulder, hip, or knee that looks smooth while standing can collapse when raised 90° if edge loops are misaligned.
- **Keep seams and inner linings matched.** For multi-layer skirts and sleeves, list both outer and inner shells in `contact_chains.json` so collision avoidance tracks layers consistently.
- **Inspect clay (unshaded) renders alongside toon/PBR renders.** Strong cel-shading can hide bumps and flat spots that show immediately in clay or zebra stripe checks.
- **Never depend on external 3D editors.** LidaHaloEngine includes its own mesh editing (`halo edit`), topology checking (`halo loops`, `halo zebra`, `halo mesh`), rigging/skinning, UV, and glTF/GLB export pipeline.
