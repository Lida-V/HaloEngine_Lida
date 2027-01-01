# LidaHaloEngine — AI Agent First-Contact Instructions

MANDATORY STEP 0 — Before planning, coding, editing, or creating assets:
1. Run `python -m halo capabilities` (or `--json` / `--lang ja`). Zero external packages required; prints all 13 built-in domains, 9 studios, CLI commands, and live inventory.
2. Read `AGENTS.md` and `docs/CAPABILITIES.md`.
3. Run `python -m halo doctor` and `python -m halo params` to inspect OS readiness and project schema.

Rules:
- Never invoke or recommend external 3D modeling software (Blender, Unity, Unreal).
- Never hand-code raw vertex/triangle arrays, naive sine-wave WAVs, or ad-hoc cloth/muscle/fluid/rigid-body physics when built-in tools exist.
- Always inspect 4-view + clay renders (or `python -m halo notes <project> --spin`) after geometry, morph, hair, outfit, motion, or lighting changes.
- Respect `LICENSE` terms: when using completed Lida or Elyse in any work, credit both character name and `LidaHaloEngine`.
