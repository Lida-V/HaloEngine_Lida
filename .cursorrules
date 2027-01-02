# LidaHaloEngine — AI Agent First-Contact Instructions

MANDATORY STEP 0 — Before planning, coding, editing, or creating assets:
1. Run `python -m halo capabilities` (or `--json` / `--lang en|ja|zh`). Zero external packages required; prints all 13 built-in domains, 9 studios, CLI commands, and live inventory.
2. Read `AGENTS.md` and `docs/CAPABILITIES.md`.
3. Run `python -m halo doctor` and `python -m halo params` to inspect OS readiness and project schema.

Rules:
- Never invoke or recommend external 3D modeling software (Blender, Unity, Unreal).
- Never hand-code raw vertex/triangle arrays, naive sine-wave WAVs, or ad-hoc cloth/muscle/fluid/rigid-body physics when built-in tools exist.
- Always inspect 4-view + clay renders (or `python -m halo notes <project> --spin`) after geometry, morph, hair, outfit, motion, or lighting changes.
- Respect `LICENSE` terms: when using completed Lida or Elyse in any work, credit both character name and `LidaHaloEngine`.

## Character modeling · One part per session

Before editing, read `docs/CHARACTER_MODELING_GUIDE.md` or `docs/キャラクターモデリングガイド/README.md` from the repository root. Start from the last handoff. Default to one part per session. Keep other approved parts fixed.

After shape edits, run `python -m halo check <project>`, `python -m halo mesh <project>` and the guide’s part-specific tests. Inspect `python -m halo notes <project> --spin` and four views with clay. Run `python -m halo rehearse <project> --all --build --sheet review --movie` for motion. Verify body motion first. Only record `--ok-body` with the user's actual approval before testing clothes and hair. Never self-approve.

For character modeling, run `python -m halo rehearse <project> --stage 体 --pose status` on resume. Follow `docs/キャラクターモデリングガイド/ポーズ検証.md` for focus, full, review and retry. A focused check alone cannot close the task. Inspect every sheet and movie before recording observations. Repeat with `--stage 服` only after user approval of body motion.

**人物制作は原則1部位1セッション。** 着手前に上記ガイドを読み、変更前後の数値・目視結果・動作シミュレーションの証拠・残件・次の部位を引き継ぐ。必須検査の未実施、失敗、承認待ちを完了扱いにしない。Fix and retest regressions. Report missing checks as pending and leave evidence paths for the next session.
