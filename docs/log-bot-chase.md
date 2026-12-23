# Bot chase work log

## Phase 1, 23 December 2026

Working on `bot-chase/phase-1` from `30314f5`. Saved the original Vite build under `target/client-30314f5` before edits. Keep this folder when cleaning build artifacts. No pushes, merges or training.

### Shared runtime

- Added the per-tick motor, five-frame history, independent seeded delay and delayed world-bearing evidence. Sounds fade separately to bound history. Preset and Classic aim now use the captured field of view, subtract camera rotation and brake. All 15 marker features are zero. The guessed action is drawn last and never applied.
- Policy v3, state and action v2, vision v5. Kept sim-0.7.0 because the world rules and hash for any applied input stream are unchanged. Old bot decisions require the saved build to regenerate.
- First tests exposed a Tag death reset, a pitch test that accidentally switched to Random on its second pass and a duel with six shots and zero hits before aim correction. Fixed those and a syntax error. Release sim library 42/42 and bots 12/12 passed, including delayed history, full stop, reversal, clipping, stale, reset, repeat command, duel kill and replay. Release workspace check passed.
