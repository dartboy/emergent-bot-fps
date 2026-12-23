# Bot chase work log

## Phase 1, 23 December 2026

Working on `bot-chase/phase-1` from `30314f5`. Saved the original Vite build under `target/client-30314f5` before edits. Keep this folder when cleaning build artifacts. No pushes, merges or training.

### Shared runtime

- Added the per-tick motor, five-frame history, independent seeded delay and delayed world-bearing evidence. Sounds fade separately to bound history. Preset and Classic aim now use the captured field of view, subtract camera rotation and brake. All 15 marker features are zero. The guessed action is drawn last and never applied.
- Policy v3, state and action v2, vision v5. Kept sim-0.7.0 because the world rules and hash for any applied input stream are unchanged. Old bot decisions require the saved build to regenerate.
- First tests exposed a Tag death reset, a pitch test that accidentally switched to Random on its second pass and a duel with six shots and zero hits before aim correction. Fixed those and a syntax error. Release sim library 42/42 and bots 12/12 passed, including delayed history, full stop, reversal, clipping, stale, reset, repeat command, duel kill and replay. Release workspace check passed.

### Trainer, replay and browser

- Passed marker choices through arena-env to PPO log probabilities and KL, excluding guess entropy. Mirroring is in dataset.py, not bc.py. Human labels omit guesses. Shards use fps-bc-v2 to reject old shapes. New manifests and recordings store the two settings.
- Release workspace initially failed two scenarios. Placement tests now opt out of delay to inspect tick zero. Kept live screen visibility for reward/statistics only, so an early kill still counts. All 11 scenario tests then passed.
- Sampling passed on 6,000 draws at T=0.7 (worst frequency z 4.5). Client typecheck, client-v3 and 12 WASM fixtures passed. Regenerated only bots, scenario_bot and scenario_match. Five trainer checks passed (curriculum, league, robust, runs, status). Known check_queue failure on obsolete 1,110 iteration expectation remains unrelated. Imitation first failed on the old chunk reader test. After fixing the slice and scoring checks the ten-decision synthetic BC smoke test passed. No chase or found-b training.
- Original found-b loaded and exported to target/original/model. First recording request before reset yielded no file. Recording after reset and using the original parity script with the original bindings passed all 720 hashes and scripted commands on native and WASM.
