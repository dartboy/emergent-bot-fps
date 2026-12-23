# Bot chase work log

## Phase 1, 23 December 2026

Working on `bot-chase/phase-1` from `30314f5`. Saved the original Vite build under `target/client-30314f5` before edits. Keep this folder when cleaning build artifacts. No pushes, merges or chase training.

### Shared runtime

- Added the per-tick motor, five-frame history, independent seeded delay and delayed world-bearing evidence. Sounds fade separately to bound history. Preset and Classic aim now use the captured field of view, subtract camera rotation and brake. All 15 marker features are zero. The guessed action is drawn last and never applied.
- Policy v3, state and action v2, vision v5. Kept sim-0.7.0 because the world rules and hash for any applied input stream are unchanged. Old bot decisions require the saved build to regenerate.
- First tests exposed a Tag death reset, a pitch test that accidentally switched to Random on its second pass and a duel with six shots and zero hits before aim correction. Fixed those and a syntax error. Release sim library 42/42 and bots 12/12 passed, including delayed history, full stop, reversal, clipping, stale, reset, repeat command, duel kill and replay. Release workspace check passed.

### Trainer, replay and browser

- Passed marker choices through arena-env to PPO log probabilities and KL, excluding guess entropy. Mirroring is in dataset.py, not bc.py. Human labels omit guesses. Shards use fps-bc-v2 to reject old shapes. New manifests and recordings store the two settings.
- Release workspace initially failed two scenarios. Placement tests now opt out of delay to inspect tick zero. Kept live screen visibility for reward/statistics only, so an early kill still counts. All 11 scenario tests then passed.
- Sampling passed on 6,000 draws at T=0.7 (worst frequency z 4.5). Client typecheck, client-v3 and 12 WASM fixtures passed. Regenerated only bots, scenario_bot and scenario_match. Five trainer checks passed (curriculum, league, robust, runs, status). Known check_queue failure on obsolete 1,110 iteration expectation remains unrelated. Imitation first failed on the old chunk reader test. After fixing the slice and scoring checks the ten-decision synthetic BC smoke test passed. No chase or found-b training.
- Original found-b loaded and exported to target/original/model. First recording request before reset yielded no file. Recording after reset and using the original parity script with the original bindings passed all 720 hashes and scripted commands on native and WASM.

### Fixed tests and retuning

- The first Classic doorway test produced no shots. Now all fighting presets estimate horizontal speed from compensated pixel offsets and account for repeated and skipped frames. Adjusted hesitation and gains for Hesitant, Overcorrector and Parkour. Rebuilt bot fixtures. The seeded duel still passes.
- [Classic results](bot-chase/classic.csv) use seeds 1–20 per distance, default weapon, zero temperature. The harness uses an empty arena, a 600 rpm scripted body hit and gunshot cue every six ticks for surprise, rotating one miss in five for 80%. Defender resolves first. On the other probes the bot holds position, aim and trigger remain free, and an effectively unkillable target moves on a 5 m/s rail. Doorway is 2 m wide at 9 m, crossing at 10 m. Reversal counts all trials, including no shots, over 30 ticks. Score columns distinguish shots missed from trials with any miss.
- Surprise passed in every mode at 5/10/20 m for both accuracies. Attacker won 60/60 at each accuracy, no bot kills, headshots or timeouts. Instant / inertia / delayed had misses on 0 / 8 / 52 of 60 reversals (target 60–90%, only delayed passed). Delayed by distance 16/20, 18/20, 18/20. Doorway hits/shots 80/82, 60/79, 15/50. Prepared shots passed. The delayed bot missed all 23 shots at 5 m on reversal.
- Mechanics and delay passed, including delayed ADS, damage and sound directions, marker inactivity and ordered delivery. After correcting a test syntax typo, release workspace passed 134 tests, two optional encounter surveys ignored. All three modes matched native replay hashes and trainer/WASM commands and states over 120 ticks each (`trainer/scripts/check_feel.py`). All 12 parity fixtures, client-v3, typecheck and separate marker KL and entropy assertions passed.

### Hour 0 and review stop

- Ran `trainer/scripts/transfer_found_b.py` on final iteration 4071. Source SHA-256 `dce3569fc71d92d3056302615d4de767532dd37f713c73cee433abec411d5ccc` rechecked unchanged. The new checkpoint stores provenance and no optimizer. Use a weights-only fork for the existing critic warm-up after approval. Ordinary contract check rejected v2. On 16 seeded inputs with zero added features, first 52 logits matched exactly, value and GRU passed close checks, Keep probability 0.99000007. ONNX export checked against PyTorch. Client loaded it and passed rejection checks and production build.
- [Untrained transfer scores](bot-chase/hour-0.csv) use the same probes. Attacker won every surprise, no bot kills or timeouts. Instant / inertia / delayed reversal trials with misses were 37 / 46 / 28 of 60. Delayed missed the target at 46.7%, with 32 silent trials. Doorway hits were 1/80, 0/0 and 0/0. Both inertial modes failed prepared shots. No retuning of the transferred model. Three 720-tick recordings under `target/hour-0/baseline` passed native and WASM replay. The two inertial matches had no learner shots. Hour 0 is a diagnostic only.
- Reproduce the fixed probes from the root with `cargo build --release -p sim --features feel-tests --example feel` then `target/release/examples/feel.exe` (CSV on stderr). From trainer run `.venv/Scripts/python.exe scripts/transfer_found_b.py ../target/new-transfer` and `.venv/Scripts/python.exe scripts/hour_zero.py ../target/new-transfer/hour-0.pt ../target/new-transfer/baseline` with fresh paths.

### Review fix: damage counted once

- Review found that a change of delay lost the damage amount of a skipped frame and reported a repeated frame's amount twice (about 0.8% of captures each). `perception.rs` now adds skipped damage to the next delivery and reports none on a repeat. Damage direction and sound were unaffected.
- `damage_is_delivered_exactly_once` covers both cases. Workspace tests and all 12 parity fixtures pass without regeneration, and the Classic probe scores are unchanged. `target/client-phase-1` and the hour 0 results predate this fix.

**Waiting for review.** Mechanical and delay checks passed. Classic tracks and wins fights. The setting choice is open. Phase 2 has not started.

1. From the root serve the new build with `python -m http.server 5173 --bind 127.0.0.1 --directory target/client-phase-1`. In one tab visit [A](http://127.0.0.1:5173/?feel=A), [B](http://127.0.0.1:5173/?feel=B), [C](http://127.0.0.1:5173/?feel=C) in turn. Choose Procedural and Classic, keep temperature and extra reaction at zero. Rate fairness, readability and rematch interest 1–5 before revealing the shuffled order via `sessionStorage.getItem("bot-playtest-A")` in that tab's console.
2. For the untrained model, load the ONNX and manifest from `target/hour-0` under Settings → Opponent. Try `?feel=inertia` then `?feel=delayed`. For the original use `python -m http.server 5174 --bind 127.0.0.1 --directory target/client-30314f5` and load the pair in `target/original/model`. All builds, models and recordings here are local under target and would be lost on cargo clean.
