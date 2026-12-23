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

### Fixed tests and retuning

- The first Classic doorway test produced no shots. Now all fighting presets estimate horizontal speed from compensated pixel offsets and account for repeated and skipped frames. Adjusted hesitation and gains for Hesitant, Overcorrector and Parkour. Rebuilt bot fixtures. The seeded duel still passes.
- [Classic results](bot-chase/classic.csv) use seeds 1–20 per distance, default weapon, zero temperature. The harness uses an empty arena, a 600 rpm scripted body hit and gunshot cue every six ticks for surprise, rotating one miss in five for 80%. Defender resolves first. On the other probes the bot holds position, aim and trigger remain free, and an effectively unkillable target moves on a 5 m/s rail. Doorway is 2 m wide at 9 m, crossing at 10 m. Reversal counts all trials, including no shots, over 30 ticks. Score columns distinguish shots missed from trials with any miss.
- Surprise passed in every mode at 5/10/20 m for both accuracies. Attacker won 60/60 at each accuracy, no bot kills, headshots or timeouts. Instant / inertia / delayed had misses on 0 / 8 / 52 of 60 reversals (target 60–90%, only delayed passed). Delayed by distance 16/20, 18/20, 18/20. Doorway hits/shots 80/82, 60/79, 15/50. Prepared shots passed. The delayed bot missed all 23 shots at 5 m on reversal.
- Mechanics and delay passed, including delayed ADS, damage and sound directions, marker inactivity and ordered delivery. After correcting a test syntax typo, release workspace passed 134 tests, two optional encounter surveys ignored. All three modes matched native replay hashes and trainer/WASM commands and states over 120 ticks each (`trainer/scripts/check_feel.py`). All 12 parity fixtures, client-v3, typecheck and separate marker KL and entropy assertions passed.
