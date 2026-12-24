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

### Playtest A, first try: spinning bots

- The user found only A playable. The other two spun or never locked on. The fixed probes hold the bot still in an empty arena and could not show this.
- On real maps against a sprinting player that never shoots, instant Classic turned over 540 degrees in 28% of seconds. `brake` allowed for coasting that instant turning does not have, so corrections flipped sign at full speed. It now knows the turning mode.
- Facing a hit or sound within 10 degrees, Classic resumed the search hint before the delayed image showed the source, and swung up to about 50 degrees away. It now holds the heading while the cue lasts.
- With delay, sights narrowed the view and lost close targets on a reversal. Scripted bots with delayed sight now fire from the hip within 8 m. At 4 m with a reversal every 40 ticks, hits rose from 3 of 73 shots to 27 of 100.
- Tried and dropped: extrapolating a lost target for 300 ms. No clear gain.
- Two regression tests in `bots.rs`, both failing without the first two fixes. `bots_v1.json` and [classic.csv](bot-chase/classic.csv) regenerated. Delayed reversals with a miss are now 45 of 60 (75%), and rear attackers still win every trial.
- The A/B/C order was stored per tab, so opening each link in a new tab reshuffled it and could repeat a mode. It is now shared across the browser under `localStorage` key `bot-playtest-A2`. New build: `target/client-phase-1b`. The hour 0 scores do not use the scripted brain and still stand.

### Playtest A, second try

- On the fixed build the user rated inertia only and instant a dead heat. Inertia with delay was not in the top two. No setting is chosen yet. Inertia only misses after 13% of reversals, short of the 60-90% target, so a shorter delay has been suggested but not built.

### Delay length comparison

- The user asked for inertia only against a shorter and a longer delay. `BotConfig::delay_captures` sets the range in 50 ms captures. The default is still 2-4 (100-200 ms). Recordings store it, and `replay verify` rejects a recording with the wrong value.
- Blind links are `?feel=X`, `Y` and `Z`, with the order under `localStorage` key `bot-playtest-delay`. Build: `target/client-phase-1c`.

| Setting | Captures | Reversal trials with a miss | Doorway hits/shots |
|---|---|---|---|
| Inertia only | none | 8/60 (13%) | 60/79 |
| Short | 1-2 (50-100 ms) | 37/60 (62%) | 29/60 |
| Long | 2-3 (100-150 ms) | 44/60 (73%) | 20/47 |
| Original delay | 2-4 (100-200 ms) | 45/60 (75%) | 15/50 |

Rear attackers won every trial in all of them. Rows are in [classic.csv](bot-chase/classic.csv).

### Setting chosen: inertia only

- The user picked Y in the blind test. The revealed name was `inertia`: inertia with no perception delay.
- `perception_delay` is now off by default in `BotConfig`, the trainer's `EnvConfig` and the client. Inertia stays on. This departed from the plan's original C3, a 100-200 ms delay in training and play. The user has since approved updating the plan to match.
- Known cost: Classic misses after 13% of reversals, below the 60-90% target.
- The delay code, its tests and the `?feel=` modes stay. The trainer config and manifests carry on/off but not the range. Add the range first if training ever uses a delay other than 100-200 ms.
- `scenario_bot_v1.json` and `scenario_match_v1.json` regenerated with the new default. `bots_v1.json` keeps the delay on, so parity covers both. Workspace tests, 12 parity fixtures, client-v3, typecheck, `check_sampling.py` and `check_feel.py` pass. Build: `target/client-phase-1d`.

### Healing over time

- The user wanted healing before phase 2 training and approved the starting values below as the defaults.
- Players, including bots, heal once `health_regen_delay` seconds pass without damage, at `health_regen_rate` health per second. The defaults are 4 s and 25/s. A rate of 0 turns it off. Scripted target dummies never heal, so aim drills are unchanged. The first version went by pawn kind and left out bots, because the opponent slot is a `Dummy` pawn. It now goes by controller, with a test.
- The rules changed, so this is `sim-0.8.0` and all 12 fixtures were regenerated. Recorded inputs are identical in all but `bots_v1.json`, where the wounded bot now heals and the match plays out differently. The Classic feel scores are unchanged. Older recordings need an older build.
- The policy contract is unchanged. A bot sees its own health but not the time left before healing.
- Still to build before training, now in the plan: a 40 health maximum for chase opponents, and a damage reward that doesn't pay again for healed health.
- Workspace tests (five new in `crates/sim/tests/health.rs`), parity, client-v3, typecheck, `check_sampling.py` and `check_feel.py` pass. In the browser, 50 health stayed flat for 4 s, then reached 100 two seconds later. Build: `target/client-phase-1e`.

**Phase 1 is done.** Mechanical and delay checks passed. Classic tracks and wins fights. The setting is inertia only. Phase 2 has not started. The steps below are how playtest A was first run.

1. From the root serve the new build with `python -m http.server 5173 --bind 127.0.0.1 --directory target/client-phase-1`. In one tab visit [A](http://127.0.0.1:5173/?feel=A), [B](http://127.0.0.1:5173/?feel=B), [C](http://127.0.0.1:5173/?feel=C) in turn. Choose Procedural and Classic, keep temperature and extra reaction at zero. Rate fairness, readability and rematch interest 1–5 before revealing the shuffled order via `sessionStorage.getItem("bot-playtest-A")` in that tab's console.
2. For the untrained model, load the ONNX and manifest from `target/hour-0` under Settings → Opponent. Try `?feel=inertia` then `?feel=delayed`. For the original use `python -m http.server 5174 --bind 127.0.0.1 --directory target/client-30314f5` and load the pair in `target/original/model`. All builds, models and recordings here are local under target and would be lost on cargo clean.

## Overnight pursuit, 23 December

- User requested the full course unattended. Preserve hour one for later human review. No subjective scores inferred.
- Private points use delivered camera and packed depth only. A repeated frame cannot overwrite a choice. Kill and goal clears reject earlier frames. Checked requires a projected pixel showing space beyond the point.
- Release sim library and bots tests passed (44 + 17), including identical full tensors on divergent silent routes with both delay settings, stored-depth reconstruction and motor independence. Fixed a synthetic Tag test submitting without a capture. Viewer and cross-runtime checks pending.
- Five chase presets use seeded walk-grid routes and recorded controls, recall uses a visible navigation goal and a half turn at one second. Long hide favours the ten most distant visible starts on large maps, not a guaranteed 20–40 s path. Route fallback sets placement_miss. A patrol repeats its route. The task cursor advances even during raw replay. New scenarios only, existing command hashes unchanged. Training recordings include private points separately from input.
- Passed six health tests including motion and 40 max on all five presets, reward low-water test, workspace check, 12 parity fixtures, 6000 Rust sampling comparisons. Transfer reproduced the logged source hash and matched first 52 logits exactly (Keep 0.99). Phase 1 old-build check above stands. Smoke started on CUDA, 96 worlds, foundation/pursuit-smoke from target/chase-start.

### Route and replay review

- Initial run probe showed all 16 inspected props dead by 1.5 seconds. Chase now begins with a normal empty-mag reload (1.8 s) and favours visible starts near cover. Departure at 1–1.2 s, then a second waypoint beyond the first corner for run. No extra reward, immunity or changes to matches. Initial turns toward the target are part of scenario setup.
- First chase replay diverged in WASM on tick 1. Choose route indices by taking the remainder in u64 before converting to usize. All four final rehearsal recordings matched native and WASM hashes. Trainer/wasm state and motor parity passed in all three settings. Additional occlusion, sky, wall, expiry and goal-clear checks passed. Browser build and typecheck passed. No human visual inspection yet.
- The viewer projects actor-specific markers, ages, uncertainty, checked state and choice from recorded samples. Old recordings have no marker stream. Build in target/client-pursuit. Use the actor selector to follow the learner. Private geometry stays out of policy input.

### Training setup and review

- The first 25 smoke iterations already had 100% visible-goal kills and 56.8% mean strafe accuracy, above C9. Start the main run from the transfer (not smoke) with 0% aim, 60% chase, 15% navigation and 25% matches. The 30-minute validation on separate seeds can restore 5% or 25% aim. No motor or delay change. The sampler compensates for average decision counts per episode. Mix threshold and resume tests passed.
- Found a missing marker action in PPO carry across rollout boundaries during the smoke. Fixed before main training. Fresh optimizer, warm-up and source hashes retained. No in-place edits to old runs.
- An isolated six-iteration integration test under target/course-test used a simulated hour boundary, a 12-world batch, frequent reviews, a checkpoint and ONNX verification. Its 24 trial run probe had one placement miss, 16 qualifying losses, 16 returns and only Keep. These are rehearsal results, not the trained hour one. The small review script completed, including six opponents and the feel harness. A separate mock controller test verified report creation and blind assembly.
- The driver in trainer/scripts/overnight_chase.py waits for 900 s of smoke, successful export and aim recovery. It resumes the same run with cumulative budgets 1 through 6, keeping review time outside training. After hour one, stop for zero finds and zero recall or if no run trial lost sight. Stop after two consecutive hours without an increase over the previous hour in any of run refind, navigation or recall. These are automated stand-ins for the requested unattended run. Subjective reviews remain open.
- Hourly tests use seed 910771, first episode per world, temperature zero, 48 worlds for run, 12 for other chase drills, 32 for movement and aim, six for each preset. The refind denominator excludes episodes without one second unseen. Abandoned means not found again by episode end. Wrong exits are estimated from two metres of net movement away while unseen, not exact doorway counts. Path ratio uses walk-grid distance and can fall below one when taking diagonals. Replays are extra episodes separate from the scored sample. Marker error order is seen then guess. The no-input and locked tests change only the 15 feature values. Keep, moves, place, reset and clear are indices 0, 1–8, 9, 10 and 11.
- The final browser build is target/client-pursuit. From the root use `python -m http.server 5173 --bind 127.0.0.1 --directory target/client-pursuit` and open http://127.0.0.1:5173. Drop an ONNX and its manifest together, or drop one review recording. For blind play, use trainer/runs/foundation/pursuit/playtest-B A, B and C in order, before opening reveal.txt. Rate fair, readable and want a rematch from 1 to 5. Note searches, deception, surprise wins and reversals.

### Launch

- Final release workspace passed 147 tests, two optional surveys ignored. All 12 fixtures passed. The actual hour-zero network on the fixed chase seeds found 28 of 29 qualifying run targets in 48 trials, median 4.325 s, four timeouts and one placement miss. Navigation 17/32 misses 70%. Recall 23/32. Strafe accuracy 60.1% exceeds 45%, median first hit 358 ms. Long hide median refind 2.25 s does not demonstrate the intended long memory. See [baseline](bot-chase/hour-zero-chase.json). No guess moves at temperature zero.
- Smoke completed in 904 s, 228 iterations, 2.80 M decisions, mean 3155 decisions/s. Five exports. Visible aim success 100% in both the first five and last 25 iterations. Main run foundation/pursuit started at 21:53 local, directly from target/chase-start/hour-0.pt, CUDA, 96 worlds. Its launcher uses the final extension in target/chase-final to keep it separate from the smoke process. Do not clean target during this run.
- Progress in target/pursuit.log and trainer/runs/foundation/pursuit/status.json. After each evaluation see review.md, reviews/hour-N/report.json and scores.csv under the run. Named pairs go in export/hour-N. Playtest B and final acceptance remain pending. Baseline refind is already close to the ceiling, so a high score alone cannot establish improvement.
