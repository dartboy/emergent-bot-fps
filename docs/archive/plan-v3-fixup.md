# Arena v3: fix-up and Phase 2 integration plan

Written 2026-12-13. It addresses `docs/archive/report-v3-silo-review.md` (called "the report" below) and replaces its "Suggested order". It covers Phase 2 of `docs/archive/plan-arena-v3.md` ("the v3 plan"). The decisions below were agreed with the user in this session.

## Decisions agreed

| # | Topic | Decision |
| --- | --- | --- |
| D1 | Who codes | Claude works directly in the main checkout. No Codex silos for this phase, so the sandbox problems (report, "Process issues" 1–2) don't apply. |
| D2 | Branching | **Merge first, fix on `v3/base`.** Merge the six silo branches as they are, in plan order, then make every fix on `v3/base` with integrated tests. `v3/trial-merge` is still thrown away; it is not reused. |
| D3 | Encounter rate (issue 1) | Keep the hidden spawn pairs. **Lengthen matches** instead of capping path distance. Pick the pool/league `match_seconds` from a survey: shortest length where about 21/24 maps or more have contact, on both profiles. |
| D4 | Failing bot test (issue 1) | Replace `scripted_bots_find_and_shoot_each_other` (single map) with a **committed multi-map encounter survey that asserts a threshold**. |
| D5 | Respawn (issue 2) | **Hidden-first** on every generated-map respawn: the mirror spawn if the living opponent can't see it, else a hidden candidate sampled from the `Spawn` stream, else the farthest clear candidate. The 2 m rule goes. The playground stays fixed. |
| D6 | Critic (issue 5) | **Critic-only warm-up in PPO** when `--init` is given. The BC value head stays frozen in BC. |
| D7 | Version mismatch (issue 9) | **Reject everywhere.** The client refuses recordings with another `sim_version`, with a clear message, like native replay does. |
| D8 | Packaging and disk (issue 10) | **Enable trainer packaging** so `uv run fps-extract` and `uv run fps-bc` work, and **compress vision shards**. |
| D9 | Assignment ID (issue 7) | **Track it per actor slot.** Validation rejects configs with more than two actors. |
| D10 | Jitter (issue 8 notes) | **Jitter from preset-specific ranges**, which may include non-zero values for knobs a preset leaves at 0. |
| D11 | Manual browser checks | **Claude goes through them in the built-in browser pane.** The user spot-checks anything that needs judgement (feel, F5 takeover). |

## Steps

Each step ends with a commit on `v3/base`. Sim-affecting fixes (steps 2–4) all land **before** the version bump and fixture regeneration (step 6), so fixtures are recorded once.

### Step 1: Merge the silos into `v3/base`

- Merge `v3/a-mapgen`, `v3/b-scripted`, `v3/d-env`, `v3/c-client`, `v3/f-imitation`, `v3/e-league` in that order (`--no-ff`, one merge commit each). Check `crates/browser/src/lib.rs` after B (A + B hunks).
- Run `cargo test --workspace --release --no-fail-fast` once. Expect only the two known failures: the replay fixtures (gen_v2) and the bot encounter test. Anything else is new and gets fixed before moving on.
- `uv sync` in `trainer/` so D's Python bindings are built into the venv (report, issue 10).

**Done 2026-12-13:** merges `f52e33e`…`825c26e`, tree identical to `v3/trial-merge`. Workspace tests: only the two expected failures. Client build passes. `uv sync` needs `--system-certs` on this machine (PyPI TLS fails otherwise). `configs.check_league` and `crates/arena-env/tests/smoke.py` pass against the rebuilt bindings.

### Step 2: Spawn and respawn (issues 2, 3, 4) in `crates/sim`

1. **`StreamKind::Spawn` (issue 3).** Add the variant to `rng.rs`. Switch `World::spawn_index` to `Rng::stream(seed, StreamKind::Spawn, 0)`. Before deleting A's hand-rolled SplitMix stream, write a throwaway check comparing the two over a few thousand draws and note in DECISIONS whether they matched. Draws may differ, since fixtures are regenerated anyway.
2. **Mirrored-pair layout (issue 4).** Validate when the `Level` is built that the candidates hold at least two pairs and at least one mirrored pair (`i ^ 1 == j` twins are mutually symmetric). Return an error from level building rather than panicking later in `spawn_pair().unwrap()`. Add a debug assert in mapgen too.
3. **Hidden-first respawn (issue 2, D5).** Rewrite `World::prepare_respawns`:
   - mirror spawn, if hidden from the living opponent's eye;
   - otherwise a hidden candidate drawn from the `Spawn` stream;
   - otherwise the farthest clear candidate.
   - Test: an opponent standing 3 m and 10 m from the last spawn with line of sight never gets a respawn it can see, when a hidden candidate exists.

**Done 2026-12-14:** `StreamKind::Spawn = 6`; `World::spawn_index` uses it. The throwaway check over 5,000 seeds showed the stream state is identical to A's local derivation, so spawn draws did not change. `Level::check_spawns` (even candidates, ≥ 2 in-range pairs, a mirrored pair) runs in the new `World::try_new`; `World::new` panics with its message, and arena-env names the map seed. `generate_profile` debug-asserts the layout. Hidden-first respawn replaces the 2 m rule; with no living opponent the last spawn is kept. Tests: `respawn_is_hidden_from_a_nearby_opponent`, `level_rejects_bad_spawn_layouts`. `mapgen::visible` is now public for tests.

### Step 3: Encounter survey and match length (issue 1, D3, D4)

1. Commit the survey as a reusable function in sim test support. Inputs: profile (standard / training), map seeds, world seeds, match seconds. Outputs: maps with any shot, kills, time to first shot.
2. Run it at 60, 90, 120 and 180 s, on **standard** (map seeds 100–123) and on **training** (20–80 m), after the step 2 respawn change. Write the table into `DECISIONS.md`.
3. Set `match_seconds` in `configs/pool.toml` and `configs/league.toml` to the shortest length that reaches about 21/24 maps with contact on the training profile. If no length up to 180 s gets there, stop and bring it back to the user. That would mean revisiting a path-distance cap after all.
4. Replace `scripted_bots_find_and_shoot_each_other` with the gate: the survey at the chosen length on standard, asserting **≥ 20/24 maps with a shot** (one under the target, to absorb noise). If it is too slow in debug builds, mark it `#[cfg_attr(debug_assertions, ignore)]` and note that the release run is the authoritative one.

**Done 2026-12-14 (user decision: improve bot search instead of a path cap):** the first survey (`sim::survey`, classic vs classic at temperature 0.5, map seeds 100–123, world seeds 7–9) showed contact was all-or-nothing and independent of length: standard 19/24 maps (seed 7) at every length 60–180 s, training 19–20/24; 59–64 of 72 matches. The stateless classic policy wandered forward and always turned the same way at walls, so on symmetric maps the bots looped through separate regions (23–60 m apart for the whole match). Fix: `bot::search`, a search memory for every scripted preset. It dead-reckons from the bot's own velocity and heading features, keeps 4 m coverage cells, heads first along the spawn facing, then to the least-covered nearby area, and abandons blocked or slow waypoints. It only steers when nothing is seen, heard or felt. After the fix:

| Profile | 60 s | 90 s | 120 s | 180 s | Median first shot |
| --- | --- | --- | --- | --- | --- |
| standard, maps with a shot (seed 7) | 24/24 | 24/24 | 24/24 | 24/24 | 2.5 s |
| training, maps with a shot (seed 7) | 24/24 | 24/24 | 24/24 | 24/24 | 1.8 s |
| matches with a kill (72 per profile) | 72 / 72 | 72 / 72 | 72 / 72 | 72 / 72 | |

`match_seconds = 60` stays in pool.toml and league.toml. Gate `scripted_bots_meet_on_most_maps` (standard, seed 7, 60 s, ≥ 20/24) replaces `scripted_bots_find_and_shoot_each_other`, which became `scripted_bots_decide_every_period`. Table: `cargo test --release -p sim --test encounter -- --ignored --nocapture`.

### Step 4: Scripted bots (issue 8, D10) in `crates/sim/src/bot`

- **Tagger reset.** On a `Died` event in Tag mode, call `brain.reset()` and clear pending fire only. Senses, hearing memory and the previous observation stay. Test with the multi-dummy playground: one dummy dying doesn't wipe another bot's senses.
- **Jitter ranges.** Give each preset a range per knob, so jittered classic can gain hesitation and bursts. Keep the jitter seeded from the bot's own stream. Update `decisions-v3-B.md` before folding it in.
- **`bot_set_knobs` parser.** Replace the split-on-comma cross-check with a small strict parser for flat JSON objects (string keys, number values, rejects anything else).
- **Tagger evidence.** Add a test, or a survey line, counting tags per match for Tagger vs classic on gen_v3 standard maps. Record whether five tags happen in natural play. This only reports and doesn't block.

**Done 2026-12-14:** In Tag mode a death now calls `ScriptedBrain::reset_round` (tags and modes; the search memory stays) and clears fire from pending and held decisions. Senses, hearing and the previous observation stay; the bot's own respawn still resets everything. Test `tag_round_end_keeps_senses` uses the playground dummies. Jitter uses `ScriptedPreset::jitter_ranges()` (common ranges plus per-preset ranges, each containing the preset value); `decisions-v3-B.md` is updated. `bot_set_knobs` uses a strict flat-object parser (`parse_knob_object`) with accept and reject tests. **Tagger evidence** (`tagger_tags_in_natural_play`, 48 matches of 60 s on standard maps against classic): mean 1.67 tags, median 2, max 4. Five tags (hunting) never happened, because classic kills the tagger and each death ends the round. This is reported only.

### Step 5: arena-env (issue 7, D9, issue 11)

- Store `assignment_id` per actor slot in `Arena::queue`. Make `reward_tick` sized from the actor count, or assert it is two.
- Config validation rejects more than two actors, with a test.
- Measure reset cost on large training maps (time per auto-reset, number of `generate_profile` calls). Note it in DECISIONS. Optimize only if it is a noticeable fraction of step time.

**Done 2026-12-14:** `Arena` keeps `assignment_ids` per actor slot (queued per slot, applied at the next episode). `assignment_id()` (actor 1, the opponent) remains for the league. Episode summaries and recordings carry both. The Python `Step` gains `assignment_ids [worlds, actors]`. `reward_tick` asserts two actors. Validation already refused anything but two actors; a three-actor case is now in `bad_configs_are_refused`. **Reset cost** (`examples/reset_cost.rs`, one world and one thread): training 14.1 ms per reset (one generation 3.6 ms, so about 3.9 generations including the size-band search); standard 11.1 ms (about 2.1). That is about 0.5% of a 60 s match's step time, so no optimisation.

### Step 6: Version bump, fixtures, version handling (issue 9, D7)

- Bump `SIM_VERSION` to `sim-0.6.0`.
- Regenerate the `crates/replay` fixtures and the client parity fixtures (`bots_v1`, `gen_mirror_v1`, `gen_rotate_v1`, `browser_session_v1`).
- Remove F's `sim-0.4.0` branch in the fixture test.
- Client: reject recordings with a mismatched `sim_version` in the viewer and the replay path, with a message that names both versions. `parity.mjs` adds a case asserting that an old-version recording is rejected.
- `cargo test --workspace --release` and `node tests/parity.mjs` must both be fully green from here on.

**Done 2026-12-14:** `SIM_VERSION = sim-0.6.0` (history line added). Fixtures regenerated with `replay gen-fixture` (same seeds and lengths). `gen_rotate_v1` moved to map seed 2, because under gen_v3 seed 1 is mirror_z and seed 2 is rotate180. `browser_session_v1` keeps its browser-recorded inputs and is rehashed with the new `replay rehash` command (`rehashed_from: sim-0.4.0`); a bot recording can't be rehashed and must be regenerated. F's `sim-0.4.0` branch is gone. The client viewer (`parseEpisode`) already refused other versions, naming both, and it is the client's only replay path. `parity.mjs` now refuses mismatched fixtures and checks a synthetic `sim-0.5.0` case. `cargo test --workspace --release`, `npm run parity`, `tests/client-v3.mjs` and `tsc` are all green.

### Step 7: Trainer (issues 5, 6, 10, D6, D8)

1. **Critic warm-up.** New config key `critic_warmup_iters` (default 5, used only with `--init`). During warm-up the policy and the GRU trunk are frozen, and only the value loss is applied. Proposed: warm-up iterations don't advance the shaping and anchor fade counters, so the fade schedule starts when the policy starts learning. Log the value loss / explained variance so the warm-up length can be checked.
2. **Packaging.** Set `[tool.uv] package = true` with a build backend in `trainer/pyproject.toml`, so the `fps-extract` and `fps-bc` scripts install. Check that `uv run fps-extract --help` and `uv run fps-bc --help` work. Check E's README imitation commands against F's `decisions-v3-F.md` run instructions.
3. **Shard compression.** Compress vision shards in `dataset.py` (zstd or `np.savez_compressed`, whichever gives the better ratio/speed on a real 20 s recording). Report the measured GB per hour of play. The loader must stream compressed shards without loading everything into memory.
4. **Move `configs/check_league.py`** into the trainer's tests and update any references.
5. **`--promote` counters.** Keep the pool run's iteration and env-step counters on promote (continuous fades). Write this down in DECISIONS.

**Done 2026-12-14:** (1) `ppo.critic_warmup_iters` (default 5, only with `--init`). The value loss trains the value head alone; other gradients are dropped, there is no KL early stop, and `env_steps` (the fade clock) doesn't advance. Metrics carry `critic_warmup`. A smoke run from a BC smoke checkpoint showed KL 0 for five iterations, env steps held at 0, then normal PPO. (2) Packaging: hatchling build, `package = true`; `fps-extract --help` and `fps-bc --help` work. (3) Shards: benchmarked on a real 78 s human recording (rehashed to sim-0.6.0 in a scratch copy). Raw is 7.96 GB per hour; zlib-6 gives 0.46, zstd-3 0.41 and zstd-9 0.32 GB per hour (25×), with decoding at about 2 GB/s. Chunk size barely changes the ratio (32 rows 0.327, 256 rows 0.316 GB per hour), so chunks are 64 rows (3 ms to decode). `fps-extract` compresses after the Rust pass, verifies a round trip and deletes the raw shard. `ChunkedVision` streams with small LRU caches. BC smoke trains on it. `replay rehash` now accepts an empty `bots` list. (4) `configs/check_league.py` moved to `tests/check_league.py` (`uv run python -m tests.check_league`). (5) `--promote` already loads the parent checkpoint's iteration and env-step counters, so the fades are continuous; no change.

### Step 8: Docs

- Fold `docs/archive/decisions-v3-*.md` into `DECISIONS.md`, along with the decisions above, the survey table, the Spawn-stream equivalence result and the reset cost.
- Update `rebuild.md`: Level (spawn candidates, validation, respawn rule), Policy contract stand-ins, Training environment (per-actor IDs, actor limit, match length), Recording contract (version rejection, compressed shards).
- Add the process lessons from the report to the v3 plan's process notes: run dependent-crate tests, check stubs against every "uses stream X / field Y" sentence, and the sandbox limits.

**Done 2026-12-14:** the silo tables, fix-up decisions, survey, measurements and known gaps are in a new `DECISIONS.md` section, "Arena v3", with superseded rows rewritten (A respawn, B tagger, D assignment, F storage). `rebuild.md` is updated: Level (gen_v3 profiles, spawn candidates and pairs, check, Spawn stream, hidden-first respawn), stand-in policies (presets, knobs, jitter, search memory, Tagger), training environment (two actors, profiles and bands, 60 s matches, per-actor assignments, critic warm-up), and recording contract (version rejection, rehash, compressed shards). Process notes went into `plan-arena-v3.md` §6 and the trainer plan's executor notes.

### Step 9: Integration smokes (the v3 plan's lean Phase 2 list)

- Workspace tests and client build, once.
- **League smoke with short matches (issue 6):** `match_seconds = 5`, enough iterations that several episodes finish and at least one frozen snapshot is queued and played. Check that `learner_elo` moves and that assignment IDs come back per actor.
- **BC → PPO:** a human recording over 20 s → `fps-extract` → short `fps-bc` → `train.py --init bc.pt --anchor bc.pt`, checking that the critic warm-up runs and the value loss drops.
- Check one saved training episode in the viewer.
- **Browser checklist (D11)**, in the built-in browser pane: Fragger iterations; normal limits, ties, rematch and practice across hide and resume; F5 takeover and lock; simulated failed upload and retry; a fresh auto-save to the end, with hashes and metadata; quota warning, ZIP export, Clear on selected sessions, migration from the single saved model. Results go in a short checklist table in DECISIONS. The user spot-checks F5 behaviour and feel.

**Done 2026-12-14, except the browser checklist:** workspace tests, parity and the client build are green. A league smoke (8 worlds, 5 s matches, promoted from a BC-initialised pool run) moved `learner_elo` from 965 to 926, added snapshots every 3 iterations and played them as opponents (assignment IDs came back per actor). The BC → PPO path ran a 5-iteration critic warm-up (explained variance 0.16 → 0.51, `env_steps` held). A fresh training episode replayed in the viewer with all 600 ticks matching. In the browser, both Fragger iterations loaded and switched in one session. The rest of the D11 checklist (limits and ties, hide and resume, F5, failed upload and retry, auto-save, quota, ZIP, Clear, migration) needs the browser pane in view at full frame rate: it ran at 7 fps while hidden, so those checks are still open.

### Step 10: Cleanup

- `git worktree remove C:\dev\fps-rust-v3\trial` and `git branch -D v3/trial-merge`.
- Remove the six silo worktrees once their branches are merged. Keep the branches until `v3/base` is merged to main.
- Delete the smoke runs: `C:\dev\fps-rust-v3\e-league\trainer\runs\{epool-*,einit-*,eleague-*}` and `trainer\runs\smoke-20261213-202504`.
- Phase 3 (human play and real training) starts after this. Recording on gen_v3 only starts after step 6.

## Still open

The user agreed to the proposals on 2026-12-13: warm-up iterations don't advance the fades (1), and Elo calibration waits for Phase 3 (4). Items 2 and 3 get settled with data during steps 3 and 9.

1. **Warm-up and fade counters.** Step 7.1 proposes that warm-up iterations don't count toward shaping/anchor fades. Confirm or override.
2. **Survey threshold.** "About 21/24 maps" is based on the gen_v2 baseline. If the training profile is naturally sparser (bigger maps), is a lower bar acceptable there, or does it set the match length on its own?
3. **Elevated-sightline rule (issue 11).** The 80%-of-floor-samples rule is lenient. This plan leaves it alone until someone looks at maps. Should it be tuned in this pass, after a visual check in the viewer?
4. **Elo anchors.** Scripted presets stay provisional at 1000 until calibrated. Calibration (an `eval.py` round robin) fits Phase 3 better than this pass.

**Step 10 done 2026-12-14:** removed the seven worktrees (all silo branches are ancestors of `v3/base` and kept), deleted `v3/trial-merge` (only its own merge commits), and deleted the smoke runs.
