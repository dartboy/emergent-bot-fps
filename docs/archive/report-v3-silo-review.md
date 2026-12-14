# Arena v3: review of the Phase 0 and Phase 1 agent work

Written 2026-12-13 by the orchestrator (Claude) after the parallel Codex run. It is meant as the starting brief for a fresh session that fixes the issues below and then does Phase 2 of `docs/archive/plan-arena-v3.md`.

## What was run

| Step | Who | Branch / commit | Notes |
| --- | --- | --- | --- |
| Phase 0.1: commit pre-v3 WIP | orchestrator | `v3/base` `b14679d` | `master` left untouched at `47c15b5`. |
| Phase 0.2–0.3: contract stubs C1–C6 | Codex gpt-6.3-astra, low effort | `v3/base` `afe8985` | Agent wrote the code. The sandbox blocked `git` and `uv`, so the orchestrator ran the trainer smoke test (pass) and committed. |
| Silo A: map generator | Codex | `v3/a-mapgen` | worktree `C:\dev\fps-rust-v3\a-mapgen` |
| Silo B: scripted presets | Codex | `v3/b-scripted` `31b3d45` | worktree `...\b-scripted` |
| Silo C: client | Codex | `v3/c-client` | worktree `...\c-client` |
| Silo D: arena-env | Codex | `v3/d-env` `9f52970` | worktree `...\d-env` |
| Silo E: trainer and league | Codex | `v3/e-league` | worktree `...\e-league` |
| Silo F: imitation | Codex | `v3/f-imitation` | worktree `...\f-imitation` |
| Trial merge (review only) | orchestrator | `v3/trial-merge` | worktree `...\trial`. A→B→D→C→F→E, plan order. **Throwaway: do not build on it.** |

All six silos ran in parallel from `afe8985`. Each was told the others were working at the same time and given the ownership rules. **No silo touched a file outside its ownership.** I checked every diff's file list against section 4 of the plan.

The Codex sandbox (Windows, `workspace-write`) denied every silo `.git` index writes, even with `--add-dir C:\dev\fps-rust\.git`. So every silo commit was made by the orchestrator, with the Codex co-author line. Fix this before reusing the workflow (see "Process issues").

## Integrated state (trial merge)

- **Merges:** all six branches merge cleanly. The only auto-merge was `crates/browser/src/lib.rs` (A + B hunks), with no conflicts.
- **`cargo test --workspace --release --no-fail-fast`:** everything passes except two tests.
  1. `replay::recording::tests::checked_in_fixtures_replay_natively`. **Expected**: the gen fixtures were recorded on `gen_v2`. They are regenerated at the Phase 2 version bump.
  2. `sim/tests/bots.rs::scripted_bots_find_and_shoot_each_other`. **Not expected.** See issue 1.
- **Client:** `npm run build` passes. `node tests/parity.mjs` passes three fixtures and fails `bots_v1`, `gen_mirror_v1` and `gen_rotate_v1`. All three fail with "recorded on gen_v2, wasm builds gen_v3", which is expected until the fixtures are regenerated.
- **Trainer (silo E's branch, real venv, orchestrator-run):** `python -m configs.check_league` passes. `configs/pool.toml` ran 2 iterations on 2 worlds. `--init` and `--anchor` both ran from that checkpoint. `configs/league.toml --promote <pool run>` ran 3 iterations. ONNX export worked each time. All of this ran against Phase 0 stubs: training maps behaved like standard, and every preset behaved like classic.
- **Imitation (silo F's branch, orchestrator-run):** `uv run python ../crates/replay/tests/imitation.py --export` passes: Rust/Python parity, labels, gaps, mirroring, loss decrease (10.23 → 9.79), checkpoint and ONNX export.

## Issues, most important first

### 1. Hidden spawn pairs cut encounter rates, and a sim test now fails (A)

`scripted_bots_find_and_shoot_each_other` fails on silo A's branch alone. A never ran `sim/tests/bots.rs`, only its own mapgen, determinism and movement tests. On map `3` (world seed 7), two classic bots fire **zero shots in 60 s**.

To quantify it, I ran classic vs classic for 60 s on 24 maps (map seeds 100–123, world seeds 7–30):

| Tree | Maps with any shot | Total kills |
| --- | --- | --- |
| base (`gen_v2`, symmetric spawns) | 21/24 | 228 |
| trial merge (`gen_v3`, LOS-free pairs) | 18/24 | 164 |

One standard map in four goes a whole 60 s training match without contact, and kills drop about 28%. Pool and league matches are 60 s, so this directly costs sample efficiency, and the plan already flags it ("revisit after observing encounter rates"). Things to decide:
- whether the test should be fixed (pick a map/seed that engages, or play longer) or kept as a canary;
- whether spawn pairs need a maximum path distance, or the pool/league `match_seconds` should go up;
- the same survey on the **training** profile (20–80 m), once a harness exists. The arena-env smoke would do.

The survey code is not committed. It was a temporary `#[ignore]` test appended to `sim/tests/bots.rs` in the trial worktree.

### 2. Respawn allows spawn camping (A)

`World::prepare_respawns` (`crates/sim/src/world.rs`, A's branch) keeps the pawn's last spawn unless the living opponent is **within 2 m horizontally** of it. Visibility is only checked inside that branch. An opponent standing 3 m or more from the spawn with line of sight gets a free kill every life. This follows the handoff literally ("when the opponent is within 2 m…"), but PPO and the league will find the exploit. Suggested fix: on every generated-map respawn, prefer candidates hidden from the living opponent (mirror first, then a sampled hidden one), and fall back to farthest-clear only when none are hidden.

### 3. `StreamKind::Spawn` was missing from the Phase 0 stubs (A, integrator)

The plan says the world draws its spawn pair from stream `Spawn`, but Phase 0 never added that enum variant. A hand-rolled an "equivalent" SplitMix stream in `World::spawn_index` (discriminant 6, keyed by tick), to stay within its ownership. Integrator task: add `StreamKind::Spawn` in `rng.rs`, switch `spawn_index` to `Rng::stream(seed, StreamKind::Spawn, 0)`, and confirm the draws match (A claims equivalence, which is unverified). This changes nothing else, since fixtures are regenerated anyway.

### 4. Mirrored pair mode relies on an implicit layout (A)

Mirrored mode filters pairs with `i ^ 1 == j`. That assumes candidates are stored as adjacent symmetric twins. Simultaneous respawn calls `spawn_pair().unwrap()`, which panics if no pair passes the filter. The generator promises at least two pairs, one of them mirrored, but nothing asserts it at the use site. Add a debug assert in mapgen, or validate when the `Level` is built.

### 5. BC freezes the value head, so PPO starts with an untrained critic (F, E)

F's `bc.py` freezes the value head. `train.py --init bc.pt` then starts PPO with the BC policy and a random value head. Early advantages are noise and can pull the policy away from BC before the KL anchor holds it. The plan doesn't cover this. Consider a short critic-only warm-up (a few iterations with the policy frozen) when `--init` is given, or fit the value head during BC on Monte-Carlo returns from the recordings.

### 6. League path barely exercised against the real env (E)

The 3-iteration league smoke finished **0 episodes**: 60 s matches against 6.4 s rollouts. So frozen-snapshot opponents, queued assignments after auto-reset, and Elo updates were only checked with E's fake env. Before Phase 3, run a league smoke with a short `match_seconds` (for example 5 s) so several episodes complete and at least one frozen opponent is queued and played. `learner_elo` stayed at 1000. Scripted Elo anchors are provisional at 1000 until calibrated.

Also:
- check that `--promote` continuing the pool run's counters is intended (`it 3`, `env_steps 768`). It keeps the shaping and anchor fades continuous, which is probably right, but say so in the decisions.
- `configs/check_league.py` is a test placed in the configs folder. Move it.

### 7. Assignment ID only tracks actor 1 (D)

`Arena::queue` records `assignment_id` only when `actor == 1` ("actor 1 owns the world assignment ID"). A replacement queued for actor 0 with an ID silently drops the ID. That's fine while the learner is always actor 0, but it's a trap for side-swapped or NN-vs-NN layouts. Either reject IDs for actor 0 or track them per actor. The reward arrays in `reward_tick` are also fixed at `[0.0; 2]`. Confirm that config validation rejects more than two actors.

### 8. Tagger resets the whole bot on any death (B)

`Bot::after_step` calls the full `Bot::reset()` (sensor, senses, pending commands, previous observation) when **any** `Died` event happens and the bot is in Tag mode. The plan only asks for the Tagger *mode* (tags and hunter flag) to clear. Resetting senses and hearing memory on the opponent's death is broader than intended. In the multi-dummy playground, any dummy's death clears it. Limit it to `brain.reset()` plus pending fire.

Other notes on B:
- `bot_set_knobs` validates by re-splitting the JSON on `,` and comparing to `parse_flat_json`. It works but is brittle. A small strict parser would be cleaner.
- `jitter` skips knobs whose value is 0, so jittered classic never gains hesitation or bursts. This is intentional per `decisions-v3-B.md`, but it limits pool diversity. Consider jittering from preset-specific ranges instead.
- There's no evidence the Tagger reaches five tags in natural play on the new maps.

### 9. Version handling differs between replay and the client (F, C)

F made `replay::parse` hard-reject `sim_version` mismatches (previously a warning). This follows the plan. Two loose ends:
- F's fixture test now branches on whether `browser_session_v1.json` is `sim-0.4.0` and asserts rejection. Remove the branch when fixtures are regenerated.
- `client/tests/parity.mjs` still replays the same sim-0.4.0 browser fixture as "ok". The client and the native replay now disagree on what's acceptable. Decide which is right (the plan says reject) and align them.

### 10. Packaging and environment loose ends (F, D, integrator)

- F added `fps-extract` and `fps-bc` console scripts, but `trainer/pyproject.toml` has `[tool.uv] package = false`, so they won't install. Either enable packaging or drop the entries. The module commands work: `python -m fps_trainer.dataset` and `python -m fps_trainer.bc`.
- E's README imitation section was written from F's handoff, not F's code. Check the command names against F's `decisions-v3-F.md` "Run instructions".
- D built its Python extension by hand into `target/python`. No worktree venv has D's bindings yet, so rebuild with `uv sync` after merging.
- F estimates about **8 GB per hour of play** of uncompressed vision shards, so the 2–4 h Phase 3 target means 16–32 GB. Plan the disk space, or add compression.

### 11. Smaller items

- A: the elevated-sightline rule only rejects a 3 m cell that sees ≥ 80% of floor samples (5×5 lattice). That's lenient compared with the plan's intent, so tune it after looking at maps.
- D: size-band sampling can call the full `generate_profile` up to 32 times per reset. That's harmless now, but measure reset cost on large training maps, because it runs on every auto-reset.
- C: the client rejects 0 in the limit inputs (`min=1`), so "off" exists only through Unlimited practice. That's consistent with the plan, just worth knowing. Recording flushes every 300 ticks are labelled `"hidden"`, which only matters for logs.
- C: the optional advanced knob editor was skipped (allowed).

## Manual acceptance nobody could do (needs a person and a browser)

From silo C, in one browser session:
- switch Fragger iterations;
- check normal limits, ties, rematch and practice across hide and resume;
- check that F5 takes over and locks;
- simulate a failed upload, then retry;
- watch a fresh auto-save to the end, checking hashes and metadata;
- check the local quota warning, ZIP export, Clear on selected sessions, and migration from the single saved model.

C's automated `client/tests/client-v3.mjs --fragger` passes (orchestrator rerun: all six Fragger exports OK).

## Process issues for next time

1. **Git inside the Codex sandbox.** `codex exec -s workspace-write --add-dir <repo>\.git` still couldn't create `.git/worktrees/<name>/index.lock` on Windows. Options: let the orchestrator commit (as here); use full worktree clones instead of linked worktrees; or run Codex with a less restrictive Windows sandbox setting (the user's call).
2. **`uv` and the venv's Python are blocked in the sandbox.** Agents fell back to building extensions by hand (D), setting `PYTHONHOME` (F), or **Blender's bundled Python** (E, which meant none of E's PyTorch code ran in-agent). Pre-building the venv helped only partly. The orchestrator had to rerun every Python check.
3. **Agents ran too-narrow test sets.** A's change broke a bot test it never ran. Next time, tell each silo to also run the tests of every crate that depends on its files (for A, all of `sim`).
4. **Phase 0 missed a contract item** (`StreamKind::Spawn`). Next time, check the stubs against every "uses stream X / field Y" sentence in the handoffs.

## Suggested order for the fix-up session

1. Fix issues 2, 3 and 4 on `v3/a-mapgen`, and decide issue 1 (test plus encounter-rate policy).
2. Fix issue 8 on `v3/b-scripted`, and issue 7 on `v3/d-env`.
3. Then run Phase 2 as planned: merge A, B, D, C, F, E into `v3/base` (not the throwaway `v3/trial-merge`); bump `SIM_VERSION` to `sim-0.6.0`; regenerate fixtures and remove F's fixture-version branch (issue 9); fold in the `docs/archive/decisions-v3-*.md` files; update `rebuild.md`; `uv sync`.
4. Integration smokes: a league run with short matches (issue 6), the encounter survey on the training profile (issue 1), the BC → PPO start with a critic warm-up decision (issue 5), and the manual browser checklist above.
5. Clean up: `git worktree remove C:\dev\fps-rust-v3\trial` and `git branch -D v3/trial-merge`, plus the smoke runs under `C:\dev\fps-rust-v3\e-league\trainer\runs\` (`epool-*`, `einit-*`, `eleague-*`) and `trainer\runs\smoke-20261213-202504` in the main checkout.
