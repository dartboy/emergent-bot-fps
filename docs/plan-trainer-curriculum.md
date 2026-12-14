# Trainer v4: robust runs, forking, foundation curriculum, self-play, experiments

Written 2026-12-14 with the user. Phases are run one at a time on `v3/base` (later a fresh branch off it) by Claude sessions or, when the user asks, by a Codex agent (`codex exec`) that Claude briefs and reviews. Each phase ends with a commit, updated `trainer/README.md`, and new entries in `DECISIONS.md`.

## Goals

1. Training runs for many hours unattended. Errors are handled in-process where possible; a crash restarts from the last good checkpoint.
2. Runs are customizable and **forkable**: any checkpoint of any run can be the base for a new run with a different config.
3. A **foundation curriculum** (recurrent PPO) teaches movement → navigation → aiming → tracking → finding and engaging an opponent → full gameplay, in simplified scenarios.
4. A model with foundation skills can be **forked into self-play**, against its own snapshots, other runs' checkpoints and scripted bots.
5. Separate models can be trained in different **styles** (reward profile, opponent diet, PPO hyperparameters) and compared.
6. Human imitation is a later phase and isn't covered here. A BC checkpoint only needs to be usable as a fork base.

**First milestone after this plan:** the user runs the foundation curriculum for about 6 hours and asks Claude for progress during the day.

## Decisions agreed

| # | Topic | Decision |
| --- | --- | --- |
| T1 | Order | Finish `docs/archive/plan-v3-fixup.md` steps 2–10 first (Phase 0). Then archive old docs. |
| T2 | Docs hygiene | After Phase 0, `docs/` holds only useful context for future agents and the open plans. Everything else moves to `docs/archive/`. |
| T3 | Curriculum rewards | **Stage-only task rewards** are allowed (goal reached, dummy damage, stronger explore bonus). The full-gameplay stage and everything forked from it (self-play, experiments) use only the game reward plus the approved annealed shaping (explore, no-target-shot). Task rewards never carry into self-play. |
| T4 | Env scope | **New scenario modes in arena-env/sim** (Rust), with a sim version bump. |
| T5 | Goals | Both **visible goal markers** and **exploration**. Default marker: a tall beacon carrying a new object-class bit in plane B (see Phase 4). The policy contract doesn't change. |
| T6 | Advancement | **Automatic gates with min/max iteration limits.** CLI can force-advance or hold a stage. |
| T7 | Curriculum shape | No completion goal. Stages unlock in order over roughly the first 3 hours. The run then **blends** all unlocked stages and **periodically reviews** earlier ones: frozen-policy evaluation, and a stage that regresses gets more weight. A stage that hits its max budget without passing is marked `timed_out`, unlocks the next one and stays in the rotation with extra weight. |
| T8 | Forgetting | Every stage is a **configurable weighted mix** of scenarios, including earlier ones. |
| T9 | Recovery | **In-process hardening plus a supervisor process** that restarts from `latest.pt` within a retry budget. |
| T10 | Forking | Branch from **any checkpoint or milestone** of any run and **change the config** on the fork. Parent and config diff are recorded. Default: weights only; optimizer, counters and league start fresh. |
| T11 | Monitoring | **Clear command-line logs** plus a log file and `status.json`. `fps-status` prints a summary Claude can read back later. No dashboard or TensorBoard. |
| T12 | GPU | **One run at a time**, from a simple queue. |
| T13 | Self-play | **Extend the existing league** (`league.py`): own snapshots, checkpoints from other runs, scripted presets, configurable weights. |
| T14 | Experiment dimensions | Reward profile, opponent diet, PPO hyperparameters. Network architecture stays fixed (one policy contract). |
| T15 | Comparison | **Round-robin eval with a report** (extends `eval.py`): Elo, matchup table, behaviour stats, episodes to watch. |
| T16 | Naming | Runs and models are named after the program/curriculum and stage they came from (Phase 1). |

## Throughput reference

`fragger-20261213-225720`, 96 worlds, RTX 5080: about **1,700 learner decisions/s**, so about 6 M per hour and 36 M in 6 hours (rollout 3.9 s and update 1.0 s per iteration of 12,288 decisions). Short solo scenarios should run faster per decision. Phase 4 measures this.

---

## Phase 0: Finish fix-up, commit pending work, archive docs

1. Commit the uncommitted ONNX hardening in `trainer/fps_trainer/export.py` (relative tolerance) and `train.py` (export failure no longer ends the run) as its own commit.
2. Carry out `docs/archive/plan-v3-fixup.md` **steps 2–10 as written**: respawn, encounter survey and match length, scripted bots, arena-env, version bump and fixtures, trainer critic warm-up, packaging and shards, docs, integration smokes, cleanup. That plan's own decisions and stop conditions apply. Note in its "Done" lines as you go.
3. **Docs cleanup (T2).** Create `docs/archive/` and `git mv` every file in `docs/` into it except this plan. Then `grep -rn "docs/" --include=*.rs --include=*.py --include=*.md --include=*.toml --include=*.mjs --include=*.ts .` (excluding `target/`, `node_modules/`, `docs/archive/`) and fix every reference so it points at `docs/archive/...`. Examples: `trainer/README.md` → `docs/archive/browser.md`, code comments → `docs/archive/bot-plan.md`. Root files (`DECISIONS.md`, `rebuild.md`) stay where they are. If a moved doc is clearly still live reference material for agents (for example the browser guide), list it in the commit message so the user can decide whether to bring it back. Don't bring it back unasked.

**Done when:** the fix-up plan is fully done, `cargo test --workspace --release` and `node tests/parity.mjs` are green, `docs/` contains only `archive/` and this plan, and no references are broken.

**Done 2026-12-14**, with one item open: the D11 browser checklist (in-match limits, hide/resume, F5, upload retry, auto-save, quota, ZIP, Clear, migration) still needs a pass with the browser pane in view; model switching and episode viewing passed. See the Step 9 note in `docs/archive/plan-v3-fixup.md`. Moved docs that agents may still want as reference: `archive/browser.md` (browser client guide) and `archive/bot-plan.md` (bot I/O contract, cited by code comments).

---

## Phase 1: Run layout, naming, lineage and forking (Python)

**Folder layout and naming (T16).**

```
trainer/runs/
  registry.jsonl                      # one line per run: id, program, parent, fork point, config path, status, times
  queue.json                          # Phase 6
  <program>/<run>/                    # e.g. foundation/found-a, selfplay/sp-found-a-1, exp/fragger-vs-survivor/surv
    run.json                          # resolved config, parent {run, checkpoint, milestone}, config diff vs parent, env spec, commit
    train.log                         # everything printed to the console (Phase 3)
    status.json                       # Phase 3
    events.jsonl                      # crashes, restarts, rollbacks, stage changes, gate results (Phase 2/5)
    metrics.jsonl
    checkpoints/it001840.pt  latest.pt
    milestones/<stage>.pt             # copied when a stage gate passes (Phase 5); also `final.pt`
    export/<model_id>/
    episodes/
```

- **Program** is the top-level purpose: `foundation`, `selfplay`, `exp`, `bc`, `misc`. It comes from `run.program` in the config.
- **Run name** comes from config or `--name`. The CLI refuses an existing name unless `--resume`, so there are no timestamp suffixes. If no name is given, the CLI picks `<config-stem>-<n>`.
- **Model id** (ONNX manifest, league, eval reports): `<program>/<run>@<stage>.it<N>`, for example `foundation/found-a@aim_static.it1840`. Outside a curriculum the stage is omitted.
- A **reference** is how every command names a checkpoint: `<program>/<run>` (latest), `…@it1840`, `…@<milestone>` (for example `foundation/found-a@navigate`), or a plain `.pt` path (BC models, old runs).
- `fps-runs list | tree | show <ref>` prints the registry, the lineage tree (fork points included) and one run's summary.
- Old flat runs in `trainer/runs/` are left alone. `show` and `fork` accept their paths.

**CLI.** Use one entry point, `fps-train` (registered in `pyproject.toml`, wrapping `fps_trainer.train`):

- `fps-train new <config> [--name N] [--set section.key=value ...]`
- `fps-train resume <ref>`: continue from the run's latest checkpoint with its saved config (today's `--resume`).
- `fps-train fork <ref> <config> [--name N] [--set ...] [--keep optimizer,counters,league] [--anchor <ref>]` (T10): load weights from the reference; by default optimizer, counters, fade schedules and league are fresh. `--keep` carries the listed parts over (this replaces `--promote`). Write `parent` and a key-by-key `config_diff` against the parent's resolved config into `run.json`.
- Keep `--init`/`--anchor` working as aliases for one release, with a deprecation note.
- `--set` overrides replace the one-off flags (`--worlds`, `--iterations`), which become aliases.

**Done when:** you can create a smoke run, fork it twice from different iterations with changed configs, resume a fork, and `fps-runs tree` shows the lineage. Unit tests cover reference parsing, the config diff and the `--keep` combinations.

**Done 2026-12-14** (`d9df893`, Codex + Claude review). Smoke: new run, forks from it6 and latest with `--set`/`--keep`, resume of a fork, `fps-runs tree`. `--keep league` works only from checkpoints whose league snapshots are still on disk (pruned ones are deleted).

---

## Phase 2: Robustness (Python)

**In-process (T9).**

- **Atomic writes** for checkpoints, `status.json`, registry lines and league files: write to `*.tmp`, `fsync`, then `os.replace`. On Windows, retry `os.replace` a few times on `PermissionError`, because antivirus or indexing can hold files open.
- **Checkpoint cadence by wall time as well**: `run.checkpoint_minutes` (default 10) in addition to `checkpoint_every`. **Retention**: keep the last `run.keep_checkpoints` (default 10), plus every `run.keep_every` (default 500 iterations), plus every milestone. Delete the rest.
- **Non-fatal side jobs.** ONNX export (already done in Phase 0), episode recording, league snapshots and review evaluations each get a `guarded(name)` wrapper. On an exception it logs an event and a warning line and the run continues. More than N consecutive failures of the same job disable that job for the rest of the run, with an event.
- **Numerical guard.** Before `optimizer.step()`, check the loss and the gradient norm for non-finite values. A bad minibatch is skipped with an event. If more than `ppo.max_bad_updates` (default 3) happen in 20 iterations, or the weights become non-finite, **roll back** to the last good checkpoint: weights, optimizer, RNG. Then halve the learning rate for `ppo.rollback_cooldown` iterations (default 50), log an event, and continue. Three rollbacks within an hour are fatal (exit code 3). The supervisor then stops instead of looping.
- **Env failure.** If `VecEnv.step` or `reset` raises, rebuild the env (new worlds, GRU states reset) and continue from the current weights, up to `run.env_retries` per hour (default 5). After that, exit code 4.
- **Exit codes** tell the supervisor what to do: 0 means finished or stopped by the user. 2 means config or usage error: don't restart. 3 means numerically unstable: don't restart. 4 means environment keeps failing: restart once after a cool-down. Any other code or a signal means a crash: restart.
- **Fault injection** for tests: `FPS_FAULT=crash@it:40,nan@it:60,export@it:20,env@it:80` makes the trainer raise or inject at those iterations.

**Supervisor.** `fps-supervise <ref | queue>`:

- Runs the trainer as a child process. Its stdout and stderr go to the console and are appended to `train.log`. On a restartable exit it runs `fps-train resume <ref>` after a back-off (10 s, 30 s, 2 min, 5 min). The retry budget is `supervisor.max_restarts_per_hour` (default 6). Every exit and restart is written to `events.jsonl` with the last 50 log lines.
- Ctrl-C: the trainer checkpoints and exits 0, and the supervisor exits.
- **Long runs on Windows.** Document starting it detached so it survives the Claude app and terminal closing: `Start-Process -WindowStyle Minimized pwsh -ArgumentList '-NoExit','-Command','uv run fps-supervise ...'`. Also document stopping sleep for the run: `powercfg /requestsoverride` or the app's keep-awake. The trainer's own `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` call while running is preferred because it needs no settings change. Implement that with `ctypes`.

**Done when:** a 10-minute smoke under `fps-supervise` with all four faults injected ends with a continuous `metrics.jsonl`, the right events, no lost progress beyond one checkpoint interval, and a non-restart on exit codes 2 and 3. Tests cover the exit-code policy and atomic writes.

**Done 2026-12-14** (`383b206`, Codex + Claude review). Supervised smoke with export, crash, env and three NaN bursts: restart from checkpoint, three rollbacks then exit 3 without restart, continuous metrics; bad config exits 2. Not yet exercised live: Ctrl-C forwarding under the supervisor and keep-awake (check in the Phase 6 rehearsal).

---

## Phase 3: Logs and status (Python)

The aim is that Claude can start a run in a Terminal tab or detached, and later answer "how's training going?" from files rather than scrollback (T11).

- **Console format.** Print a banner at start, on resume, on each stage change and at each review (run ref, stage, iteration, elapsed, throughput). Print a compact iteration line every `log.every` iterations (default 1). Every `log.summary_every` iterations (default 25) print a short aligned table: per scenario, episodes, success or gate metric against its threshold with a ✓/✗, reward, and the trend over the last summary. Warnings and events go on their own `!` lines. Keep lines under about 140 characters. No colour codes in `train.log`.
- **`status.json`**, rewritten atomically every iteration: run ref, pid, state (`running/restarting/finished/failed`), stage and stage age, unlocked stages with status (`active/passed/timed_out/regressed`), latest gate metrics against thresholds, the last review table, throughput, elapsed time and budget left, last checkpoint, the last 10 events.
- **`fps-status [ref | --latest] [--events N] [--tail N]`** prints a summary of about 30 lines from `status.json`, `events.jsonl` and the tail of `train.log`. It also warns when the status file is stale (more than 5 minutes old while the state is `running`, meaning the process probably died). This is the command Claude runs when asked for progress.
- Add an "Asking Claude for progress" section to `trainer/README.md`: start with `fps-supervise`, ask Claude, Claude runs `fps-status --latest`.

**Done when:** a smoke run's console, `train.log` and `fps-status` output are readable, and `fps-status` detects a killed process.

**Done 2026-12-14** (`7bf7386`, Codex + Claude review). Live smoke: readable console/train.log, `fps-status --latest` while running, dead pid reported after a hard kill.

---

## Phase 4: Scenarios in arena-env and sim (Rust)

This is the largest phase. It is sim-affecting, so it bumps `SIM_VERSION` and regenerates fixtures once at the end, following the fix-up plan's step 6 procedure. Recommended executor: Claude, not Codex, because of the Rust build plus fixtures plus Python bindings.

**Config.** `env.scenarios`: a list of `{ id, kind, weight, params, reward }`. Each world draws a scenario per episode by weight. A new `VecEnv.set_scenario_weights({id: w})` call takes effect at each world's next reset, so the curriculum can re-weight without rebuilding the env. When `env.scenarios` is absent, the env behaves exactly as today (a full match).

**Scenario kinds.** Each has a time limit and its own end condition. Episodes are short (10–40 s).

| Kind | Map | Second actor | Ends when | Main params |
| --- | --- | --- | --- | --- |
| `move_goal` | open room (new flat generator: size, optional scattered low/high cover) | inactive | goal reached × `goals` (new goal spawns each time) or timeout | room size, goal distance range, goal bearing range (in view / any), cover density |
| `navigate_goal` | generated map, training profile, chosen size band | inactive | goal reached × `goals` or timeout | size weights, goal placement (`visible`, `hidden` behind cover, `far`), min path length |
| `explore` | generated map | inactive | timeout | size weights; uses the explore reward |
| `dummy` | open room or generated map | dummy pawn (existing `PawnKind::Dummy` and `ScriptMode`) | dummy killed × `kills` or timeout | motion `static/strafe/jump/random`, distance and bearing ranges (including behind), dummy health, respawn |
| `bot` | generated map | scripted bot with knob overrides (`passive`: never fires; `weak`: slow turn, high spread) | kill limit or timeout | preset, knobs, map size band |
| `match` | today's full match | opponent pool / league | today's rules | — |

- **"Inactive" second actor.** Keep two actor slots (fix-up D9). In solo scenarios slot 1 is not spawned. The env reports it as having no decisions, so the trainer and league skip it. Check that `learner_slots` and the league handle a missing opponent cleanly.
- **Goal marker (T5).** A tall beacon box (about 0.5 × 3 m, not solid, so it doesn't block movement) marked with a new `object_class::OBJECTIVE` bit in plane B.a, plus the `INTERACTABLE` flag. It's ordinary geometry: occluded by walls, no wallhack. It's tall so it covers pixels at 40 m or more. This keeps the policy contract at `vision [B,10,96,96]`. Plane C's reserved channels are not fed to the network today, so a presence spot there would mean policy contract v3 and break every checkpoint. Record that alternative in DECISIONS. Vision version → v5. Reached = within 1 m horizontally.
- **Stage-only rewards (T3).** Each scenario may override `RewardWeights` and adds two terms: `goal_reached` (per goal), and `goal_approach` (potential-based: the change in **path** distance to the goal, computed from the nav grid or flood fill; privileged information used in the reward only, never observed). In `bot` and `match` scenarios these terms are always zero.
- **Episode info.** Every finished episode reports `scenario`, `success`, `goals_reached`, `time_to_goal`, `dummy_kills`, `time_to_first_hit`, and the existing kills, deaths, accuracy and damage. Every episode also reports behaviour stats used by Phases 5 and 8: distance moved, share of time moving, sprinting, crouching and sliding, jumps, time with an opponent visible, mean engagement distance, shots. Stats are reporting only and don't affect the sim.
- **Recording and viewer.** Episodes record the scenario so the client's episode viewer replays them. The viewer draws the goal beacon and handles the inactive actor. Add one fixture per scenario kind to the parity tests.
- **Tests.** Determinism per scenario. The beacon is visible in plane B from spawn when `visible` and not visible when `hidden`. The beacon doesn't block movement. A goal is reachable on every generated map (path exists). Dummy motion modes. A `passive` bot never fires. `goal_approach` sums to the path-distance difference over an episode.
- **Benchmark.** Measure decisions/s per scenario kind at 96 worlds and record the table in DECISIONS.

**Done when:** all tests and parity are green after the version bump, each scenario kind has been watched in the viewer once (Claude in the browser pane, user spot-check), and the benchmark table is recorded.

**Done 2026-12-14** (Codex, Claude review). `sim-0.7.0`, observation format v5, policy contract 2 unchanged; six new scenario fixtures plus regenerated ones. Green: `cargo test --workspace --release`, `npm run parity` (12 fixtures), `client-v3.mjs`, `tsc`, trainer `check_*.py` on rebuilt bindings. Probed: beacon in channel 7 at spawn in 16/16 worlds when `visible`, 0/16 when `hidden`; the dummy shows in the opponent channels. A 30-iteration training smoke on a six-kind mix logged `by_scenario`. Every kind was replayed in the viewer (ticks match), with the beacon and the strafing dummy seen in the browser pane. Still open: user spot-check in the viewer. Notes for Phase 5: `explore` always reports `success = 1`, and the viewer labels a `weak`/`passive` bot by its base preset (`scripted:classic`).

---

## Phase 5: Curriculum engine (Python)

**Curriculum file.** `trainer/configs/curricula/foundation.toml`, referenced by `[curriculum] file = ...` in a run config. Its sections:

```toml
[curriculum]
name = "foundation"
focus_share = 0.7          # share of episodes for the focus stage; the rest is spread over unlocked stages
review_minutes = 30        # frozen-policy review of every unlocked stage
review_episodes = 64       # per stage, fixed seeds, separate small eval env
regress_boost = 2.0        # weight multiplier for a stage that fails its review
blend_after_unlock = true  # once all stages are unlocked: weights by stage.blend_weight

[[stage]]
id = "move"
scenarios = { move_goal_visible = 1.0 }
gate = { metric = "success", min = 0.85, window = 512 }   # rolling over the last N episodes
min_iters = 30
max_iters = 300
blend_weight = 0.5
# ... more stages; scenarios are defined once under [scenarios.<id>] and reused
```

**Engine.** Add `fps_trainer/curriculum.py`, driven from `Trainer.run`:

- The **focus** stage gets `focus_share` of the scenario weights. Earlier unlocked stages share the rest in proportion to `blend_weight` (T8). Weights are pushed with `set_scenario_weights`.
- A **gate** is checked over a rolling window of the focus stage's own scenario episodes. Pass after `min_iters`: copy the checkpoint to `milestones/<stage>.pt`, log a `stage_passed` event, and move focus to the next stage. Reach `max_iters` without passing: mark `timed_out`, log an event, move focus on, and keep the stage in the mix at `regress_boost` (T7).
- **Review** every `review_minutes`: evaluate the current policy (no gradient, a separate small VecEnv, fixed seeds, temperature 1) on each unlocked stage's gate scenarios and log a table. A previously passed stage that now fails becomes `regressed` and gets `regress_boost` until it passes a later review.
- After the last stage is unlocked, **blend mode**: weights follow `blend_weight`, adjusted by regressions, until the time budget (`run.hours`) or Ctrl-C. `final.pt` is written at the end.
- **CLI control** while running: the trainer polls `<run>/control.json`. `fps-curriculum advance <ref>`, `hold <ref> [stage]` and `release <ref>` write it.
- **Mixed rewards in one batch.** Scenarios have different reward scales and share one value head. Keep a running return standard deviation **per scenario** and normalize advantages per scenario before the PPO update. The critic gets no scenario id; it has to infer the scenario from vision, which it can.
- State (focus, statuses, windows, last review) is saved in the checkpoint, so resume and supervisor restarts continue the curriculum exactly.

**Draft foundation stages.** These thresholds are starting points. The Phase 6 rehearsal calibrates them against a random-policy floor.

| # | Stage | Scenarios (focus) | Stage rewards | Gate |
| --- | --- | --- | --- | --- |
| 1 | `move` | `move_goal`, small room, beacon in view, 5–15 m | goal_reached, goal_approach | success ≥ 0.85 |
| 2 | `move_search` | `move_goal`, beacon at any bearing, light cover | same | success ≥ 0.80 |
| 3 | `navigate` | `navigate_goal` on small/medium generated maps, `hidden` goals; `explore` 30% | same + explore | success ≥ 0.70, median time-to-goal ≤ 25 s |
| 4a | `aim_visible` | `dummy` static, room, on screen (bearing ±35°), 5–15 m, 20 HP (one body hit) | damage_dealt, kill | dummy killed within 6 s ≥ 0.80 |
| 4 | `aim_static` | `dummy` static, room, bearings ±180°, 5–25 m | damage_dealt, kill | dummy killed within 6 s ≥ 0.80 |
| 5 | `track` | `dummy` strafe/jump/random, then in generated maps | same | kills/min against a strafing dummy ≥ target from rehearsal |
| 6 | `engage_passive` | `bot` passive, then weak, on generated maps | kill, damage_dealt (game reward) | find-and-kill within 30 s ≥ 0.70 |
| 7 | `full_game` | `match` against the scripted pool | game reward + approved shaping only (T3) | none (terminal). Report K/D against classic |

**Done when:** an 8-minute smoke with tiny thresholds passes all stages, reaches blend mode, survives a supervisor restart mid-stage with identical curriculum state, and `fps-curriculum hold/advance` work.

**Done 2026-12-14** (Codex, Claude review). 8-minute supervised smoke (`configs/curriculum-smoke.toml`, 32 worlds, about 1,300 decisions/s): an injected review failure at it 2 was logged and the run continued. A crash at it 16 restarted from it 10 with the same stage, ages, windows and return statistics. `fps-curriculum hold` kept `move_search` in focus past its minimum with a full window. `release`, then `advance`, marked it `advanced`. The other five gated stages passed, the run blended from it 69, three reviews ran, and the milestones and `final.pt` were written. Fixed in review: piped Windows stdout crashed on the ✓/✗ gate tables (`fps-train` now prints UTF-8). Open for Phase 6: calibrate the draft gates. In particular, check that `kills_per_minute` counts dummy kills (in the smoke every drill scored zero under a near-random policy).

---

## Phase 6: Queue and the 6-hour foundation run

- **Queue (T12).** `runs/queue.json`: an ordered list of `{ref or config, action new/fork/resume, args, budget (hours or iterations), status}`. `fps-queue add | list | remove | run`. `fps-supervise queue` runs the entries one after another, each under the Phase 2 restart rules. A failed entry is marked and the queue moves on.
- **Day config.** `configs/foundation-day.toml`: `program = "foundation"`, 96 worlds (or whatever Phase 4's benchmark favours), `run.hours = 6`, curriculum `foundation.toml`. Size the stage `max_iters` so stages 1–7 are all unlocked by about 3 hours at the measured throughput, leaving about 3 hours of blending and reviews (T7).
- **Rehearsal.** Claude runs a 20-minute dress rehearsal with fault injection (one crash, one NaN, one export failure), checks `fps-status` throughout, then calibrates the gate thresholds from the random-policy floor and the observed learning curves. Write the calibration into DECISIONS.
- **Handover.** Give the user the exact detached start command and the "ask Claude" workflow. The user starts the real 6-hour run.

**Done when:** the rehearsal ran clean and the user has started the day run.

**Rehearsal done 2026-12-14** (queue and day config by Codex in `f9da03c`; rehearsal and calibration by Claude). It ran 20 minutes through `fps-supervise queue` with an export failure, a crash and a NaN injected. All three were handled, and the queue entry ended `done`. A live Ctrl-C test stopped the run cleanly with exit 0 and no restart. Stage budgets were rescaled to the measured throughput (420/340 iterations). Gates were kept after checking them against the random floor and the early learning curves (see DECISIONS, Phase 6). Reviews now run on 32 worlds. Still open: the user starts the day run, and the keep-awake check needs an elevated `powercfg /requests`.

---

## Phase 7: Self-play fork (Python)

- `configs/selfplay.toml`, started with `fps-train fork foundation/found-a@final configs/selfplay.toml --name sp-1 --anchor foundation/found-a@final`. Only the `match` scenario, game reward plus approved shaping (T3).
- **League extension (T13).** `[[league.sources]]` entries with a weight each:
  - `self`: this run's snapshots with today's recent, top and weakness sampling.
  - `checkpoints`: a list of references (other runs, milestones, BC models), frozen and given Elo, loaded lazily. A missing or unloadable reference is skipped with an event, not a crash.
  - `scripted`: presets with knobs and jitter, as `[[opponents]]` today.
- Elo stays in `league/elo.json`. External checkpoints get stable ids from their model ids (Phase 1) so ratings are comparable between runs.
- A league with many frozen policies must not blow up GPU memory. Cap loaded frozen nets with `league.max_loaded` and evict least-recently-used ones.
- The anchor KL to the base model is optional and uses the existing `[anchor]` fade.

**Done when:** a smoke self-play fork from a Phase 5 smoke milestone runs with all three source types, Elo moves, and an unloadable reference is skipped cleanly.

---

## Phase 8: Training-style experiments and comparison (Python)

- **Reward profiles.** `configs/profiles/rewards.toml` holds named sets of game-outcome weights: `fragger` (kill, damage), `survivor` (death penalty, alive), `duelist` (win, damage taken), and so on. They vary only existing game-outcome weights; new shaping terms are excluded (shaping rule). A run selects one with `reward_profile = "survivor"`.
- **Experiment files.** `configs/experiments/<name>.toml` contain a `base` reference, a shared budget and `[[variant]]` entries, each a name plus `--set` overrides: reward profile, opponent diet (league sources and weights), PPO hyperparameters. `fps-experiment queue <file>` adds one fork per variant to the queue, named `exp/<name>/<variant>`.
- **Comparison (T15).** Extend `eval.py` into `fps-eval round-robin <refs...> [--scripted all] [--matches N] --out <dir>`. It plays mirrored, seeded matches between every pair and records Bradley–Terry/Elo with uncertainty, a matchup win-rate table, and per-model behaviour stats from Phase 4's episode info (movement mix, engagement distance, time visible, accuracy, shots per kill). Output is `results.md`, `results.json` and two viewer episodes per pair. `fps-experiment report <name>` runs it over the latest checkpoint of every variant plus the base.
- The README gets an "Experiment workflow" section.

**Done when:** a two-variant smoke experiment queues, trains, and produces a round-robin report with behaviour stats.

---

## Later (not in this plan)

- **Human imitation.** BC from human recordings exists (`fps-bc`). Later work makes BC checkpoints first-class fork bases (already possible as `.pt` references after Phase 1) and adds an imitation stage or anchor to the curriculum.
- Variable network size: needs a policy-contract change. Deliberately excluded (T14).

## Executor notes

- One phase at a time, in order. Phases 1–3 are independent of the sim and can be done right after Phase 0. Phase 4 must land before 5.
- Good Codex candidates: **2, 3, 8** (pure Python, clearly specified). Codex can't run `uv` or the venv Python in its sandbox (see memory: Codex delegation), so Claude reruns the Python checks and reviews the diff before committing.
- Claude only: **0** (fixtures, browser checks), **4** (Rust plus version bump plus viewer), **6** (rehearsal and calibration with the user).
- Lessons from v3: run the tests of every crate that depends on what you change (`cargo test --workspace --release`, `npm run parity`, `tests/check_league.py`), not just your own; Codex can't commit in linked worktrees or run `uv`, so Claude commits and reruns Python checks; `cargo fmt -p <crate>` rather than `--all` to keep diffs focused.
- Every phase: keep the minimal-shaping rule (T3), keep the bot's perception human-plausible (no observed privileged information; privileged information only inside rewards), and stop and ask the user if a decision here turns out to be wrong in practice.
