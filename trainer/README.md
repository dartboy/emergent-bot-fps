# Trainer

The headless training program (docs/archive/bot-plan.md, "The training program").
It drives the Rust environment `crates/arena-env` through its Python package
`arena_env` and trains the bot's network with recurrent PPO on the GPU.
The contract is in `rebuild.md`, "Training environment".

## Setup

```powershell
uv sync --system-certs
```

This creates `.venv` (Python 3.12), builds `arena_env` in release mode, and
installs CUDA PyTorch (the CUDA 13.0 build, for the RTX 5080), ONNX and
ONNX Runtime. `--system-certs` makes uv use the Windows certificate store
(needed on this PC). uv rebuilds `arena_env` whenever the Rust sources change.

## Train

Run from `trainer/`. This smoke example makes two branches from different
checkpoints. Stop the second branch with Ctrl-C before resuming it.

```powershell
uv run fps-train new configs/smoke.toml --name base
uv run fps-train fork misc/base@it6 configs/smoke.toml --name early --set env.worlds=8 ppo.lr=0.0001
uv run fps-train fork misc/base@it12 configs/smoke.toml --name late --keep optimizer,counters --set run.iterations=0
uv run fps-train resume misc/late
uv run fps-runs list
uv run fps-runs tree
uv run fps-runs show misc/early
```

Training stops at the first of `run.iterations`, `run.hours` or Ctrl-C.
Both limits default to zero (unlimited). Fractional hours are allowed.
The trainer finishes the current iteration and checkpoints on clean exit.
Resume uses the saved config and latest checkpoint. Elapsed time carries
over from the last status update, excluding downtime and restart delays.
A fork gets a fresh time budget even with `--keep counters`.
Choose a new name for each fork. `--name` overrides `run.name`. Without
either, the first free `<config-stem>-<n>` is used, starting at 1.
Names are unique within `run.program` (`foundation`, `selfplay`, `exp`,
`bc` or the default `misc`). Use letters, digits, hyphens, underscores
and interior dots. Override settings with one or more `--set` groups.
Values use TOML syntax, including quotes for strings, e.g.
`--set 'run.program="exp"' run.export=false`.

### References and forks

Use `misc/base` for latest, `misc/base@it6` for iteration 6, or
`foundation/found-a@navigate` for an existing `milestones/navigate.pt`.
Fork, anchor, evaluation and export also accept a trusted local `.pt`
path. Old flat folders such as `runs/fragger-20261213-225720` work with
show and fork in place. Only load trusted checkpoints because training
loads full Python objects.

A fork loads weights and uses the destination config. RNG streams restart
from the destination seed and starting iteration. Add `--anchor <ref>`
to use a frozen KL target. Keep that file available for hash checks on
resume. Combine any of these with commas after `--keep`.

| Part | State carried into the fork |
| --- | --- |
| `optimizer` | Adam state with the new config's learning rate |
| `counters` | Iteration, decisions, episodes and world steps, including fade progress. The iteration target is global. |
| `league` | Ratings, games, assignment counter and local copies of the checkpoint's snapshots. Missing snapshot files cause an error. |

Weights-only forks use the existing critic warm-up. Set
`ppo.critic_warmup_iters=0` to skip it. Both fork and resume restart
worlds and GRU histories. The old `python -m fps_trainer.train <config>`
syntax with `--init`, `--anchor`, `--worlds`, `--iterations` or standalone
`--resume <folder>` prints a deprecation note for one release.
Use `fork --keep` in place of `--promote`.

Every `log.every` iterations (default 1), the trainer prints learner
decisions in millions, decisions per second, rollout and update times,
policy and value losses, approximate KL and any completed episodes.
Every `log.summary_every` iterations (default 25), a match table shows
episode count and mean reward, kills, deaths and accuracy. Change is
the difference in mean reward from the previous interval. A dash means
no data. Summary windows restart on resume. Set either cadence to zero
to disable that output. Metrics and status still update every iteration.

The index `runs/registry.jsonl` stores one row per run with its parent,
fork point, config path, status and UTC times. Each ignored run folder
`runs/<program>/<run>/` holds the following files.

| Path | Contents |
| --- | --- |
| `run.json` | Resolved config, parent checkpoint and milestone, dotted config diff, environment spec, seed and trainer commit |
| `metrics.jsonl` | One JSON line per iteration, with per-opponent kills and deaths |
| `checkpoints/` | `it<N>.pt` and `latest.pt` |
| `export/<model_id>/` | ONNX file and manifest, e.g. `export/misc/base@it6/base@it6.onnx` and its sibling `manifest.json` |
| `episodes/` | Sample episodes for the game's episode viewer |
| `events.jsonl` | UTC time, iteration, kind and details for faults, recovery and supervisor actions |
| `train.log` | Console output and warnings, appended by the trainer or its supervisor |
| `status.json` | Atomic snapshot of run, PID, state, iteration, throughput, elapsed time, remaining budgets, last checkpoint and ten recent events. Stage, gates and review are empty until curriculum training. |

## Curriculum

Start the 32-world smoke from `trainer/`. It runs for about 8 minutes.
The six gates accept zero success after 16 eligible episodes and 10
iterations per stage. Look for six `stage_passed` events, then
`stage=full_game` and `blend=true` in `status.json`. The smoke tests
progression only. Use the foundation gates to measure skill.

```powershell
uv run fps-supervise new configs/curriculum-smoke.toml --name rehearsal
uv run fps-status foundation/rehearsal
```

For a restart rehearsal, set `$env:FPS_FAULT = 'crash@it:16'` before
launching and clear it afterwards. Compare the restored stage, age,
windows and hold with the last checkpoint. `review@it:2` triggers a
guarded review failure even before the first scheduled review.

### Definitions and gates

In a run config next to `configs/curriculum-smoke.toml`, use

```toml
[curriculum]
file = "curricula/foundation.toml"
```

The path is relative to the run config. Omit `env.scenarios`. The trainer
builds the union of referenced scenarios, including zero weights for
locked drills, and saves the resolved plan. Resume reads the checkpoint
even if the source TOML changes. The run config supplies the match pool,
game rewards and shaping schedule. Use a scripted pool with classic for
foundation. `metrics.jsonl` records classic match kills, deaths and K/D
(null with zero deaths) when those matches finish.

See [foundation.toml](configs/curricula/foundation.toml) for the seven
stages. Each `[scenarios.<id>]` holds `kind` and optional `params` and
`reward` as in Scenario mixes. Only drills may override rewards. A
`match` inherits the run's game reward and the scheduled explore and
no-target-shot terms. Self-play runs allow matches only.

Each ordered `[[stage]]` has a unique `id`, positive relative weights in
`scenarios`, and a positive `blend_weight` (default 1). End with one
ungated stage. Earlier stages need `max_iters`, optional `min_iters`
(default 0), and a gate such as

```toml
gate = { window = 512, metric = "success", min = 0.85 }
```

For a conjunction use a table under the stage.

```toml
[stage.gate]
window = 512
scenarios = ["hidden"]
conditions = [
  { metric = "success", min = 0.70 },
  { metric = "time_to_goal", aggregation = "median", max = 25 },
]
```

Each condition takes one inclusive `min` or `max`. Aggregations are
`mean` (default), `median` and `rate` (fraction of nonzero values).
See `METRICS` in [curriculum.py](fps_trainer/curriculum.py). Times are in
seconds. `kills_per_minute` is computed per episode before aggregation.
The gate counts the last `window` eligible slot 0 completions while in
focus, including episodes that started under an earlier mix. The default
subset excludes exploration, which always succeeds. Nulls count toward
window length and drop out of each calculation. An empty measurement
fails. All conditions must pass with a full window. The summary table
uses each scenario's latest logging interval. Check `status.json` for
the rolling focus metrics and the most recent review table.

At or after `min_iters`, passing saves `milestones/<stage>.pt` and
unlocks the next stage. Passing wins a tie at `max_iters`. Otherwise
the stage becomes `timed_out` at that limit and advancement continues.
The model ID names the stage that trained the update, for example
`foundation/rehearsal@move.it10`. The checkpoint also contains the
next focus. Clean exit or Ctrl-C writes `milestones/final.pt`.

### Mixing and review

In the plan's `[curriculum]`, `focus_share` defaults to 0.7. The first
stage starts with the whole mix. Later, all other unlocked stages split
the remainder by `blend_weight`. Each stage divides its share by its
own scenario weights. Shared IDs add together. New weights take effect
at each world's next reset. Unlocking the last stage starts blend mode
immediately (`blend_after_unlock = true`). All unlocked stages then
share by weight until the run stops.

Every `review_minutes` (30 by default), frozen inference at learner
temperature 1 evaluates `review_episodes` (64) per unlocked gated stage
on its gate subset. That sample replaces the training window for the
review only. Each stage reuses a small, separately seeded environment.
Its episode stream advances between reviews and restarts on process
restart. Partial episodes from previous reviews are excluded. A passed
stage that fails becomes `regressed` until a passing review. Both
`timed_out` and `regressed` multiply the blend weight by `regress_boost`
(default 2). Timeouts keep their boost.

### Live controls

Run one command at a time in a second terminal.

```powershell
uv run fps-curriculum hold foundation/rehearsal
uv run fps-curriculum release foundation/rehearsal
uv run fps-curriculum advance foundation/rehearsal
uv run fps-curriculum hold foundation/rehearsal move
```

The command atomically replaces `control.json`. Wait for its UUID in
`status.json` (`last_control`) or the control event before sending
another. The trainer checks after each iteration and checkpoints the
result. Hold keeps accumulating focus iterations and samples while
suspending automatic transitions. A named hold temporarily focuses an
unlocked stage, including during blend. Locked targets are rejected.
Release returns to the furthest unlocked stage or blend. Advance clears
a hold and marks the current frontier `advanced` without a milestone.
From an earlier held stage it simply returns to the frontier.

All forks start fresh curriculum state and return statistics, including
with `--keep counters`. Resume restores both. With explicit scenarios,
PPO divides each valid advantage by that scenario's running population
standard deviation of returns before global centering and scaling.
The critic still learns raw returns. Ordinary runs keep the original
global normalization.

Run `python tests/check_curriculum.py` for the standard-library checks.

## Asking Claude for progress

From `trainer/`, start a supervised run with a fresh name.

```powershell
uv run fps-supervise new configs/pool.toml --name day --set run.hours=6 run.iterations=0
```

Ask Claude “How’s training going?” Claude runs `uv run fps-status --latest`
from `trainer/` to read the most recently updated registered run. Omit
`--latest` for the same default or name a run explicitly.

```powershell
uv run fps-status misc/day --events 5 --tail 15
```

Those counts are the defaults. Zero hides the corresponding section.
For a running trainer, a missing PID triggers an immediate warning.
An update older than five minutes also triggers a warning, even if
the PID is still alive. Check for a long rollout or export before
assuming the trainer has died. During backoff the state is `restarting`.
Clean exits including Ctrl-C show `finished`. Other exits show `failed`
unless the supervisor schedules another attempt.

Run `python tests/check_status.py` for the standard-library status checks.

## Unattended training

Run one trainer at a time from `trainer/`. Use the same options as
`fps-train` for a new run or fork. Give just the run reference to resume.

```powershell
uv run fps-supervise new configs/smoke.toml --name supervised --set run.iterations=100
uv run fps-supervise fork misc/supervised configs/pool.toml --name longer
uv run fps-supervise misc/longer
```

To keep a run going when the original terminal or Claude app closes,
launch a separate minimized PowerShell window on Windows.

```powershell
Start-Process -WindowStyle Minimized pwsh -ArgumentList '-NoExit','-Command','uv run fps-supervise new configs/pool.toml --name overnight --set run.iterations=0'
```

Restore that window and press Ctrl-C to stop. The supervisor waits for
the trainer to finish the iteration and checkpoint. During training,
Windows gets a thread execution request (`ES_CONTINUOUS | ES_SYSTEM_REQUIRED`)
to prevent idle sleep. It clears on exit and leaves power settings unchanged.

| Child exit | Supervisor action |
| --- | --- |
| 0 | Finished or stopped by user. Stop. |
| 2 | Bad configuration or usage. Stop and correct the command. |
| 3 | Non-finite initial weights or third numerical rollback within an hour. Stop. |
| 4 | Environment rebuild budget exhausted. Retry once per supervision session after at least two minutes. |
| Other code or signal | Resume from `latest.pt` after 10, 30, 120, then 300 seconds for subsequent retries. |

All retries share `supervisor.max_restarts_per_hour` (6). Exit and restart
events include the last 50 log lines. If setup fails before the first
checkpoint exists, there is nothing to resume.

New and forked runs save a recovery checkpoint before the first rollout.
After that, save every `run.checkpoint_every` iterations (50) or after
`run.checkpoint_minutes` (10), whichever comes first at an iteration
boundary. Zero disables that trigger. Keep the newest `run.keep_checkpoints`
(10), multiples of `run.keep_every` (500, zero disables), registered fork
points and all milestones. Resume trims metrics beyond the checkpoint
before replaying lost iterations. The log and event history stay intact.

More than `ppo.max_bad_updates` (3) skipped minibatches in 20 iterations
or non-finite weights restore the last checkpoint's weights, Adam and RNG.
The next `ppo.rollback_cooldown` (50) iterations use half the scheduled
learning rate. Environment failures rebuild worlds and clear recurrent
state up to `run.env_retries` (5) times per hour. A fourth consecutive
failure disables the affected side job for the run.

### Fault injection

Use a fresh run name for each rehearsal. This example injects an export
failure even between checkpoints, an unhandled crash, a single non-finite
loss and a failed environment step. Each fault is recorded before it fires
so replaying an iteration after restart skips that fault.

```powershell
$env:FPS_FAULT = 'crash@it:40,nan@it:60,export@it:20,env@it:80'
try {
    uv run fps-supervise new configs/smoke.toml --name recovery --set run.iterations=100 run.checkpoint_every=15
} finally {
    Remove-Item Env:FPS_FAULT
}
```

Run `python tests/check_robust.py` for the standard-library recovery checks.

## Queue

From `trainer/`, add jobs in execution order. References resolve when
the job starts, so a fork can use an earlier job's checkpoint.

```powershell
uv run fps-queue add new configs/smoke.toml --name first --iterations 50
uv run fps-queue add resume misc/first --iterations 100
uv run fps-queue add fork misc/first configs/pool.toml --name second --keep optimizer --anchor misc/first --set env.worlds=96 --hours 1
uv run fps-queue list
uv run fps-queue run
```

`fps-supervise queue` runs the same queue. Only one runner can hold
`runs/queue.lock`. You can add jobs during a run or use
`uv run fps-queue remove <id>` on any non-running row. Removing a row
leaves its files intact. The runner exits when no pending jobs remain.

Choose either `--hours` or `--iterations` for a positive **total** limit.
Each clears the other limit, overriding config and `--set` values.
Without either flag the trainer uses its usual limits. Resume accepts
only `run.hours` and `run.iterations` through `--set`. The example
resumes from iteration 50 and stops at 100.

Each job gets the supervisor retry policy above. Check `runs/queue.json`
for times, exit codes, failure reasons and folders. Failed jobs stay
listed and the next job starts. Ctrl-C waits for a checkpoint and stops
the queue. The interrupted job returns to pending with its folder.
Run the queue again to resume it before the untouched jobs. After a
runner crash, a new runner can take the lock once the old trainer exits.

## Foundation day run

After rehearsal and gate calibration, start from `trainer/` in PowerShell.
Check the list for earlier pending work and use a fresh run name.

```powershell
uv run fps-queue list
uv run fps-queue add new configs/foundation-day.toml --name found-a
Start-Process -WindowStyle Minimized pwsh -ArgumentList '-NoExit','-Command','uv run fps-supervise queue'
```

Restore that PowerShell window and press Ctrl-C once to stop cleanly.
Wait for the entry to return to pending. Repeat just the `Start-Process`
line to continue. Ask Claude “How’s training going?” Claude runs
`uv run fps-status --latest` from `trainer/` to report the active stage,
gates, throughput, remaining budget and recent events.

The 96-world run budgets six hours, aiming to unlock full play by
hour three and blend for the rest. It keeps checkpoints and milestones
with recording off and an ONNX export per checkpoint. For a shorter rehearsal,
`--set curriculum.iteration_scale=0.05` scales only the iteration limits.
The default is 1.0. Use a finite positive factor. The trainer rounds
limits to whole iterations and keeps maxima at least one. Gate windows,
thresholds, review cadence and the run budget stay unchanged. Resume
uses the scaled plan saved in the checkpoint.

## Config

A TOML file merged over the defaults in `fps_trainer/config.py`:
`[run]`, `[log]`, `[supervisor]`, `[ppo]`, `[record]`, `[env]` (passed to arena-env: worlds, match
length, actors, map, tuning, jitter, reward weights, scenarios) and `[[opponents]]`
(the pool the non-learning actor draws from after each match). Unknown keys
are refused.

### Scenario mixes

Leaving `env.scenarios` out runs normal matches. To mix drills and matches, add
these arrays of tables to a run TOML. The first actor must be the external
learner. The second keeps its usual match policy.

```toml
[[env.scenarios]]
id = "move_visible"
kind = "move_goal"
weight = 4
params = { seconds = 15, room_size = 36, goals = 2, distance = [5, 15], bearing = [-35, 35], placement = "visible" }
reward = { goal_reached = 1.0, goal_approach = 0.02 }

[[env.scenarios]]
id = "around_cover"
kind = "navigate_goal"
weight = 2
params = { seconds = 30, size_weights = [1, 1, 0], placement = "hidden", min_path = 8 }
reward = { goal_reached = 1.0, goal_approach = 0.02, explore = 0.002 }

[[env.scenarios]]
id = "survey"
kind = "explore"
weight = 1
params = { seconds = 20 }
reward = { explore = 0.01 }

[[env.scenarios]]
id = "track"
kind = "dummy"
weight = 1
params = { seconds = 20, room_size = 56, motion = "strafe", health = 80, respawn = 1, kills = 3, distance = [5, 25], bearing = [-180, 180] }
reward = { damage_dealt = 0.01, kill = 1.0 }

[[env.scenarios]]
id = "engage"
kind = "bot"
weight = 1
params = { seconds = 30, preset = "weak", kills = 1, knobs = { aim_noise_deg = 8.0 } }

[[env.scenarios]]
id = "game"
kind = "match"
weight = 0
```

Each world draws independently at episode start. IDs must be unique. Weights
default to 1, must be finite and nonnegative, and need a positive total.
`env.set_scenario_weights({"survey": 1, "game": 3})` replaces the mix at
each world's next auto-reset. Omitted IDs get zero. Episode zero is already
drawn during construction. `env.active_scenarios()` gives the current IDs in
world order. `take_episodes()` gives the completed IDs, including when the
same step starts a different scenario.

| Kind | Parameters and termination |
| --- | --- |
| `move_goal` | Square room, `room_size` 8–100 m (default 40), `cover_density` 0–1 (default 0). Spawn at the centre. Reach `goals` beacons within 1 m horizontally. |
| `navigate_goal` | Generated training map. Same goal count. `min_path` in metres. `placement` can be `any` (default), `visible` in the sensor, `hidden` behind geometry or `far` at maximum eligible path distance. |
| `explore` | Generated training map. Runs until timeout. Set `reward.explore` to pay for new cells. |
| `dummy` | `map` is `room` (default) or `generated`. Motion is `static` (default), `strafe`, `jump` (jumping strafe) or `random`. Health defaults to 100 (1–1000), respawn delay to 1 s (0–10, subject to sim minimum). Respawns at its starting point. End at `kills`. |
| `bot` | Generated training map. Either actor reaching `kills` ends play. Choose any scripted `preset` (default `classic`), `passive` or `weak`. Numeric `knobs` override defaults. Passive always suppresses fire. |
| `match` | Uses the normal map, opponent pool, assignments, `env.match_seconds` and `env.kill_limit`. Only matches count for league ratings. |

Drills time out at `params.seconds` (default 30). Counts default to 1.
Generated drills inherit map size weights unless `params.size_weights`
overrides them in small, medium, large order. A fixed map seed bypasses band
sampling. Room goals and dummies accept `distance` in metres (lower bound
above 1) and `bearing` in degrees relative to the learner, positive right.
Default placement considers all bearings and distances from 2 m. A target
must be on reachable standing floor. Check `placement_miss` for constraints
that did not fit, especially narrow ranges or dense cover.

Scenario rewards patch the run weights by key. Explicit entries take
precedence over live shaping schedules. Full play inherits the
normal fades and disallows scenario overrides. Only goal drills pay `goal_reached`
per beacon and `goal_approach` per metre of signed path progress. Both
default to zero. No task state, path information or scenario ID goes into
the policy.

The two rollout slots stay fixed. Solo drills have only one pawn. Slot 1
has no decisions in solo and dummy drills. Check `valid` before inference.
Finished episodes report `scenario`, `scenario_kind`, `success`,
`goals_reached`, `dummy_kills`, `time_to_goal` and `time_to_first_hit`.
Times are seconds to the first event or null. Success means reaching the
target count, completing exploration or winning the match. Each actor has
combat stats, `distance_moved`, `moving_share`, `sprinting_share`,
`crouching_share`, `sliding_share`, `jumps`, `visible_seconds` and
`mean_engagement_distance`. See `by_scenario` in `metrics.jsonl` for
numeric means over completed learner episodes. Missing event times are
excluded. Recordings open in the client viewer like regular matches.

Benchmark from the repository root with
`cargo run --release -p arena-env --example scenarios`.

## Arena v3 workflow

Run these commands in `trainer/` after integration. Keep the original
recordings and their matching source revision. Collect roughly 2–4 hours
of human games across the six presets and both map profiles. Substitute
your recordings directory, checkpoint paths and run names.

```powershell
uv run fps-extract ../recordings data/human
uv run fps-bc --data data/human --out runs/bc-human
```

Extraction verifies human replays and drops invalid or inactive spans. Vision is stored as zstd-compressed 64-row chunks (`<id>-vision.zst` plus `<id>-vision-index.npy`, `vision_codec` in the manifest), about 0.32 GB per hour of play instead of 8 GB; loading streams chunks and never reads a whole shard.
Keep whole matches together when splitting validation data. BC trains
the policy with 16 burn-in decisions and 64 decisions of truncated BPTT
per chunk. Half the training chunks are mirrored on average. Look labels
average the held turn across three ticks before soft binning. Observed
movement approximates the original sample after the unit-disk clamp.
Button aggregation loses some short edges. Assist is excluded from labels.
Check held-out NLL, look accuracy, fire precision/recall and move cosine.
A single-file smoke test has no held-out score. Play against the BC export
before starting PPO. The value head learns during PPO.

```powershell
uv run python -m fps_trainer.eval --matches 20 --out runs/calibration
uv run fps-train fork runs/bc-human/bc.pt configs/pool.toml --anchor runs/bc-human/bc.pt
uv run fps-train fork misc/pool configs/league.toml --keep optimizer,counters,league --anchor runs/bc-human/bc.pt
uv run fps-train resume misc/league
uv run python -m fps_trainer.eval misc/pool misc/league --matches 10 --out runs/comparison
```

After calibration, set `calibration = "runs/calibration/results.json"` under
`[league]` in both configs (add the section in pool.toml). Without that
file all scripted ratings are provisional at 1000. Evaluation accepts
`--presets classic tagger` to restrict opponents. Use an even match count
and a new output folder. Each pair gets mirrored side swaps, two viewer
episodes, and entries in `results.md` and `results.json`. Keep evaluation
seeds and held-out models separate from training.

The v3 configs start 32 worlds with 5-kill or 60-second matches. Adjust
`env.map.size_weights` for the 20–35, 36–51 and 52–80 m bands. Opponent
entries accept weight, temperature, jitter and a flat `knobs` table.
Episode zero uses configured actors. Each later match uses a queued draw.
Increase worlds toward 96 only if memory and measured throughput allow.

During critic warm-up (default 5 iterations) only the value head trains.
The policy and trunk stay frozen, the fades pause and the iteration line
shows `[critic warm-up]`. Global world steps drive both fades, with zero
duration meaning permanent.

Inspect `metrics.jsonl` for base and shaping returns, visible seconds,
episode duration, learner Elo, weights and aggregate and per-world
simulation rates including updates. League runs store local snapshots
and `league/elo.json`. The default is a 50% chance of a frozen opponent
when available, with at most four distinct active or queued snapshots.
Run `python tests/check_runs.py` for run checks and `uv run python -m tests.check_league` for the fake environment checks.

## Watching

Sample episodes are saved every `record.every` iterations and at each
checkpoint. Each is a whole match recorded with every actor's applied inputs.
Open one in the game: pause menu → Watch episode…, or drop the file on the
page (`docs/archive/browser.md`, "Watching episodes"). `cargo run --release -p replay
-- verify <file>` checks one natively.

## Playing against a model

Each checkpoint exports `export/<model_id>/` with the ONNX file and its
manifest. In the game: Settings → Opponent → Bot · trained model (ONNX) →
Load model…, and pick both files (`docs/archive/browser.md`, "Playing against a
trained model").

## Other tools

```powershell
uv run --system-certs python -m fps_trainer.export misc/base@it6
uv run --system-certs python scripts/check_sampling.py
uv run --system-certs python scripts/smoke_env.py --worlds 96 --steps 200
```

- `fps_trainer.export`: re-exports a checkpoint to ONNX with its manifest.
- `check_sampling.py`: checks the trainer's action scoring against what Rust
  samples.
- `smoke_env.py`: environment throughput.
