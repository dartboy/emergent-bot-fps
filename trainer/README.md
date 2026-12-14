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

```powershell
uv run --system-certs python -m fps_trainer.train configs/fragger.toml
```

Training runs until Ctrl-C (or `run.iterations`), checkpointing on the way
out. Useful flags: `--iterations N`, `--worlds N`, `--name NAME`, and
`--resume runs/<run>` to continue from that run's latest checkpoint.
`configs/smoke.toml` exercises everything in about a minute.

Each iteration prints one line: total learner decisions, throughput, rollout
and update time, PPO losses, entropy, approximate KL, clip fraction and
explained variance, then the matches that finished in that iteration (mean
reward, kills, deaths and accuracy of the learner).

A run folder `runs/<name>-<time>/` (ignored by git) holds:

| Path | Contents |
| --- | --- |
| `run.json` | Resolved config, environment spec (sim and contract versions), env seed, trainer commit |
| `metrics.jsonl` | One JSON line per iteration, with per-opponent kills and deaths |
| `checkpoints/` | `it<N>.pt` and `latest.pt` |
| `export/<model_id>/` | `<model_id>.onnx` and `manifest.json`, per checkpoint |
| `episodes/` | Sample episodes for the game's episode viewer |

## Config

A TOML file merged over the defaults in `fps_trainer/config.py`:
`[run]`, `[ppo]`, `[record]`, `[env]` (passed to arena-env: worlds, match
length, actors, map, tuning, jitter, reward weights) and `[[opponents]]`
(the pool the non-learning actor draws from after each match). Unknown keys
are refused.

## Arena v3 workflow

Run these commands in `trainer/` after integration. Keep the original
recordings and their matching source revision. Collect roughly 2–4 hours
of human games across the six presets and both map profiles. Substitute
your recordings directory, checkpoint paths and timestamped run names.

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
uv run python -m fps_trainer.train configs/pool.toml --init runs/bc-human/bc.pt --anchor runs/bc-human/bc.pt
uv run python -m fps_trainer.train configs/league.toml --promote runs/pool-TIMESTAMP
uv run python -m fps_trainer.train --resume runs/league-TIMESTAMP
uv run python -m fps_trainer.eval runs/pool-TIMESTAMP/checkpoints/latest.pt runs/league-TIMESTAMP/checkpoints/latest.pt --matches 10 --out runs/comparison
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

`--init` starts fresh optimizer state and a critic warm-up: for `ppo.critic_warmup_iters` iterations (default 5) only the value head trains, the policy and trunk stay frozen, the fades don't advance, and the iteration line shows `[critic warm-up]`. Keep the file used for `--anchor`
unchanged at its original path for hash verification. Global world steps
drive both fades, with zero duration meaning permanent. Promotion inherits
optimizer, counters, RNG and anchor. Keep the same shaping and anchor
schedules. `--iterations` is a global target including parent iterations.
`--resume` accepts only the run directory and reuses the saved config.
Both operations restart worlds and GRU histories.

Inspect `metrics.jsonl` for base and shaping returns, visible seconds,
episode duration, learner Elo, weights and aggregate and per-world
simulation rates including updates. League runs store local snapshots
and `league/elo.json`. The default is a 50% chance of a frozen opponent
when available, with at most four distinct active or queued snapshots.
Run `uv run python -m tests.check_league` for the fake environment checks.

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
uv run --system-certs python -m fps_trainer.export runs/<run>/checkpoints/latest.pt
uv run --system-certs python scripts/check_sampling.py
uv run --system-certs python scripts/smoke_env.py --worlds 96 --steps 200
```

- `fps_trainer.export`: re-exports a checkpoint to ONNX with its manifest.
- `check_sampling.py`: checks the trainer's action scoring against what Rust
  samples.
- `smoke_env.py`: environment throughput.
