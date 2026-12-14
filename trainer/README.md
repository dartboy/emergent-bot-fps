# Trainer

The headless training program (docs/bot-plan.md, "The training program").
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

## Watching

Sample episodes are saved every `record.every` iterations and at each
checkpoint. Each is a whole match recorded with every actor's applied inputs.
Open one in the game: pause menu → Watch episode…, or drop the file on the
page (`docs/browser.md`, "Watching episodes"). `cargo run --release -p replay
-- verify <file>` checks one natively.

## Playing against a model

Each checkpoint exports `export/<model_id>/` with the ONNX file and its
manifest. In the game: Settings → Opponent → Bot · trained model (ONNX) →
Load model…, and pick both files (`docs/browser.md`, "Playing against a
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
