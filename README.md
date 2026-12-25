# emergentfpsBot

A browser FPS and an offline bot trainer share one Rust simulation. You can practice in a playground, play a 1v1 on a generated map, record a match, and replay it. Opponents include a strafing dummy, six scripted bots, a random bot and neural networks imported from the trainer.

## Start here

Snapshot from 18 December 2026 on `v3/base`, game and trainer revision `30314f5`. **Trainer v4 has completed Phase 6.** For Phase 7, use `foundation/found-b@final` on the training machine. The earlier `found-a` run stopped partway through and has no final checkpoint.

| Task | Start with | Follow through to |
| --- | --- | --- |
| Change movement, combat or maps | [World step](crates/sim/src/world.rs) | `crates/sim/src/` contains `pawn.rs`, `collide.rs`, `traversal.rs`, `weapon.rs`, `mapgen.rs` and `tuning.rs` |
| Change controls, menus or drawing | [Game loop](client/src/main.ts) in `startRound`, `tick` and `frame` | `client/src/` contains `input.ts`, `settings.ts`, `menus.ts`, `renderer.ts` (WebGL 2) and `hud.ts` |
| Debug a bot decision | [Bot runtime](crates/sim/src/bot/runtime.rs) and [sensor](crates/sim/src/vision.rs) | `bot/features.rs` builds inputs, `brain.rs` drives scripted bots, `action.rs` samples controls |
| Load a trained bot | [Browser bindings](crates/browser/src/lib.rs) and [TypeScript bridge](client/src/sim.ts) | [Model loader](client/src/model.ts) validates the manifest and runs ONNX Runtime Web in a WASM worker |
| Investigate a recording | [Capture](client/src/recordings.ts) and [viewer](client/src/viewer.ts) | [Native replay CLI](crates/replay/src/main.rs) verifies hashes and extracts human demonstrations |
| Change rewards, scenarios or training | [Rust environment](crates/arena-env/src/arena.rs) and [trainer](trainer/fps_trainer/train.py) | [Curriculum](trainer/fps_trainer/curriculum.py), [league](trainer/fps_trainer/league.py) and [configs](trainer/configs/) |

## Run the game

Use Rust with the `wasm32-unknown-unknown` target, the `wasm-bindgen` CLI matching [Cargo.lock](Cargo.lock) (0.2.130 here), and Node with npm (tested with Node 26). The client builds the Rust bindings before starting Vite. Restart it after Rust edits.

```powershell
# From the repository root
Set-Location client
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173). Choose **Procedural** for a duel. Under **Settings → Opponent**, choose the trained model option and **Load model**. Select both the ONNX file and `manifest.json` from the same export folder. The default scripted opponent works without any training files. Drop a recording onto the page to watch it.

## What must stay in sync

- **Simulation and replay.** Rust advances the world at 60 ticks per second on desktop and in WebAssembly. A replay stores the applied controls, so it can reproduce a match without the model. Keep the original recordings with their simulation revision. If rules change, review `SIM_VERSION` in [lib.rs](crates/sim/src/lib.rs) and regenerate affected [parity fixtures](fixtures/parity/) with the native CLI. Current versions are `sim-0.7.0` and `gen_v3`.
- **Bot inputs and outputs.** Every third tick (20 Hz), the model receives 10 planes of 96 × 96 vision, 52 state values and 256 memory values. It returns 52 action scores and updated memory. Rust turns the scores into controls. Check [Rust constants](crates/sim/src/bot/mod.rs), [PyTorch model](trainer/fps_trainer/model.py), [exporter](trainer/fps_trainer/export.py) and the browser loader together. Observation format is v5, policy contract v2, state and action layouts v1.
- **Training.** Python runs many Rust worlds through [arena-env](crates/arena-env/README.md). It can learn from recorded human inputs via [behaviour cloning](trainer/fps_trainer/bc.py) or from rewards via recurrent PPO. Use the environment's `valid` mask, reset memory on `first`, and keep drill-specific rewards out of matches. The policy gets no hidden map, goal path or scenario ID.

## Training handoff

From `trainer/`, use `uv sync --system-certs` for the Python 3.12 environment and Rust extension. The project targets CUDA 13 PyTorch. Inspect runs with `uv run fps-runs tree` and `uv run fps-status foundation/found-b`. See the [trainer guide](trainer/README.md) for training, forking, recovery and export.

**Local result, 14 December.** The six-hour run forked from `foundation/found-a@navigate` after an easier first aiming drill was added. It passed all seven gates and entered mixed training at iteration 519. It finished at iteration 4,071 after 48,064,707 learner decisions.

- In the last 500 iterations it won 2,195 of 4,083 training matches (53.8%) against the scripted pool. This measures the changing policy during training. A separate evaluation is needed to rate the final model.
- Navigation slipped to 39 of 64 successes (60.9%) in the last review at iteration 3,974, below the 70% target. The other six gates passed. Check navigation again when comparing forks.
- Under `trainer/runs/foundation/found-b/`, inspect `status.json`, `events.jsonl` and `metrics.jsonl` for those figures. Use `milestones/final.pt` to fork and `export/foundation/found-b@full_game.it4071/` to play. The queue records the superseded run as stopped even though the registry still says running.
- Git excludes `trainer/runs/`, `recordings/`, generated WASM and build outputs. A fresh checkout needs a separate copy of any trained models or recordings you want to use.

**Next work.** The current league already supports scripted opponents and frozen snapshots of the learner. [Phase 7](docs/plan-trainer-curriculum.md) adds external checkpoint opponents, weighted sources and a limit on loaded models. The proposed `configs/selfplay.toml` does not exist yet. Phase 8 adds experiment batches and round-robin reports. Read [DECISIONS.md](DECISIONS.md) for rationale and the [trainer handoff](docs/handoff-trainer-v4.md) for prior work. Earlier plans in [docs/archive](docs/archive/) describe older versions.

## Check a change

Run from the repository root with the dependencies above installed.

```powershell
cargo test --workspace --release --locked
Push-Location client
npm run parity
node tests/client-v3.mjs
npm run typecheck
Pop-Location
Push-Location trainer
Get-ChildItem tests/check_*.py | ForEach-Object { uv run python $_.FullName }
Pop-Location
```

On 18 December, the Rust suite, 12 native/WASM replay fixtures, client checks and TypeScript passed. The final ONNX export produced finite outputs in a CPU smoke test. Five of six trainer scripts passed unchanged. [check_queue.py](trainer/tests/check_queue.py) still expects 1,110 total gated iterations and 190 for the first stage. The [current curriculum](trainer/configs/curricula/foundation.toml) sets 2,860 and 420. The script passed with only those two expectations adjusted in memory. The [manual browser checklist](docs/archive/plan-v3-fixup.md) remains open.
