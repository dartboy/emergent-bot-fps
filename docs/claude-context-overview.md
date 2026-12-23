# Claude context overview

Orientation for a Claude session, written 2026-12-23 from a read-only look at `v3/base` at `30314f5` (`sim-0.7.0`, `gen_v3`). No tests, builds or training were run for it. Items marked *(inference)* are my reading of the code, not a recorded decision. Where docs and code disagree, trust the code.

## What this is

A browser FPS and a bot trainer that share one deterministic Rust simulation. A person plays 1v1 on generated maps against scripted bots or a neural network. The network is trained offline by recurrent PPO in many headless copies of the same simulation, exported to ONNX, and run in the browser.

```
crates/sim ──┬─ crates/browser (wasm-bindgen) ── client/ (TypeScript, Vite, WebGL 2, ONNX Runtime Web)
             ├─ crates/arena-env (PyO3 VecEnv) ── trainer/ (Python 3.12, PyTorch, uv)
             └─ crates/replay (native CLI: verify, rehash, extract demonstrations)
```

## Where the project stands

- **Trainer v4, phases 0–6: done.** `foundation/found-b` ran its six hours and finished at iteration 4,071 (48.1 M decisions). It is a fork of `found-a@navigate`. `found-a` was killed around iteration 712 after `aim_static` timed out.
- **found-b's last review (iteration 3,974):** every gated stage passed except `navigate`, at 61% success against a 70% gate.
- **Next, per the newest brief:** [handoff-bot-aim-and-memory.md](handoff-bot-aim-and-memory.md) (edited 23 December) asks for an *implementation plan for review* covering bot turn inertia and a spatial-memory marker. It explicitly takes priority over self-play and asks for no implementation or training until the plan is reviewed.
- **Deferred:** Phase 7 (self-play fork with external checkpoints in the league) and Phase 8 (experiment batches and round-robin reports). `configs/selfplay.toml` doesn't exist yet. The README and [handoff-trainer-v4.md](handoff-trainer-v4.md) still call Phase 7 next.
- **Uncommitted when this was written:** `README.md` and both handoffs are untracked. They are someone's current work, so don't clean, stash or overwrite them.

## Read in this order

1. [README.md](../README.md): task-to-file map, commands, current state.
2. [handoff-bot-aim-and-memory.md](handoff-bot-aim-and-memory.md): the active brief.
3. [rebuild.md](../rebuild.md), "Policy contract v2" and "Training environment": exact tensor, timing and manifest contracts.
4. [plan-trainer-curriculum.md](plan-trainer-curriculum.md): decisions T1–T16 and phases 7–8.
5. [DECISIONS.md](../DECISIONS.md): why things are as they are. It is long, so search by heading.
6. [trainer/README.md](../trainer/README.md): training commands, TOML schema, recovery.

`docs/archive/` is history, though code comments still cite `bot-plan.md` there.

## Code map

| Area | Files |
| --- | --- |
| Tick order, combat, spawns, state hash | `crates/sim/src/world.rs` (`World::step`) |
| Movement and look | `pawn.rs` (`physics_process`), `body.rs`, `collide.rs`, `traversal.rs` |
| Tunable values and ranges | `tuning.rs` |
| Maps, walk grid, reachability | `mapgen.rs`, `level.rs` |
| Curriculum scenarios and goal beacon | `scenario.rs` |
| Vision sensor | `vision.rs` |
| Bot scheduling and stale handling | `bot/runtime.rs` (`Bot`, `step_world`) |
| Bot inputs / outputs | `bot/features.rs`, `bot/senses.rs` / `bot/action.rs` |
| Scripted bots | `bot/brain.rs`, `bot/search.rs`, `bot/preset.rs` |
| Vectorised episodes and rewards | `crates/arena-env/src/arena.rs`, `config.rs`, `python.rs` |
| Browser bindings and loop | `crates/browser/src/lib.rs`, `client/src/sim.ts`, `client/src/main.ts` |
| Model loading, recording, viewing | `client/src/model.ts`, `recordings.ts`, `viewer.ts` |
| Network and action scoring | `trainer/fps_trainer/model.py` |
| PPO loop | `trainer/fps_trainer/train.py` |
| Stages, gates, reviews | `curriculum.py`, `configs/curricula/foundation.toml` |
| Opponents and Elo | `league.py`, `eval.py` |
| Run operations | `runs.py`, `run_queue.py`, `supervise.py`, `robust.py`, `status.py` |

## How a bot decision works

1. The world runs at 60 Hz. On every third tick (20 Hz) a living bot captures an observation.
2. **Input:** vision `[10,96,96]`, state `[52]`, and GRU memory `[256]`. Vision holds proximity, surface normals, motion, an opponent mask, an ammo/objective channel, and body and head spots. State holds the bot's own motion, health and weapon, hearing in 8 sectors, damage direction and the previously applied input.
3. **Network:** a CNN and an MLP feed a 256-wide GRU cell, then 52 logits. The value head is used only in training.
4. **Output:** movement mean and spread, 21 look bins per axis, six held buttons. Rust samples these.
5. The command starts at capture tick + 1 + optional reaction delay and is held until replaced. It goes neutral 15 ticks (250 ms) after its start without a fresh one.
6. Respawn clears controls, history, senses and memory.

Scripted, random and neural bots all pass through this same path.

## Rules that are easy to break

- **Determinism.** No wall clock, threads or platform math in `sim`; transcendental functions go through `libm`. A rule change means reviewing `SIM_VERSION` and regenerating the affected `fixtures/parity/`.
- **Contracts span languages.** Observation v5, state layout v1, action layout v1 and policy contract v2 must agree across `sim::bot`, `model.py`, `export.py` and `client/src/model.ts`. Changing a tensor shape breaks every checkpoint.
- **PPO scoring must equal Rust sampling.** `model.py:score` mirrors `action.rs:sample`; `trainer/scripts/check_sampling.py` checks it.
- **No privileged observations.** Goal path distance may feed a reward, never the policy. The policy gets no scenario ID.
- **Minimal shaping.** Matches use game rewards plus two annealed terms (explore, no-target-shot). Drill rewards stay in drills.
- **Exactly two actor slots per world.** Solo scenarios leave slot 1 empty.
- **Replays store applied commands,** so they play back without the model, but only on a matching simulation version.

## Notes for the aim and memory plan

**Aim**

- Turning is instantaneous. `Pawn::physics_process` multiplies look input by `max_turn_rate` (1,080°/s, 18° per tick) and applies it directly. One full-rate decision turns 54°.
- Human and bot look use the same pawn code and the same `max_turn_rate`. Lowering that value or adding inertia in the pawn would also change human controls, which the brief rules out.
- *(inference)* `Bot::command` runs every tick, just before the world step, for every policy source. A bot-only motion model could live there and still emit ordinary look fractions, so recordings would keep replaying without the model. The browser and trainer paths both need tracing before relying on this.
- The state already has the yaw and pitch change since the last capture and the previous applied look. Under inertia, applied look would differ from requested look, and nothing currently exposes the request.
- `reaction_delay` shifts the whole command, including movement and fire. `STALE_TICKS` drops look straight to zero, which inertia would need to define.
- Scripted bots limit turning with the `turn_bins` knob and will need retuning or retesting.

**Memory**

- The beacon is world geometry, visible only with line of sight, and appears as value 2 in vision channel 7. Ammo is value 1.
- `bot/search.rs` already dead-reckons position from the bot's own velocity and heading. It is a precedent for a memory that uses only perceptible information.
- *(inference)* All 52 state slots are in use, so a bearing/distance marker needs a new state layout, or reuse of an existing channel. Either way, plan for how `found-b` weights carry over.

## Stale or inconsistent spots

- `trainer/tests/check_queue.py` expects the old curriculum totals (1,110 and 190). The current file has 2,860 and 420, so that script fails as committed.
- `runs/registry.jsonl` still lists `found-a` as running. The queue has the truth.
- DECISIONS and `rebuild.md` say scripted bots have 20 knobs; `preset.rs` has 22.
- `rebuild.md` mixes current contracts with original design ideas. Its WebGPU backend and fallback section doesn't describe today's client, which uses the WASM backend. Its run-folder naming predates trainer v4.
- The branch list has `master` and no local `main`. Active work is on `v3/base`. The `v3/a` to `v3/f` branches are already merged.
- Still open from earlier phases: the manual browser checklist in `archive/plan-v3-fixup.md` and the keep-awake check.

## Working here

- Windows, PowerShell, RTX 5080. Python work uses `uv` from `trainer/`, with `--system-certs`.
- The client dev server is the `client` entry in `.claude/launch.json` (port 5173). It builds the WASM first, so restart it after Rust edits.
- Test commands are in the README under "Check a change". Format Rust per crate (`cargo fmt -p <crate>`), never `--all`.
- For training progress: `uv run fps-status --latest`, and `uv run fps-runs tree` for lineage.
- `trainer/runs/` and `recordings/` are untracked and hold the only copies here of trained models and matches. Never clean them casually.
- `docs/` holds live context and open plans. Finished plans move to `docs/archive/`.
- Earlier phases were implemented by Codex, then reviewed, verified and committed by Claude, one commit per phase, without pushing. See [handoff-trainer-v4.md](handoff-trainer-v4.md).
