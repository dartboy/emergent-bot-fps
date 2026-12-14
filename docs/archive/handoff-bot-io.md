# Handoff: bot neural-network input and control output

Context for the next session, which starts the bot's I/O: building what the
network sees (the input tensors) and turning what it outputs into pawn
control. Written 2026-12-13 on `master` at `177cb96` (`sim-0.4.0`, `gen_v2`,
observation format v3, layout v2).

Read first:

- `docs/archive/handoff-bot-training.md`: the overall bot plan and the rules for
  changing things. Two parts of it are stale: generated maps and the
  opponent slot now exist (below), and so does traversal.
- `rebuild.md`: "External policy contract v1", "Observation format v3",
  "Tick and transfer contract" and "Recording contract for the offline
  trainer". These are proposals, not built code.
- `DECISIONS.md`, for anything already agreed.

Start the session with a round of questions to the user (see "Decide with
the user"). Several contract choices freeze once data is recorded.

## Scope of this phase

1. **Input:** per actor and per decision, produce exactly what the policy
   consumes: the `vision` tensor (from the sensor planes) and the `state`
   vector, plus bookkeeping such as capture tick and previous applied input.
   It must work the same natively (Rust, for recording, tests and the
   trainer's reader) and in WASM (the browser runtime).
2. **Output:** decode a `[1,10]` action into an `InputState` and drive an
   external actor with it. That covers 20 Hz decisions applied on the next
   tick, held between decisions, neutralised when stale, and reset on
   respawn.
3. **Test the plumbing before any training.** Use a trivial or random policy,
   or a tiny fixture ONNX model, and determinism tests that replay a bot's
   applied inputs to the same hashes.

Out of scope unless the user pulls it in: the trainer recording archive,
ONNX Runtime Web and the worker, and training itself.

## What exists

| Piece | Where | Notes |
| --- | --- | --- |
| Action format | `crates/sim/src/input.rs` | `[move_x, move_y, look_x, look_y, fire, ads, jump, crouch, sprint, reload]`. Buttons are held levels (> 0.5 means pressed); the pawn derives edges. `from_array` sanitises non-finite values and -0. Look is a fraction of `max_turn_rate` (1080°/s, so 18° per tick at 1.0). Gamepad assist travels separately and never reaches a policy. |
| External actors | `world.rs` `ControllerSpec::External`, `World::step(commands, assist)` | Ten floats per actor, in actor-ID order. Any actor can already be external. |
| Opponent slot | `world::opponent_controller()` | On generated maps actor 1 is the opponent, currently `Scripted(Strafe)`. The bot swaps in here. |
| Sensor | `crates/sim/src/vision.rs` `VisionSensor` | 96×96, two RGBA8 planes (73,728 bytes), about 2 ms per observation, native and WASM identical. **One sensor keeps one previous frame for flow**: a sensor that switches actor resets its flow, so give each bot actor its own `VisionSensor`. |
| Browser adapter | `crates/browser/src/lib.rs` | One `sensor` field; `vision_observe(actor)`, `vision_ptr/len`, `vision_reset`. Packed pawn record (`PAWN_FIELDS`, 32 floats), which is a render layout, not the policy state vector. |
| Capture timing today | `client/src/main.ts` (bot-vision debug view) | Observes after `step` when `tick % 3 == 0`, which is the pre-action view for the next tick. Keep that equivalence explicit in whatever you build. |
| Replay and parity | `crates/replay`, `client/tests/parity.mjs`, `fixtures/parity/` | Every fixture replays natively and in WASM to identical hashes. Bot inputs must flow through the same `commands` path to stay replayable. |

Nothing exists yet for state features, action decoding, decision scheduling,
the policy interface or bot spawning beyond actor 1's controller spec.

## Contracts to build against (proposed in `rebuild.md`)

- **`vision` `[1,8,96,96]`:** proximity, three normals, two flow channels,
  opponent mask, interactable mask. Decoding is in "Observation format v3":
  signed values are `(byte - 128) / 127`, flow is pixels / 32, and flags
  are bits of B.b.
- **`state` `[1,32]`:**
  - 0–2: local velocity
  - 3: pitch
  - 4–5: previous yaw and pitch deltas
  - 6–10: grounded, crouched, sprinting, sliding, colliding
  - 11: health
  - 12–13: magazine and reserve fractions
  - 14: reload remaining
  - 15: cooldown remaining
  - 16: ADS blend
  - 17: bloom
  - 18–19: slide remaining and slide cooldown
  - 20: time since the previous observation
  - 21: damage taken since the previous observation
  - 22–31: previous tick's applied `InputState`

  Record the raw values plus the exact divisors and clipping in a manifest.
- **`action` `[1,10]`:** four signed axes plus six button probabilities.
  Threshold buttons at 0.5, clamp move to the unit disk and look to
  [-1, 1], reject non-finite values.
- **Recurrence:** `hidden_in/out` `[1,128]`, one per actor, zeroed on reset,
  respawn and model change.
- **Scheduling:**
  - decide at 20 Hz, every third tick
  - apply the newest valid action on the next tick, and hold it between
    decisions
  - neutralise after 250 ms without a fresh result
  - drop stale or out-of-order results
  - clear controls, history and flow on respawn

## Decide with the user

- **Vision channels:** keep 8 planes, or add a 9th for ammo (the
  interactable mask is only pickups today) and/or climbable (bit 7, new in
  v3)? Keep walkable out of the first model (`rebuild.md` says so).
- **State additions:** traversal changed the game since the 32-float list was
  written. Candidates:
  - "traversing" or the traversal kind (move state 8–10) and its progress
  - `is_crouch_sprinting`
  - `sprint_airborne`
  - `jump_held` (it drives the hold-to-grab rule)

  Adding any of these means renumbering. Settle it before the first dataset.
- **Jump semantics at 20 Hz:**
  - A decision lasts 3 ticks (0.05 s), so "jump" for one decision is a tap
    and never grabs a ledge.
  - Holding it across 4 or more decisions (≥ 0.2 s, `traversal_hold_time`)
    grabs any ledge in reach.
  - A press while near a ledge traverses instead of jumping.

  The policy can express all of this with one held button. Confirm that's
  acceptable rather than adding a separate action.
- **Where decoding and features live:** in Rust (`sim` or a new `bot`
  module), shared by native and WASM. Recommended, since one implementation
  keeps recording and runtime identical. The alternative is TypeScript next
  to the worker.
- **First policy in the loop:** a scripted stand-in that goes through the
  full input/output path (for example "turn toward the opponent mask
  centroid and walk"), so the pipeline can be tested end to end without
  ONNX.
- **Which actors:** only actor 1 on generated maps, or N bots, or bot-vs-bot
  for testing? This affects sensor count and performance.

## Suggested order

1. A `bot` module in `crates/sim`:
   - `Features::build(world, actor, prev) -> [f32; 32]`
   - `decode_action(&[f32; 10]) -> InputState`, with sanitising and
     thresholds
   - a `BotSlot` holding its own `VisionSensor`, the held action, decision
     tick, staleness timer, previous applied input and reset handling

   Unit-test each part:
   - decoding edge cases: NaN, -0, out-of-range values, all 64 button
     combinations
   - feature values on known poses
   - flow reset on respawn
2. Drive actor 1 from a `BotSlot` with a scripted stand-in policy, in a sim
   test and in `replay` (a `gen-fixture --bot` style fixture), so parity
   covers the bot path in WASM.
3. Browser adapter: expose the feature vector and per-actor vision buffers
   (pointer and length, like `vision_ptr`). Feed decoded actions into the
   `commands` array for actor 1. Record the applied inputs in the existing
   `fps-recording-v1`, so a bot match replays natively.
4. Only then: the ONNX worker, the manifest validation and the
   tiny-fixture-model smoke test.

## Rules that bite

- **Determinism:**
  - Features and decoding must use `crate::math`/`libm` only, and no
    platform floats in anything the sim consumes.
  - Anything stored on the sim side (held action, timers, hidden-state
    checkpoints, if kept in the world) goes into `World::state_hash` and
    snapshots.
- **Version bumps:** a change to sim behaviour means `SIM_VERSION` plus the
  fixture regeneration in `docs/archive/handoff-bot-training.md`. Re-record
  `browser_session_v1.json` in the browser; `__game.toggleRecord()` and
  synthetic `KeyboardEvent`s with `code` work from the browser pane.
- **Contract versions:** a new sensor byte meaning bumps
  `vision::OBSERVATION_FORMAT`. A new pawn field, move state or event changes
  the adapter layout (`crates/browser/src/lib.rs`, `client/src/sim.ts`,
  `MOVE_STATES` in `client/src/main.ts`). Document both in `rebuild.md` and
  `DECISIONS.md`.
- **Performance:** a tick is about 25–40 µs and an observation about 2 ms.
  One bot at 20 Hz is fine. Measure before adding more.
- **Dev servers:** the user often has a dev server on 5173. Use launch
  config `client-5174` for your own. The repo is not rustfmt-clean, so
  format only the files you create.
- **Tests:**

  ```powershell
  cargo test --workspace
  ```

  ```powershell
  npm --prefix client run typecheck
  ```

  ```powershell
  npm --prefix client run parity
  ```

- **Git:** commit on `master` (`main` does not exist locally; there is no
  remote). `docs/archive/handoff-movement.md` and the root `package-lock.json` are
  the user's untracked files. Leave them alone.
