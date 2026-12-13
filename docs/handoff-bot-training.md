# Handoff: preparing for neural bot controller training

Context for an agent that starts the next phase: recording human
demonstrations and getting a neural policy to drive a pawn. Written 2026-12-12,
after the movement, pickup and rebinding work (`sim-0.2.0`, layout v2,
observation format v2). The full spec is in `rebuild.md`, and every decision so
far is in `DECISIONS.md`. Read those two before you change any contract.

## The project in one paragraph

This is a single-player browser FPS, ported from a Godot prototype.

- **Simulation:** a deterministic 60 Hz Rust crate (`crates/sim`, only dependency `libm`, f64 state). It owns the world, movement, collision, combat, pickups, seeded RNG streams, snapshots and a state hash.
- **Browser adapter:** `crates/browser` compiles it to wasm with wasm-bindgen `=0.2.130`.
- **Client:** TypeScript + Vite + WebGL2 (`client/src`). It owns time, input, UI and rendering.
- **Replay tool:** `crates/replay` is a native CLI that covers Godot parity, benchmarks, the tuning dump, recording verification and fixture generation.

The goal is to record human play with the bot's own sensor, train a recurrent policy outside this repo, and run it in the browser through ONNX Runtime Web as an opponent.

## Where things stand

| Area | State |
| --- | --- |
| Movement | Walk, sprint, crouch, **crouch sprint** (`crouch_sprint_speed`, default 5.0), jump with coyote and buffer, slide, slide-jump, **landing slide out of a sprint jump**, air control, mid-air tuck. 33 of 33 Godot traces pass (`docs/parity.md`). |
| Combat | Full-auto hitscan rifle (spread, bloom, recoil, reload), body and head hitboxes, health, death and respawn. Every pawn has a weapon, but dummies never press fire. |
| Pickups | Three **ammo crates** in `arena_v1` (`crates/sim/src/pickup.rs`). Collecting one sets reserve to `reserve_ammo` and leaves the magazine alone. A pawn with a full reserve leaves the crate. Crates respawn after `ammo_pickup_respawn` (10 s). Events `PickedUp` and `PickupRespawned`. |
| Opponents | Five scripted dummies (static, strafe, strafe-crouch, strafe-jump). They don't shoot. |
| Sensor | `crates/sim/src/vision.rs`, a 96×96 CPU raycast with a 90° vertical FOV, written as two RGBA8 planes (73,728 bytes). It's read-only, gives identical bytes native and wasm, and takes about 2 ms per observation. The dev panel can show it from the player's eye. |
| Human input | Keyboard/mouse (fully **rebindable**, `client/src/bindings.ts`) and gamepad (fixed mapping, aim assist). Look is clamped per tick to `max_turn_rate`, so a human can't out-turn a bot. |
| Recording | Only the replay format exists: `fps-recording-v1`, which holds the seed, tuning, the player's ten floats and two assist floats per tick, and a hash per tick. It has **no observations and no per-tick state**. The trainer contract in `rebuild.md` ("Recording contract for the offline trainer") is not built. |
| Policy runtime | Not started: no ONNX, no worker, no bot controller. |

## Contracts the policy depends on

### Action: the ten-float `InputState` (`crates/sim/src/input.rs`)

`[move_x, move_y, look_x, look_y, fire, ads, jump, crouch, sprint, reload]`

- move: x is strafe right, y is forward. The length is clamped to ≤ 1.
- look: a signed fraction of `max_turn_rate` per tick (1080 °/s means 18° per tick at 1.0). x turns right, y looks up.
- buttons: held levels, where any value > 0.5 is pressed. The pawn derives edges itself, so a bot must release crouch to press it again, exactly as a human does.
- Validation in `from_array` turns non-finite values and **-0 into +0** (JSON can't round-trip -0, which once broke replays).
- Gamepad look assist travels separately (two floats per actor) and must never be fed to or expected from the policy.
- Crouch + sprint now means crouch sprint, and crouch held while landing from a sprint jump starts a slide. Learned behaviour depends on these combinations, so keep them stable once data is recorded.

### Observation: format v2 (`rebuild.md`, "Observation format v2")

| Plane | Bytes |
| --- | --- |
| A | proximity `5/(5+d)` (0 = sky), and the surface normal in bot right / world up / bot back |
| B | screen flow x, y (pixels / 32, 128 = zero), flag bits, object-class bits |

- **Flags (B.b):** opponent 0, interactable 1, walkable 2, hazard 3, destructible 4, moving 5, friendly 6, climbable 7.
- **Object class (B.a), new in v2:** bit 0 is the ammo pickup. Pickups also set the interactable flag. Every other pixel has 0 here.
- **Flow:** computed for rigid pawns and the static world. It resets on the first observation, on respawn, on teleports over 4 m, and on `vision_reset`.
- **Policy input:** the external policy contract proposes `vision [1,8,96,96]` = proximity, three normals, two flow channels, opponent mask and interactable mask. Since the interactable mask is only pickups today, it is effectively the ammo mask. Decide whether you want a dedicated ammo channel (a ninth plane) before the first dataset.

### State features (32 floats, proposed in `rebuild.md`)

The proposed vector covers local velocity, pitch, the previous look deltas, grounded/crouched/sprinting/sliding/colliding, health, magazine and reserve fractions, reload and cooldown, ADS, bloom, slide timers, time since the last observation, damage taken, and the previous applied input.

Everything it needs already exists on `Pawn` / `Weapon` or in the packed pawn record (`crates/browser/src/lib.rs` `PAWN_FIELDS`, 32 floats).

Open choices before the first dataset:

- add `is_crouch_sprinting` (and maybe `sprint_airborne`)
- whether pickup availability belongs in state or should stay purely visual

## What the next phase needs to build

The order is a suggestion. Each step should end with something testable.

1. **Make the arena worth learning in.** Today the only targets are dummies that don't fight back, so a policy trained against them learns to farm, not to fight. Options:
   - give scripted dummies a simple aim-and-fire controller
   - add a second external actor so two humans, or a human and a checkpoint, can play
   - plan self-play later

   Decide with the user first. This changes what "a good demonstration" is.
2. **Bot actors in the sim.** `Controller::External` already exists. A bot is an external actor whose ten floats come from a policy instead of the keyboard. Add spawning for N external actors (`World::add_pawn` with `ControllerSpec::External`), and make sure `commands` holds ten floats per actor in ID order.
3. **Trainer recording** (`rebuild.md` "Recording contract for the offline trainer"):
   - `manifest.json`, `ticks.jsonl`, `observations.jsonl`, `vision.bin`
   - observations frozen **before** the tick's input is applied, from the committed pose (not the display preview)
   - 20 Hz capture (every third tick, as the debug view already does)
   - every pawn's applied input per tick, so the session replays exactly

   The dev server's `/__recordings` endpoint (`client/vite.config.ts`) is the natural sink for large sessions, in chunks. Production downloads instead.
4. **A reader and checker** for the archive (Python or Rust) that verifies lengths, joins and resets, and replays the ticks natively to the recorded hashes (extend `crates/replay/src/recording.rs`).
5. **Policy runtime:** ONNX Runtime Web in a dedicated worker, WebGPU with a WASM fallback, a GRU hidden state per actor, and decisions at 20 Hz applied on the next tick, held between decisions and neutralized after 250 ms stale. Validate the manifest (names, shapes, feature order, normalizers) before enabling a bot. Ship a tiny fixture ONNX model to test the plumbing before any real training.
6. **The training side lives outside this repo.** It gets the archive format and returns `model.onnx` plus a manifest. Imitation first (pair the observation at t with mean look/move over t..t+2 and button occupancy), then RL or self-play later.

## Rules when changing things

- **Determinism is the backbone.** Same seed, tuning and commands must give the same state hash, natively and in wasm.
  - Tuning values and every `set_tuning` change are part of the hash. Recordings must start from `Sim.with_tuning` (starting config), not from logged changes.
  - Any new sim state goes into `World::state_hash` (`hash_pawn`, pickups).
  - Bump `SIM_VERSION` (`crates/sim/src/lib.rs`) whenever behaviour changes. Recordings carry it, and `replay verify` rejects a mismatch.
- **Changing the sim invalidates stored hashes.** Afterwards:

  ```powershell
  cargo run --release -p replay -- gen-fixture
  ```

  Then re-record `fixtures/parity/browser_session_v1.json` from the browser: start a recording (F5 or `__game.toggleRecord()`), play, then stop. The dev server writes it to `recordings/`. Copy it in and update the tick count in `crates/replay/src/recording.rs`. The browser fixture is the only cross-check that a real browser session replays natively, so don't regenerate it natively.
- **Godot parity:** run this after any movement change:

  ```powershell
  cargo run --release -p replay -- parity
  ```

  The harness models the prototype, which had no crouch sprint (`crates/replay/src/parity.rs`). New mechanics need the same treatment, or an agreed reason to diverge.
- **Contract versions:**
  - layout `Sim.layout().version` (2) is checked by `client/src/sim.ts`
  - the observation format is `vision::OBSERVATION_FORMAT` (2) and is also in the layout
  - Bump the right one, and update `rebuild.md` and `DECISIONS.md`, whenever a byte changes meaning.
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

- Commit on `master`, the only branch. There is no remote.

## Practical notes for agents

- **Run it:** the `client` config in `.claude/launch.json` serves on 5173. `client-5174` uses `--bypass-lock` for when another session holds 5173. Rust changes need a wasm rebuild: restart the dev server, or run `node client/scripts/build-wasm.mjs` and reload.
- **Automated browsers can't capture the pointer.** The game falls back to drag-to-look. For scripted checks, set `__game.input.locked = true` so mouse-button bindings (fire, and live adjust on side buttons) respond to synthetic `mousedown` on the canvas.
- **`window.__game`** exposes `host` (`host.sim` is the wasm `Sim`), `input`, `menus`, `live`, `pawns`, `recording`, `toggleRecord()`, `resume()` and `pause()`. `host.pickups()` returns the pickup buffer (fields in `PK`, `client/src/sim.ts`).
- **Synthetic key events** from browser tools may have an empty `code`. `bindings.codeOf` maps `e.key` back to a code, so dispatching `new KeyboardEvent('keydown', {code: 'KeyW'})` is the reliable route.
- **Sim tests** for the new mechanics are in `crates/sim/tests/movement_pickups.rs`. They show how to drive a solo world (`populate: false`, then add one external pawn) and are a good template for policy-in-the-loop tests.
- **Performance budget:** a full-arena tick is about 20–30 µs. One observation is about 2 ms. Several bots at 20 Hz fit, but measure as soon as there is more than one.
