# rebuild.md · Rust and WebAssembly browser FPS

**Build a local, single-player browser FPS.** Keep the player controller and arena deterministic, collect demonstrations for an external trainer, and run a neural opponent on the player's machine. This is the implementation plan for the rebuild and supersedes the two earlier bot plans.

Multiplayer is deferred. Leave servers, sockets, packet formats, remote players, prediction and reconciliation outside this build. Training is a separate program in `trainer/` that drives a headless Rust environment through Python bindings; the game never trains. The plan is `docs/archive/bot-plan.md`.

## Architecture at a glance

| Owner | Responsibilities |
| --- | --- |
| Rust simulation | Own the world, collision, movement, game rules, seeded randomness, actor IDs, tuning, snapshots and physical observations. Advance exactly one 60 Hz tick per call. |
| Rust observation module | Generate compact visual inputs from read-only scene snapshots. Compile the same sensor for native tests and browser WASM. |
| Rust WASM adapter | Expose a small batched API through wasm-bindgen. Convert browser inputs and expose explicitly packed buffers. |
| TypeScript + Vite | Own browser time, input devices, UI, saved settings, model selection, recordings and worker lifecycle. |
| WebGL 2 + GLSL | Render the interpolated player view and provide a comparison path for bot vision. |
| ONNX Runtime Web worker | Decode observations and run a recurrent policy at 20 Hz. Try WebGPU, with CPU WASM fallback. |
| Trainer (`trainer/`) | Separate Python/PyTorch program driving a batched Rust environment. Returns an ONNX model and manifest, and saves sample episodes the client can replay. This document defines the exchange formats. |

The Rust simulation WASM and ONNX Runtime WASM are independent binaries. The former runs every match, including when inference uses WebGPU. A player can launch the arena, play against scripted opponents and record data without loading either an ONNX model or the inference runtime.

## Suggested repository layout

| Path | Contents |
| --- | --- |
| crates/sim | Plain Rust library with math, level, pawn, collision, input, world, replay and snapshot modules |
| crates/vision | Software rasterizer and packing tests, reading scene data from sim |
| crates/browser | wasm-bindgen adapter using sim and vision |
| crates/replay | Small native runner for input traces, checkpoint comparisons and timing |
| crates/arena-env | Headless batched training environment (Rust) and its Python package `arena_env` (PyO3 + numpy, built by maturin) |
| trainer | The training program: a uv project (Python 3.12) that depends on `arena_env` |
| client/src | TypeScript shell, WebGL renderer, inputs, recorder, UI and inference worker |
| fixtures | Versioned parity recordings, sensor scenes, example manifest and tiny ONNX integration fixture |

Start with a Cargo workspace and a Vite client. Keep browser imports confined to the adapter and client. Compile the adapter for wasm32-unknown-unknown with matching wasm-bindgen tooling. Provide one development command and one release build command that rebuild the WASM package before bundling. Commit lockfiles.

## Rust boundary and tick lifecycle

1. Create an isolated world from versioned level data, tuning and seed. Publish static geometry once, including stable IDs, transforms, surface flags and collision shapes. Each instance owns its clock and random streams.
2. TypeScript accumulates elapsed time and requests whole 1/60 s steps. Pause on focus loss, clear pending controls and reset the accumulator on resume. Bound catch-up work per display frame and report overruns. Keep wall-clock time out of Rust game rules.
3. At the start of every third tick freeze the selected actor's committed pose, physical state and visible scene for the sensor. When recording a demonstration use the human's viewpoint. When running inference use the bot's. Track previous captures separately for each actor.
4. Resolve one input per actor. Pass external commands as a contiguous array of ten floats per actor in stable ID order. Rust handles scripted actors and input validation. Replay can override every actor with recorded commands. Commit one tick and return its tick number and events.
5. Expose previous/current transforms for interpolation, camera state, HUD values and events in packed arrays. Use a versioned descriptor for counts, offsets, strides and scalar types. Keep the simulation's internal Rust layout private. Batch access once per tick and avoid per-object JS calls.
6. Reuse allocations. Refresh typed-array views after WASM memory growth or buffer relocation. Copy data that must outlive the next mutation into owned storage. Never transfer the live simulation memory to a worker. Keep all inference promises outside the synchronous tick.

**Snapshot test.** Save at tick N, advance 300 ticks, restore and replay the same commands. Compare every resulting state hash in the same build. Include tick, entity lifetimes, configuration, pending timers, random stream state, previous button states and controller latches. Record effective inputs for replay so ONNX timing cannot change a recorded match. To resume a live policy also checkpoint its hidden state and previous sensor transforms or explicitly reset both. Invalidate old worker results on restore.

**Cross-target test.** Run the same fixture through native Rust and browser WASM. Compare discrete state exactly and floating-point fields with documented tolerances. Report first divergence, actor, field and input. Stable iteration order and seeded randomness help reproducibility. Measure parity before claiming bitwise agreement across platforms.

## Delivery sequence and acceptance gates

1. **Baseline.** Define tuning defaults, ranges and steps for movement, camera, weapon and aim assist.
2. **Headless Rust.** Build the fixed arena and five scripted dummies. Implement capsule collision against oriented boxes, slope handling, floor snap and headroom tests. Pass same-build replay, snapshot restore and independent-world tests.
3. **Playable browser.** Add the WASM adapter, render interpolation, responsive camera, player controls, effects, HUD, settings and developer tools. Test actual browser shortcut conflicts and provide clickable alternatives. Verify native/WASM parity before optimizing.
4. **Vision experiment.** Implement the Rust sensor first and compare it against a minimal WebGL 2 pass using identical snapshots. Select one production path using the measurements below. Keep a native reference fixture for external dataset checks.
5. **Recording.** Export a short human session and validate file lengths, tick joins, pre-action timing, resets and replay. A capture must survive a slow inference worker. Give recording buffers independent ownership.
6. **Inference.** Switch one dummy to a nonzero ONNX fixture, first on forced CPU WASM and then WebGPU. Confirm image changes affect predictions, hidden state persists, and a command reaches the pawn. Exercise failover and reset. The fixture checks plumbing only. Run a trained checkpoint when supplied.
7. **Handoff.** Deliver source, reproducible commands, example session, manifest, parity results and a release-build benchmark with browser and hardware details. List any remaining differences and distinguish fixture runs from trained-model results.

## Sensor decision and benchmark

Start with a small Rust triangle rasterizer for the fixed primitive scene. Share world-space sensor meshes, camera projection and per-object flags with the WebGL comparison pass. Clip triangles against the near plane, depth-test visible fragments and use perspective-correct interpolation for previous positions. Reject geometry behind the camera. Exclude the observing pawn, HUD and cosmetic viewmodel. Derive orientation from geometry. Keep lighting and materials out of sensor values.

Use fixed scenes with an occluded character, a rotating camera, moving platform, ramp, near-plane intersection and empty sky. Compare decoded pixels, exact semantic bits inside surfaces, edge coverage, depth and flow errors. Investigate mismatches before comparing speed. Replay the same camera path in optimized builds for both sensors. Test one bot and then simultaneous human recording plus bot inference. Include CPU time, GPU readback waits, frame-time spikes, copies, observation age and dropped captures.

Prefer Rust if the full loop meets the performance targets below and agrees with the reference. Use WebGL for browser capture if it materially improves missed frame or latency targets while preserving observations. Report the choice. A CPU rasterizer removes WebGL readback for vision, but WebGPU inference still uploads input tensors.

## Shared pawn and time contract

Use metres, seconds, +Y up, forward −Z, origin at feet and positive yaw left. Update player then dummies in stable order. For each pawn sample input, apply look, move and resolve game actions. Keep tuning local to each simulation and log changes by tick. Use independent seeded streams for scripted timing and gameplay randomness.

| Indices | InputState fields | Meaning |
| --- | --- | --- |
| 0–1 | move.x, move.y | Strafe and forward, unit disk |
| 2–3 | look.x, look.y | Signed fractions of 1080°/s, maximum 18° per axis per tick |
| 4–9 | fire, ads, jump, crouch, sprint, reload | Six independent held buttons in this order |

Keep responsive per-frame mouse preview. Accumulate and clamp the tick command, commit it once and avoid applying preview rotation twice. Pitch is positive up; document it in the schema. Store gamepad look assist separately from intent. Replays apply recorded assistance exactly once. Neural input bypasses gamepad assistance. Use one edge detector for all sources.

## Recording contract for the offline trainer

For tick t, freeze the actor's observation immediately before its input is applied. Record the command for t and associate resulting events with the transition to t+1. Use the committed camera pose before this tick's look. The display camera can already be showing a preview. A delayed readback must retain its original tick, pose and actor ID.

Export one downloadable archive per session. Give each file a schema version and include a short example plus a reader that checks lengths, joins and resets. Proposed layout follows.

| File | Required content |
| --- | --- |
| manifest.json | Build and schema IDs, seed and random stream versions, level geometry or reproducible level ID, initial state, tuning, settings, projection, 60/20 Hz clocks, axes, field order, units, normalizers, model ID if used |
| ticks.jsonl | Episode, actor, source, tick, pre-action self state, ten intent values, assist, applied input, events, terminal/reset flags and any settings changes. Include every pawn for replay. |
| observations.jsonl | Observation ID, episode, actor, capture tick, previous capture tick, byte offset and length, validity, model decision ID and actual application tick when applicable |
| vision.bin | Exact packed observations in index order, usually one human view every three ticks. Keep streams distinct if recording both views. |
| diagnostics.jsonl | Optional world poses, visibility and outcomes keyed by tick. Exclude from inference and policy inputs. |

- Record human observations with the same sensor renderer, projection rules and preprocessing as the bot, from the demonstrator's viewpoint. Use the 96 × 96 sensor projection of observation format v5, whose FOV follows the ADS blend and ignores display effects. Include ADS state. Preserve the entire 60 Hz intent stream.
- For an initial 20 Hz imitation dataset, pair the pre-action observation at t with mean movement/look rates over t through t+2 and button occupancy per tick. Preserve brief presses in the raw data. A proposed held-action target uses any press for jump/reload and majority occupancy for other buttons. Flag short taps and release/repress patterns that a held action cannot reproduce. Discard partial windows across resets or gaps. Keep sequences ordered and split evaluation by session.
- At 20 Hz one view produces about 126.6 MiB per minute before compression (observation format v5). Stream bounded chunks to browser storage or downloadable segments. Surface dropped samples, storage failures and incomplete sessions. Never silently relabel a missing frame. Flush on stop and preserve completed chunks.
- **Versions**: a recording replays only in the sim version that wrote it. Replay, extraction, the client viewer and the parity test refuse other versions and name both. `replay rehash` re-runs an older recording's inputs to make a new-version fixture (not for bot recordings).
- **Imitation datasets** (`fps-extract`): verified human recordings become per-match arrays (packed vision, 76 state floats, 10 action labels, flags). Vision is stored as zstd-9 chunks of 64 rows (`<id>-vision.zst` and `<id>-vision-index.npy`, `vision_codec` in the manifest), about 0.32 GB per hour of play, and streamed chunk by chunk when loading.
- Verify alignment by changing only the current look command in a replay. The current image and state must match, while the next pose must differ. Compare same-build state hashes under identical inputs, seeds and tuning.

## Observation format v5

v5 adds a non-solid 0.5 × 3 × 0.5 m goal beacon in curriculum worlds. The closest visible surface wins as for pickups. It sets INTERACTABLE and B.a bit 1. The beacon contributes depth, normals and flow. It has no presence spot and is absent from movement and shot collision.

v4 added a third plane with **opponent presence spots**, and the sensor **zooms with ADS**. Planes A and B, their bytes and their flags are unchanged from v3. The full reasoning is in `docs/archive/bot-plan.md`.

History: v3 set flag bit 7 (climbable) on cover boxes traversal may use (any `Cover` box without `no_mantle`; it marks candidates only). v2 put object-class bits in B.a (bit 0 = ammo pickup) and made pickups set the interactable flag. Sensor-only pickups never block shots or movement.

Render a 96 × 96 perspective view from the observed actor's eye: square aspect, identical clipping planes across backends (near 0.04 m, far 200 m). For the WebGL benchmark use one framebuffer with linear RGBA8 colour attachments, drawBuffers and a shared depth attachment. Use depth testing, opaque writes, no blending, dithering, MSAA, sRGB conversion or post-processing. Sample data textures with nearest filtering.

| Byte | Plane | Meaning |
| --- | --- | --- |
| 0 | A.r | Proximity = 5 / (5 + distance in metres), zero for sky |
| 1–3 | A.gba | Geometric surface normal along bot right, world up and bot backward, using yaw only |
| 4–5 | B.rg | Screen displacement X right, Y down, since previous observation |
| 6 | B.b | Flags in bit order 0–7 below |
| 7 | B.a | Object class bits: 0 ammo pickup, 1 objective, others reserved, clear to zero |
| 8 | C.r | Opponent body spot, round(255 × value) |
| 9 | C.g | Opponent head spot, round(255 × value) |
| 10–11 | C.ba | Reserved, clear to zero |

Store the three planes contiguously, 36,864 bytes each, RGBA interleaved within each, rows from the top. Total 110,592 bytes (108 KiB) per observation, about 2.2 MB/s at 20 Hz. Round proximity times 255. Encode signed values as round(127 × clamp(value, −1, 1)) + 128. Divide displacement in pixels by 32 before encoding. Use 128 for zero motion. Clear background normals to encoded zero.

**Field of view.** The vertical FOV follows the observed pawn's ADS blend `a` (0–1, eased over `ads_time`): `vfov = 90° + (30° − 90°) × a`, linear in degrees. 90° is the hip view and 30° the zoomed view, a 3× zoom. The sensor FOV ignores every display effect (`ads_fov_mult`, sprint and slide FOV, head bob, land dip, traversal camera).

**Motion.** Project the same surface point with the current and previous observation camera, each with its own FOV, and object transforms. Start with rigid objects. Zero motion on reset, newly spawned objects or invalid previous projection. This estimates geometric motion and can be unreliable at disocclusions and during the zoom.

**Flag bits** from least to most significant are opponent, interactable, walkable, hazard, destructible, moving, friendly and climbable. Only visible fragments contribute. A moving opponent encodes as 33. Decode each enabled flag as (byte >> bit) & 1. In free-for-all every other pawn is an opponent.

**Presence spots.** For each living opponent other than the observer:

- **Points.** Body point: the centre of its capsule at its current height. Head point: the centre of its head sphere.
- **Visibility.** Sample points are the head centre, chest, pelvis and feet + 0.1 m. A sample is visible if it lies within 200 m and the segment from the observer's eye to it hits no level box. Pawns do not block the test. The body spot needs at least one visible sample, and the head spot needs the head sample visible.
- **On-screen.** A point draws only if it is in front of the near plane and projects inside the image. Nothing about an off-screen opponent reaches the image.
- **Shape.** With `r = max(2, projected hitbox radius in pixels)` (capsule radius 0.4 m for the body, head radius 0.26 m for the head), a pixel whose centre is `d` pixels from the projected point gets `max(0, 1 − d / r)`. A sub-pixel opponent still leaves a spot about 3 px wide.
- **Several opponents.** Take the maximum per pixel, never the sum.

## Tick and transfer contract

The Rust sensor writes all three planes into reusable byte storage. Copy the finished buffer once into a transferable pool for the worker. Only the WebGL path needs a readback ring. Apply the scheduling rules to both paths.

- At capture, freeze episode ID, tick, camera, physical state and previous applied controls together. Associate the snapshot with all three image planes. Never pair delayed pixels with the latest simulation state.
- WebGL only — use a three-slot PIXEL_PACK_BUFFER ring. For each attachment select readBuffer and issue readPixels with RGBA, UNSIGNED_BYTE and the corresponding byte offset. Insert a fence after the last read and flush. Poll clientWaitSync with zero timeout on later frames. Call getBufferSubData only after completion. Handle failed fences and release resources.
- Transfer pooled ArrayBuffers to the worker and return them for reuse. Keep one inference in flight and at most one newer pending snapshot. Replace stale pending work, count drops and report tick gaps. Skip capture if the ring is full. Never block rendering for inference.
- Apply decisions on the schedule in "Decision timing" below. Hold movement and look rates between decisions. Hold all six buttons and let the pawn derive edges once per tick. Neutralize controls after 250 ms without a fresh result. Reject stale episode IDs and out-of-order results. Clear hidden state, prior transforms and controls on respawn.

## Policy contract v3

Replaces the policy contract v2. The same contract serves the browser (ONNX Runtime Web), the training environment and the scripted and random stand-in policies: every policy source reads the same vision and state tensors and returns the same logits, and Rust code in `sim::bot` builds the inputs and decodes the outputs for every target. The reasoning is in `docs/archive/bot-plan.md`.

Version constants: `OBSERVATION_FORMAT = 5`, `STATE_LAYOUT = 2`, `ACTION_LAYOUT = 2`, `POLICY_CONTRACT = 3`.

### Model tensors

A model is an ONNX file plus a JSON manifest. Float32, batch one, a single recurrent step. The trainer owns the network design and weights.

| Tensor | Shape | Contents |
| --- | --- | --- |
| `vision` | [1,10,96,96] | Decoded vision planes, below |
| `state` | [1,76] | State features, below |
| `hidden_in` | [1,256] | Last committed GRU state, zero after a reset |
| `logits` | [1,64] | Action logits, below |
| `hidden_out` | [1,256] | Updated GRU state |

Each actor owns its hidden state. Reset it to zero on the actor's own respawn, on a new round or map, and on a model change. Commit `hidden_out` once per accepted decision. Keep a CPU copy for failover.

### Vision tensor

Decoded from observation format v5, rows from the top:

| Channel | Source | Decode |
| --- | --- | --- |
| 0 | A.r | byte / 255 |
| 1–3 | A.gba | (byte − 128) / 127 |
| 4–5 | B.rg | (byte − 128) / 127 (already pixels / 32) |
| 6 | B.b bit 0 | opponent mask, 0 or 1 |
| 7 | B.a bits 0–1 | 0 background, 1 ammo, 2 objective |
| 8 | C.r | body spot, byte / 255 |
| 9 | C.g | head spot, byte / 255 |

The other flag bits (interactable, walkable, hazard, destructible, moving, friendly, climbable) stay in the observation bytes for experiments and are not model inputs.

### State layout v2

Every value is known at capture time, from the observing pawn and what it has perceived. Feature = clip(raw / divisor, lo, hi). Non-finite values become 0. Directions use the bot frame: right and forward from yaw only, world up. Angles that turn the view are positive right and up, matching the look outputs.

| Index | Feature | Raw | Divisor | Clip |
| --- | --- | --- | --- | --- |
| 0–2 | Local velocity: right, up, forward | m/s | 10 | ±3 |
| 3 | Pitch, positive up | rad | π/2 | ±1 |
| 4–5 | sin yaw, cos yaw (yaw positive left from −Z) | — | 1 | ±1 |
| 6–7 | Yaw and pitch change since the previous observation, positive right and up | degrees | 54 | ±2 |
| 8–12 | Grounded, crouched, sprinting, sliding, colliding | 0/1 | 1 | — |
| 13–15 | Traversal kind one-hot: vault, mantle, climb (all 0 when not traversing) | 0/1 | 1 | — |
| 16 | Traversal progress | 0–1 | 1 | 0–1 |
| 17 | Jump held time | s | `traversal_hold_time` (feature 0 while it is 0) | 0–2 |
| 18 | Sprint-airborne: left the floor at a sprint, so a landing slide is possible | 0/1 | 1 | — |
| 19 | Health | HP | own max health | 0–1 |
| 20 | Magazine fraction | rounds | `mag_size` | 0–1 |
| 21 | Magazine count | rounds | 30 | 0–4 |
| 22 | Reserve fraction | rounds | `reserve_ammo` (feature 0 while it is 0) | 0–1 |
| 23 | Reserve count | rounds | 150 | 0–4 |
| 24 | Reload remaining | s | 2 | 0–4 |
| 25 | Fire cooldown remaining | s | 0.1 | 0–4 |
| 26 | ADS blend (also gives the sensor FOV) | 0–1 | 1 | 0–1 |
| 27 | Bloom | degrees | 2.5 | 0–4 |
| 28 | Slide remaining | s | 1 | 0–4 |
| 29 | Slide cooldown remaining | s | 1 | 0–4 |
| 30 | Time since the previous observation, 0 on the first after a reset | s | 0.05 | 0–10 |
| 31 | Damage taken since the previous observation | HP | 100 | 0–2 |
| 32–33 | Damage direction: I × sin θ, I × cos θ | — | 1 | ±1 |
| 34–41 | Hearing sectors 0–7 | loudness | 1 | 0–2 |
| 42–51 | Previous tick's applied `InputState`, in `InputState` order | as applied | 1 | — |
| 52–55 | Requested then end-of-tick turn speeds, right and up | fraction of max rate | 1 | ±1 |
| 56–60 | Frame valid, age, yaw and pitch change, frame ADS | flag, seconds, degrees, fraction | 1, 0.2, 180, 180, 1 | ±1 for angles, otherwise 0–1 |
| 61–69 | Reserved last seen | zero | — | — |
| 70–75 | Reserved guess | zero | — | — |

Ammo appears twice on purpose: the fraction says how full, the count keeps its meaning if `mag_size` or `reserve_ammo` change. Crouch-sprinting has no flag; it follows from crouched, sprinting and speed. Hit markers are not an input. Zero the history features (6–7, 30–33, 42–51) on reset.

**Damage direction.** On each hit, store the horizontal world direction from the victim to the shooter's eye at that tick, and set the intensity I to 1. I falls linearly to 0 over 1 s. θ is that stored direction relative to the current yaw, positive right, so the indicator stays correct as the bot turns. A newer hit replaces the direction.

**Hearing.** The sim emits sound events, so hearing is deterministic and part of replays. A pawn never hears itself. Sector k covers relative angles from (45k − 22.5)° to (45k + 22.5)°, with sector 0 straight ahead and k increasing to the right. Each tick each stored sound first falls linearly by Δt / 0.5 s (not below 0), then each new sound adds `base / (1 + (d / ref)²)` at its world bearing, binned relative to yaw on delivery. There is no occlusion in v1.

| Sound | base | ref |
| --- | --- | --- |
| Gunshot | 1.0 | 30 m |
| Sprint footstep | 0.5 | 8 m |
| Walk footstep | 0.25 | 4 m |

Crouch, crouch-sprint, slides, jumps and landings are silent. The sim emits `Sound` events (`sim-0.5.0`): a gunshot at the shooter's eye with every shot, and a footstep at the feet every 18 ticks while sprinting or 27 ticks while walking, when the pawn is alive, on the floor, not traversing, sliding or crouched, and moving faster than 1 m/s horizontally. The cadence is a pure function of the tick (offset by 7 ticks per actor ID), so it adds no simulation state. `Damaged` events carry the origin (the shooter's eye for shots).

### Action layout v2

| Index | Output | Decode |
| --- | --- | --- |
| 0–1 | Move mean: strafe right, forward | μ = tanh(logit) |
| 2–3 | Move log spread per axis | σ = exp(clamp(logit, −5, 0.5)) |
| 4–24 | Look x bins | bin value, positive right |
| 25–45 | Look y bins | bin value, positive up |
| 46–51 | Buttons: fire, ads, jump, crouch, sprint, reload | held press |
| 52–63 | Guess choice | categorical, drawn last, no world effect |

**Look bins** (both axes, index 0–20), as desired speed relative to `max_turn_rate`:

`−1, −0.55, −0.3, −0.17, −0.09, −0.05, −0.03, −0.017, −0.01, −0.005, 0, 0.005, 0.01, 0.017, 0.03, 0.05, 0.09, 0.17, 0.3, 0.55, 1`

Cap the combined request at the turn limit. Each tick, approach the vector by at most 180°/s and apply the mean speed. At a pitch limit discard outward pitch velocity. Both settings (`inertia`, `perception_delay`) default on and are recorded in manifests and matches.

**Sampling** uses temperature T ≥ 0 and the actor's own seeded policy random stream:

- At T = 0 nothing is drawn: move = μ, look = the highest-logit bin (lowest index on a tie), a button is pressed when its logit > 0, and the highest guess logit wins (first on ties).
- At T > 0, in this order: move = μ + T × σ × ε with ε standard normal per axis (one Box–Muller pair from two uniforms); look x, then look y, drawn from softmax(logits / T) with one uniform each; then each button in order, pressed when a uniform < sigmoid(logit / T). Draw one guess from softmax of the final 12 logits divided by T. Include this in PPO scoring and KL, exclude it from entropy.
- Clamp move to the unit disk. Reject non-finite logits: the decision is dropped and counts as missing.

The decision holds move and requested look rates and the six buttons (0 or 1) until the next decision; the pawn derives edges. One jump button covers jump, vault, mantle and ledge grab (hold for `traversal_hold_time`). The **applied** inputs are recorded, so different inference backends cannot change a replay.

### Decision timing

- Capture at the start of every third tick (`tick % 3 == 0`), before that tick's input. A decision from the capture at tick t applies from tick t + 1 + reaction delay and is held until a newer one applies. The reaction delay is a runtime handicap in ticks, 0 by default and never used in training.
- The training environment and native tests apply exactly on schedule. The browser applies a decision on the first tick at or after its scheduled tick once the result has arrived.
- Deliver a frame 2–4 periods old, changing by at most one period every 1–3 seconds using the actor's perception stream. Delay sight, hearing and damage together. Current self-state stays live. Before the first eligible capture, vision and frame metadata are zero.
- Release movement and buttons and brake after 250 ms without a fresh decision. Drop stale or out-of-order results. On respawn, clear the controls, the history features, flow and memory.

### Manifest

`manifest.json` beside the ONNX file. Validate it before enabling the bot; refuse on any mismatch.

| Field | Contents |
| --- | --- |
| `manifest_version` | 1 |
| `model_id`, `created`, `trainer_commit` | Identity and provenance |
| `onnx_file`, `opset` | The model file and its opset |
| `contracts` | `observation_format`, `state_layout`, `action_layout`, `policy_contract` |
| `tensors` | Name, shape and dtype of each tensor above |
| `vision_channels` | The channel table above, by name |
| `state_features` | Per index: name, raw unit, divisor, clip |
| `action` | Look bin values, log-spread clamp, button and marker choice order |
| `bot_settings` | `inertia` and `perception_delay` booleans |
| `hidden_size` | 256 |
| `clock` | 60 Hz ticks, 20 Hz decisions, capture every 3 ticks |
| `sensor` | Size 96, hip and ADS vertical FOV (90°, 30°), near, far |
| `training` | Informational: `SIM_VERSION`, `MAPGEN_VERSION`, algorithm, steps, reward config and run id |

`training` never blocks loading; the contract fields do.

### Stand-in policies

Every bot has a policy source, switchable per actor at runtime: **scripted** (reads only the vision and state tensors; for example turn toward the body spot, walk, fire when the spot is centred, reload when the magazine is empty), **random** (logits from a seeded stream) or **model**. All three return logits and go through the same sampling.

- **Scripted presets**: `scripted:classic` (alias `scripted`), `hesitant`, `overcorrector`, `tagger`, `camper`, `parkour`. Each is a set of 22 `ScriptedKnobs` with inclusive bounds (`bot/preset.rs`); knobs can be overridden per actor (`bot_set_knobs`, a strict flat JSON object of numbers). Per-episode jitter draws each knob within its preset's `jitter_ranges()`.
- **Search memory** (`bot/search.rs`): with nothing seen, heard or felt, a scripted bot steers toward a waypoint chosen from a coverage map built by dead-reckoning its own velocity and heading features (spawn facing first, then the least-covered nearby area). It never reads the opponent's position or the map.
- **Tagger**: tags instead of shooting; after five tags it plays classic. Any death ends a Tag round (tags and modes reset, pending fire dropped; senses kept).

### Implementation

`crates/sim/src/bot` (`sim::bot`), shared by every target: `features` (state vector and vision decode; `STATE_FEATURES` holds each feature's name, unit, divisor and clip), `senses` (hearing and damage direction), `action` (look bins, decode and sampling), `policy` (scripted and random) and `Bot`, which owns one actor's sensor, senses, sampler (stream `Policy`) and schedule. A bot drives an actor whose world controller is `External`; `WorldConfig::opponent` makes the opponent slot external. Per tick: `Bot::capture` (and `submit` for a model), then `bot::step_world`. `Bot::last_action` is the latest sampled action (`action::Sampled`). Colliding (state 12) is wall contact. A `PolicySource::External` bot reports `first_of_life` on the first capture after a reset so the model zeroes its memory.

Browser model bot (`client/src/model.ts`): Settings → Opponent → "Bot · trained model (ONNX)" and Load model… (pick `manifest.json` and the `.onnx` from an export folder, or drop both on the page). The v5 reader also accepts v4 model manifests because all match inputs are unchanged. Otherwise the manifest is refused unless `contracts` equal the game's (`observation_format`, `state_layout`, `action_layout`, `policy_contract`, all in the layout descriptor), the five tensors have the contract's names, dtype and shapes, `hidden_size` is 256 and captures are every 3 ticks; `training` is informational. ONNX Runtime Web (WASM backend, one thread, proxied to a worker, loaded on first use) runs the model. The bot is an `external` policy in the adapter: after each step, if it awaits the capture of the tick just stepped, the page copies `bot_vision`/`bot_state`, runs the model with the last committed hidden state (zero when `first_of_life`) and calls `bot_submit`; the hidden output is committed only when the submission is accepted. An answer that arrives after the bot's next capture is dropped. A world reset or model change discards answers in flight. The last loaded model is saved in IndexedDB and restored on reload. Recordings list a model bot under `agents` (`policy: "external"`, `model_id`) and not under `bots`, so `replay verify` applies its recorded commands instead of re-running it.

Browser adapter: `Sim.bot_add(actor, policy, temperature, reaction_ticks)` on an external actor, `bot_remove`, `bot_set_policy`, `bot_configure`, `bot_info` (JSON) and `bot_submit` for an external policy. `step` captures and overwrites bot actors' command slots (their assist is zeroed) and calls `after_step`. `commands_ptr/len` hold the commands actually stepped, `bot_planes_ptr`, `bot_vision_ptr` and `bot_state_ptr` the latest capture. Snapshots and respawns reset bots. Recordings with bots store every actor's command row, `opponent: "external"` and `bots: [{actor, policy, temperature, reaction_ticks}]`; `replay verify` and `parity.mjs` re-run the bots and require identical commands.

## Training environment

`crates/arena-env` (`arena_env` in Python). A `VecEnv` runs `worlds` independent episodes on a thread pool. Every world has exactly two actor slots (`actors`: policy `external`, `scripted[:preset]` or `random`, a temperature, optional `knobs` and `jitter`; validation refuses any other count); slot `s = world × 2 + actor`. `map.profile` (`standard`/`training`), `map.size_weights` (shorter side < 36, 36–51, ≥ 52 m) and `map.pair_mode` choose maps. Everything derives from the root `seed` and is identical whatever the thread count.

- **Scenarios** (`sim-0.7.0`). See `trainer/README.md` for the TOML schema. `env.scenarios` mixes move_goal, navigate_goal, explore, dummy, bot and match by weight. `set_scenario_weights` replaces future draws. Solo episodes have a single pawn and no decisions for slot 1. The dummy's controller runs in the sim. Only matches use league opponents. Goal rewards use horizontal arrival within 1 m and a reverse flood over the directed 0.5 m walk grid. Each new target starts its own potential. The sensor is the only way the policy sees a goal.
- **Default episodes are matches** of `match_seconds` (rounded up to whole decision periods; the v3 pool and league use 60 s and a 5-kill limit, where classic bots meet on every surveyed map). Each episode draws a world seed (below 2^53), a map seed (unless `map.seed` is fixed) and a side (`map.side`: `A`, `B` or `random`), applies `tuning` overrides, then jitters each `jitter.params` value by a factor uniform in `[1 − fraction, 1 + fraction]` (default list: speeds, jump height, slide boost, fire rate, damage, reload time, spread, bloom, recoil; never values that change what an input means). A world whose match ends reports `done` and starts its next episode in the same step.
- **A step is one decision period** (three ticks). Logits of slots that were `valid` after the previous step are submitted and sampled, three ticks run, then every bot captures. Outputs, slot-major: `vision` f32 `[S,10,96,96]` and `state` f32 `[S,76]` (valid rows only), `valid` (external and alive: answer it next step), `first` (first observation of a life: zero the GRU state), `reward` (earned since the slot's previous valid observation, delivered with the next valid observation or with `done`), `done`, `acted`, the sampled action (`act_move` f32 `[S,2]` before the unit-disk clamp, `act_look` i32 `[S,2]` bins, `act_buttons` u8 `[S,6]`, `act_marker` u8 `[S]`) and `diag` f32 `[S,4]` (nearest opponent's chest from the eye in the yaw frame: right, up, forward, and alive; diagnostics only, never a policy input).
- **Scoring an action** (PPO): with temperature T, move ~ Normal(tanh(mean), (T · exp(clamp(log spread, −5, 0.5)))²) per axis before the clamp; each look axis ~ softmax(logits / T); each button ~ Bernoulli(sigmoid(logit / T)). `action::Sampled` in `sim::bot` is the reference.
- **Rewards**: per actor, weights on kill, death, damage dealt and taken (per hit point), hit, headshot, shot fired, second alive and pickup. Default "fragger": kill 1, damage dealt 0.005.
- **Assignments**: `queue_policy(world, actor, …, assignment_id)` replaces a slot from that world's next episode. IDs are tracked per actor slot (`assignment_ids`, `[worlds, actors]` in Python); `assignment_id` is actor 1's, which the league uses.
- **Logs and recordings**: `take_episodes` gives per-actor stats and each actor's policy source and temperature (`policies`) per finished episode. The viewer and native replay apply `scenario_setup` after constructing the base world, including on rewind. Room setups replace the arena. Commands and actor counts include only spawned pawns. `record_next(world, meta)` records that world's next episode as an `fps-recording-v1` file: every actor's command per tick, `opponent: "external"`, `bots` (the in-sim actors, which `replay verify` re-runs), `agents` (every actor's policy source), the full tuning, `mapgen_version`, `policy_contract`, the episode's stats and `meta` under `training`.
- **Python**: `ArenaEnv(config)` allocates the output arrays once; Rust writes into them with the GIL released, so `reset` and `step` return the same arrays every call. `spec` holds the contract numbers, look bins, the state feature table (`STATE_FEATURES`) and the sensor constants for the run manifest.

**Trainer** (`trainer/fps_trainer`, Python 3.12, CUDA PyTorch): recurrent PPO, run from a TOML config (`python -m fps_trainer.train configs/fragger.toml`; `--resume <run folder>`).

- **Network** (`model.py`): CNN over vision (8×8/4, 4×4/2, 3×3/1 to 256) and an MLP over state (128), fused to 256, a GRU cell of 256, then logits [64] and a training-only value head. `score` gives the log-probability and entropy of sampled actions under the distribution above; `scripts/check_sampling.py` checks it against what Rust samples.
- **Rollouts**: a [steps, learner slots] grid on the GPU (vision stored as its observation bytes, decoded exactly on the GPU). A slot without an observation in a step is masked and its GRU state held; `first` zeroes it. Each transition's reward is what arrives with that slot's next valid observation or `done`; `done` is terminal. GAE runs over each slot's own valid steps. A slot dead at the end of a rollout bootstraps from its last value, and reward it is still owed is dropped.
- **Update**: minibatches are whole slot sequences (the rollout is the BPTT window), clipped policy and value losses, entropy bonus, early stop on approximate KL. A run started with `--init` (BC weights) first trains only the value head for `ppo.critic_warmup_iters` iterations, without advancing the shaping and anchor fades.
- **Opponents**: every external actor learns; every other actor draws from `[[opponents]]` (scripted or random, temperature, weight) after each match, from the world's next match on.
- **Run folder** `trainer/runs/<name>-<time>/`: `run.json`, `metrics.jsonl`, `checkpoints/`, `export/<model_id>/` (ONNX opset 18 and `manifest.json`, checked against PyTorch with ONNX Runtime) and `episodes/`. A sample episode is requested every `record.every` iterations and at each checkpoint; it is that world's next match, so it shows the policy as it changes over the next `match_seconds × 20 / rollout_steps` iterations. Its name `it<N>_w<world>_e<episode>.json` gives the iteration that asked for it.
- **Manifest**: the fields of "Manifest" above; `vision_channels` and `state_features` are tables (index, name, source or unit, decode or divisor, clip); `action` also gives the logit layout and button order. The exported graph is `ExportPolicy` (the GRU written out in plain ops).

## Backend and verification

Serve on localhost or HTTPS. Pin ONNX Runtime Web and serve matching WASM assets locally. In a dedicated worker, use the WebGPU entry point and try session creation plus real inference. On unavailable adapter, initialization failure, device loss or inference error, release the failed session and switch once to single-threaded WASM. Retry the latest valid observation from the last committed state. Commit memory once per accepted decision. Surface failures if both paths fail. Provide auto, forced WASM and diagnostic WebGPU modes. Report mixed operator execution when detected.

- **Byte accuracy** — Round-trip all 256 flag combinations, test mixed bits at edges, confirm a hidden opponent produces zero opponent pixels and verify motion direction with a known camera move.
- **Parity** — Replay a short sequence with identical initial memory. Compare raw actions and hidden values with a starting absolute tolerance of 0.001 per step using the same incoming state. Report accumulated drift separately.
- **Recovery** — Simulate missing WebGPU, a mid-match provider failure, slow inference and respawn during an outstanding request. Verify responsive rendering and correct memory ownership.
- **Performance** — After warm-up, run the same 60-second path with the bot disabled, capture only, WASM and WebGPU. Record frame-time p50/p95, readback delay, decoding time, inference time, capture-to-action age, decisions/sec and drops. Aim for 60 FPS and 20 decisions/sec with p95 action age under 100 ms. Report actual measurements. A small model may run faster on WASM.

## Implementation references

- [Rust and WebAssembly bindings](https://rustwasm.github.io/docs/wasm-bindgen/)
- [Rust WebAssembly target](https://doc.rust-lang.org/rustc/platform-support/wasm32-unknown-unknown.html)

- [WebGL 2 buffer readback](https://developer.mozilla.org/en-US/docs/Web/API/WebGL2RenderingContext/getBufferSubData)
- [WebGL 2 multiple render targets](https://developer.mozilla.org/en-US/docs/Web/API/WebGL2RenderingContext/drawBuffers)
- [ONNX Runtime Web setup](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
- [WebGPU execution and GPU tensors](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)

## Game specification

How the game behaves today. The code in this repository is the source of truth; update this section when behaviour changes. Numbers are tuning defaults (`crates/sim/src/tuning.rs`). This section does not override the browser and recording contracts above.

### Movement (`crates/sim/src/pawn.rs`, `body.rs`)

| Feature | Behaviour |
|---|---|
| Walk / sprint / crouch | 5.0 / 7.5 / 2.6 m/s. Accel 70, decel 55, air accel 14 m/s². ADS multiplies speed by 0.6 |
| Sprint rules | Needs forward input ≥ 0.5 and to be on the floor. Blocked by crouch, ADS, firing and slide. Carries through a jump |
| Crouch sprint | Crouch plus sprint moves at 5.0 m/s, with the same forward, floor, ADS, firing and slide gates |
| Slide | Starts from a crouch press while sprinting at ≥ 5.5 m/s, or crouch held on landing after leaving the floor at a sprint. +3 m/s boost (cap 11), friction 7, steerable, at most 1 s, 0.4 s cooldown. Ends on low speed, timeout, releasing crouch, or 0.15 s airborne |
| Jump | Separate rise (0.33 s) and fall (0.28 s) times, 1.1 m height, 0.1 s coyote time, 0.12 s jump buffer. A slide-jump keeps horizontal speed |
| Traversal trigger | Vault, mantle and climb share the jump input (no new button). The pawn tries a traversal when a jump press is buffered (on the floor, or a fresh press in the air, so a press near a ledge mid-jump grabs it), or while jump has been held for at least `traversal_hold_time` (0.2 s). A quick tap released earlier never grabs, so jumping at a wall stays a jump. Not while pulling back (move.y ≤ -0.3). If nothing is found, the press is an ordinary jump |
| Traversal detection | Geometry only (`crates/sim/src/traversal.rs`). Forward rays from 0.15 to 2.2 m above the feet find the nearest near-vertical face within `0.4 + traversal_reach` (0.6) m, plus 0.1 s of forward speed. The face must be within `traversal_max_angle` (50°) of the view. A down ray 0.1 m inside the edge finds the top. Rays along the top measure its depth. Height is measured from the current feet, so a jump or a raised floor extends the reach. Boxes with `no_mantle` are never used |
| Vault | Top 0.35–1.2 m above the feet and at most `vault_max_depth` (0.5 m) deep: thin rails, not 1 m walls. 0.35 s over the top, then a fall on the far side, keeping forward speed (at least 5 m/s) |
| Mantle / climb | A walkable top with room for the capsule 0.55 m past the edge (standing, or crouched if only that fits). Up to 1.6 m above the feet it is a mantle (0.45 s); up to 2.2 m it is a climb (0.8 s). It ends on the floor, moving on at up to 5 m/s only as far as forward input asks |
| Traversal motion | Physics is suspended and the capsule follows a path: it rises to 0.06 m above the top while closing to just short of the face, then crosses. The path is collision-checked (with 0.03 m of side slack) when planned and on every tick. If it becomes blocked (another pawn), the pawn drops into free fall. Look stays free and damage applies. No firing or ADS, it can't be cancelled, and move states are `vault`/`mantle`/`climb`. Every threshold, reach and duration is a tuning value (Dev → Traversal) |
| Air control | Steers without removing existing momentum |
| Crouch | Height 1.8 → 1.1 m with a visual "squish". In the air the legs tuck up, so crouch-jumps clear more. Standing is blocked when there is no headroom |
| Collision | Capsule, radius 0.4. Floor snap 0.35 m, max floor angle 46°. Pawns collide with each other |

### Camera and viewmodel (`client/src/camera.ts`, `viewmodel.ts`)

- Look is applied every rendered frame. The camera follows the interpolated 60 Hz body.
- Pitch is limited to ±89°.
- The FOV setting (default 90) is horizontal at 16:9 and converted to vertical (wider screens see more). Sprint adds 6 and slide adds 10, each scaled by 0.6. ADS multiplies by 0.72.
- Eye height smoothing, spring-damped landing dip, head bob. A traversal start adds a small dip and a downward nod (visual only), scaled by `traversal_cam_scale`.
- Placeholder box gun with hip/ADS blend, look sway, move bob, fire kick, muzzle flash, sprint tilt, slide cant, reload dip, lowered during traversal.

### Weapon and combat (`crates/sim/src/weapon.rs`, `world.rs`)

- One full-auto hitscan rifle: 600 RPM, 20 damage, 2× headshot, 30-round magazine, 150 reserve, 1.8 s reload, 200 m range.
- Reload by button, or automatically on a trigger pull with an empty magazine. No firing while sprinting, sliding, traversing or reloading.
- Spread: hip 1.2°, ADS 0.15°, plus movement (1.5°), airborne (3°) and bloom (0.25° per shot, max 2.5°).
- Recoil: 0.55° pitch, ±0.25° yaw. 60% returns on its own and 40% stays in your aim.
- Separate body (capsule) and head (sphere) hitboxes. Shots hit the world and hitboxes, never movement capsules.
- Health 100, death, respawn after 2 s with ammo refilled.
- Sounds for bot hearing: gunshots, and sprint and walk footsteps (see "Hearing" in the policy contract). Crouched movement is silent.
- Tracers and fading impact marks.

### Input layer (the part the bot depends on)

A pawn acts **only** on the `InputState` it is given once per 60 Hz tick.

| # | Field | Range |
|---|---|---|
| 0–1 | `move.x`, `move.y` (strafe, forward) | [-1, 1], length ≤ 1 |
| 2–3 | `look.x`, `look.y` (turn rate) | [-1, 1], fraction of 1080°/s |
| 4–9 | `fire, ads, jump, crouch, sprint, reload` | held state, not edges (jump also drives vault, mantle and climb) |

- `look_assist` is stored separately from human intent. It is not one of the 10 floats.
- Mouse movement faster than the maximum turn rate is clipped, so a human can't exceed what a bot can output.
- Sources that exist: **human** (keyboard/mouse and gamepad), **scripted** (static, strafe, strafe-crouch, strafe-jump) and **replay**. **Bots** (`sim::bot`) drive external actors through the same command path. On generated maps actor 1 is the opponent slot: scripted strafe by default (`world::opponent_controller()`), or external when `WorldConfig::opponent` says so, so a bot can drive it.

### Controller support and aim assist

- Radial deadzones, response curve, separate pitch rate, click-to-latch sprint.
- Aim assist (controller only) slows the stick near a target, tracks the target's angular movement and pulls toward the chest.
- It is limited by line of sight, distance (45 m, falloff from 20 m), stick input, a 120°/s cap, and a 1.3× strength while aiming.

### Level (`crates/sim/src/level.rs`, `mapgen.rs`, `pickup.rs`)

A world is built from a `MapSpec` (`WorldConfig.map`): the playground or a generated map. The map seed is separate from the world seed (which still drives weapon spread and scripts).

**Playground (`arena_v1`, the launch default)**

- A 40 × 40 m arena with 5 m walls, built in code from boxes.
- Cover: low wall, jumpable crate, tall wall, side wall, crawlspace (1.25 m clearance), raised platform with a 10° ramp.
- Traversal corner (right rear, x 14–18, approached along +x): a 0.9 × 0.2 m rail at z 18 (vault), a 1.5 m ledge at z 14.5 (mantle), a 2.0 m block at z 11 (climb), a 1 m step in front of a 2.6 m wall at z 7 (out of reach from the floor, a mantle from the step) and a 1.5 m block at z 3 marked `no_mantle`.
- The outer walls are `no_mantle`.
- Player spawn at (0, 0.05, 14). Five orange dummies, one or more per scripted mode. They don't shoot.
- Three ammo crates that refill the reserve and reappear after 10 s.

**Generated 1v1 arenas (`gen_v3:<profile>:<map seed hex>`)**

- `mapgen::generate(map_seed)` is deterministic per seed and `MAPGEN_VERSION` (0.25 m grid, fixed ramp angles, the `MapGen` RNG stream, `libm`), identical on native and WASM.
- Walled arena, profile `standard` 40–80 m per side or `training` 20–80 m (depth, the spawn axis, ≥ width), symmetric by 180° rotation or a mirror across z = 0 (chosen per seed). Small maps (through 32 m) use only pillars and walls; mesas, tiers and bridges unlock at 36, 44 and 52 m. The world seed and pair mode never change geometry.
- Kit: low walls (1 m), vault rails (0.9 m high, 0.2 m thick, 2–5 m long), crates (1.25 m), full walls (2.5 m), pillars (3 m), platforms 0.75–1.5 m each with a 10/15/20° ramp (about 80 % of maps), a crawlspace with crouch_height + 0.15 clearance (about 70 %), an optional centre feature, symmetric ammo pairs plus an optional centre crate.
- Every map passes validation: no spawn-to-spawn sightline (standing and crouched eyes, ±0.5 m fan), a 2 m clear radius and cover ≥ 1 m within 6 m of each spawn, at most 30 % open eye-height lanes along the spawn axis, and spawns and pickups reachable from both spawns on a 0.5 m walk grid (ramps, jumps up to 0.9 m, drops, crouch-only cells). Up to 32 attempts, then a fixed valid fallback layout.
- **Spawn candidates**: 6–16 starts stored as symmetric twins (`i`, `i ^ 1`), each with 2 m clearance, cover ≥ 1 m nearby and 6 m from pickups. **Pairs** are candidate pairs at least max(10 m, 45 % of the diagonal) apart with no sightline between any eye fan. A level needs ≥ 2 pairs including a mirrored one (`Level::check_spawns`, run by `World::try_new`).
- **Starts**: the world filters pairs by `pair_mode` (`mirrored` or `any`) and draws one from the `Spawn` stream (6, actor 0, keyed by tick); the player takes side A or B, actor 1 (the opponent slot) the other end.
- **Respawn** (after 2 s), hidden-first: both dead → a fresh pair; one dead → the mirror of its last start if the living opponent can't see it, else a hidden candidate from the `Spawn` stream, else the farthest clear candidate; with no living opponent the last start is kept. Rounds only change via New Map or the map settings.
- The character body never steps up: anything above a ramp needs a jump. Validation ignores traversal, so every map is still reachable without it. Outer walls are `no_mantle`; all cover can be traversed.
- `replay mapgen --seed S` prints a map and its ASCII top view; `--count N --start S` sweeps seeds.

**Look:** flat colours, hemisphere-plus-sun light, faint world-space grid, distance fog. No textures or shadows.

### UI and tools

- **HUD:** crosshair sized to the real spread cone, hitmarkers (white, yellow for headshot, red for kill), ammo, reload bar, health, damage vignette, REC indicator, toasts, death message, debug readout (F3).
- **Menus:** pause, click-to-play, automatic pause on focus or pointer-lock loss, settings, controls rebinding.
- **Settings (saved):** FOV, mouse/stick/ADS sensitivity, invert Y, crouch hold/toggle, aim assist, debug readout, deadzones, stick curve, raw mouse input, live adjust.
- **Map (Settings, saved):** mode Playground / Procedural, seed (shown, typeable as decimal or 0x hex), side A / B / Random, New Map (random seed, new round, play). Locked while recording. A reload restores the last procedural map. The pause menu shows the current map id, seed and side.
- **Dev panel (F1):** live sliders for every tuning value, named presets, copy as JSON, record button, respawn dummies, snapshot/restore/hash, bot vision view.
- **Recording:** F5 or the dev panel records an `fps-recording-v1` replay on the current map (see `DECISIONS.md`). The recording stores `map` (`{"kind":"generated","map_seed":"<decimal>","side":"A"}`, absent = arena) and `level_id`; `replay verify` rebuilds that map and refuses a recording whose level id this build would not reproduce.
- **Episode viewer** (`client/src/viewer.ts`): pause menu → Watch episode…, or drop a file on the page. Opens any `fps-recording-v1` file (a training episode or a game recording) and plays it by stepping the sim with the recorded commands (bots are not re-run). It refuses a file whose `sim_version` or map generator (`mapgen_version`, or the `level_id` prefix) differs from the game's, or whose rebuilt level id or actor count differs; the state hash is checked every tick and the panel shows the first tick that differs. Controls: play/pause, timeline seek (backwards rebuilds the world and fast-forwards), speed 0.25–16×, single ticks, cameras Chase (orbit by dragging, zoom with the wheel), Eyes (the actor's first-person view, viewmodel, HUD and bot vision panel) and Free (WASD, Q/E, Shift, drag to look), followed actor, name tags, live kills and deaths. Tuning, map, recording, snapshots and respawns are locked while it is open. The layout descriptor carries `mapgen_version` and `policy_contract` for these checks.
- **Testing:** self-damage key (K).

Controls and rebinding are listed in `docs/archive/browser.md`.

## Credits

Jump timing model, coyote time and jump buffering from Chaff Games' Godot 4 FPS Template (MIT).
