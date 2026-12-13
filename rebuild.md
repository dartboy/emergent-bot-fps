# rebuild.md · Rust and WebAssembly browser FPS

**Build a local, single-player browser port of the Godot prototype.** Preserve the player controller and arena, collect demonstrations for an external trainer, and run a neural opponent on the player's machine. This is the implementation plan for the rebuild and supersedes the two earlier bot plans.

Multiplayer is deferred. Leave servers, sockets, packet formats, remote players, prediction and reconciliation outside this build. Keep training external as well. The native target in this phase is a local test and replay executable. Python bindings, training infrastructure and self-play can follow separately.

## Architecture at a glance

| Owner | Responsibilities |
| --- | --- |
| Rust simulation | Own the world, collision, movement, game rules, seeded randomness, actor IDs, tuning, snapshots and physical observations. Advance exactly one 60 Hz tick per call. |
| Rust observation module | Generate compact visual inputs from read-only scene snapshots. Compile the same sensor for native tests and browser WASM. |
| Rust WASM adapter | Expose a small batched API through wasm-bindgen. Convert browser inputs and expose explicitly packed buffers. |
| TypeScript + Vite | Own browser time, input devices, UI, saved settings, model selection, recordings and worker lifecycle. |
| WebGL 2 + GLSL | Render the interpolated player view and provide a comparison path for bot vision. |
| ONNX Runtime Web worker | Decode observations and run a recurrent policy at 20 Hz. Try WebGPU, with CPU WASM fallback. |
| External trainer | Consume exported sessions and return an ONNX model and manifest. This document defines the exchange format. |

The Rust simulation WASM and ONNX Runtime WASM are independent binaries. The former runs every match, including when inference uses WebGPU. A player can launch the arena, play against scripted opponents and record data without loading either an ONNX model or the inference runtime.

## Suggested repository layout

| Path | Contents |
| --- | --- |
| crates/sim | Plain Rust library with math, level, pawn, collision, input, world, replay and snapshot modules |
| crates/vision | Software rasterizer and packing tests, reading scene data from sim |
| crates/browser | wasm-bindgen adapter using sim and vision |
| crates/replay | Small native runner for input traces, checkpoint comparisons and timing |
| client/src | TypeScript shell, WebGL renderer, inputs, recorder, UI and inference worker |
| fixtures | Versioned reference traces, sensor scenes, example manifest and tiny ONNX integration fixture |

Start with a Cargo workspace and a Vite client. Keep browser imports confined to the adapter and client. Compile the adapter for wasm32-unknown-unknown with matching wasm-bindgen tooling. Provide one development command and one release build command that rebuild the WASM package before bundling. Commit lockfiles. Keep the original Godot project runnable for comparison.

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

1. **Baseline.** Inspect the Godot sources in the appendix. Export tuning defaults, ranges and steps. Capture per-tick traces for walking, sliding, jumping, air control, crouch clearance, ramp traversal, camera and respawn. Treat the supplied smoke numbers as reference measurements.
2. **Headless Rust.** Reproduce the fixed arena and five scripted dummies. Implement capsule collision against oriented boxes, slope handling, floor snap and headroom tests. Pass same-build replay, snapshot restore and independent-world tests. Document residual differences from Godot.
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

Keep responsive per-frame mouse preview. Accumulate and clamp the tick command, commit it once and avoid applying preview rotation twice. Preserve the original pitch sign and document it in the schema. Store gamepad look assist separately from intent. Replays apply recorded assistance exactly once. Neural input bypasses gamepad assistance. Use one edge detector for all sources. Verify crouch-toggle behaviour against the reference before changing the unused jump hook.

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

- Record human observations with the same sensor renderer, projection rules and preprocessing as the bot, from the demonstrator's viewpoint. Use a fixed 96 × 96 sensor projection for v1 and record its exact FOV independently of display effects. Include ADS state. Preserve the entire 60 Hz intent stream.
- For an initial 20 Hz imitation dataset, pair the pre-action observation at t with mean movement/look rates over t through t+2 and button occupancy per tick. Preserve brief presses in the raw data. A proposed held-action target uses any press for jump/reload and majority occupancy for other buttons. Flag short taps and release/repress patterns that a held action cannot reproduce. Discard partial windows across resets or gaps. Keep sequences ordered and split evaluation by session.
- Earlier Godot JSONL mixes post-look and pre-move state and lacks visual observations. Treat it as reference material. Require verified reconstruction before using it for imitation.
- At 20 Hz one view produces about 84.4 MiB per minute before compression. Stream bounded chunks to browser storage or downloadable segments. Surface dropped samples, storage failures and incomplete sessions. Never silently relabel a missing frame. Flush on stop and preserve completed chunks.
- Verify alignment by changing only the current look command in a replay. The current image and state must match, while the next pose must differ. Compare same-build state hashes under identical inputs, seeds and tuning. Cross-engine parity uses measured tolerances.

## Observation format v2

v2 differs from v1 only in byte 7: the reserved B.a byte now carries object-class bits (bit 0 = ammo pickup), and pickups set the interactable flag. Sensor-only pickups never block shots or movement.

Render a 96 × 96 perspective view from the observed actor’s eye. Start with a fixed 90° vertical sensor FOV, square aspect and identical clipping planes across backends. Both paths produce the same two RGBA8 planes. For the WebGL benchmark use one framebuffer with two linear RGBA8 colour attachments, drawBuffers and a shared depth attachment. Write both outputs in one fragment pass. Use depth testing, opaque writes, no blending, dithering, MSAA, sRGB conversion or post-processing. Sample data textures with nearest filtering.

| Byte | Attachment | Meaning |
| --- | --- | --- |
| 0 | A.r | Proximity = 5 / (5 + distance in metres), zero for sky |
| 1–3 | A.gba | Geometric surface normal along bot right, world up and bot backward, using yaw only |
| 4–5 | B.rg | Screen displacement X right, Y down, since previous observation |
| 6 | B.b | Flags in bit order 0–7 below |
| 7 | B.a | Object class bits: 0 ammo pickup; others reserved, clear to zero (v1: reserved) |

Store attachments as two contiguous 36,864-byte planes, RGBA interleaved within each. Total 72 KiB per observation, about 1.47 MB/s at 20 Hz. Flip WebGL rows once to top-left origin. Round proximity times 255. Encode signed values as round(127 × clamp(value, −1, 1)) + 128. Divide displacement in pixels by 32 before encoding. Use 128 for zero motion. Clear background normals to encoded zero.

Compute motion by projecting the same surface point with current and previous observation camera and object transforms. Start with rigid objects. Zero motion on reset, newly spawned objects or invalid previous projection. This estimates geometric motion and can be unreliable at disocclusions.

**Flag bits** from least to most significant are opponent, interactable, walkable, hazard, destructible, moving, friendly and climbable. Only visible fragments contribute. A moving opponent encodes as 33. Decode each enabled flag as (byte >> bit) & 1. Keep walkability available for experiments and exclude it from the first model so slope traversal can be learned.

## Tick and transfer contract

The Rust sensor writes both planes into reusable byte storage. Copy the finished buffer once into a transferable pool for the worker. Only the WebGL path needs a readback ring. Apply the scheduling rules to both paths.

- At capture, freeze episode ID, tick, camera, physical state and previous applied controls together. Associate the snapshot with both image planes. Never pair delayed pixels with the latest simulation state.
- WebGL only — use a three-slot PIXEL_PACK_BUFFER ring. For each attachment select readBuffer and issue readPixels with RGBA, UNSIGNED_BYTE and the corresponding byte offset. Insert a fence after both reads and flush. Poll clientWaitSync with zero timeout on later frames. Call getBufferSubData only after completion. Handle failed fences and release resources.
- Transfer pooled ArrayBuffers to the worker and return them for reuse. Keep one inference in flight and at most one newer pending snapshot. Replace stale pending work, count drops and report tick gaps. Skip capture if the ring is full. Never block rendering for inference.
- Apply the newest valid action on the next simulation tick. Hold movement and look rates between decisions. Hold all six buttons and let the pawn derive edges once per tick. Neutralize controls after 250 ms without a fresh result. Reject stale episode IDs and out-of-order results. Clear hidden state, prior transforms and controls on respawn.

## External policy contract v1

Ship an ONNX file plus a JSON manifest. Validate names, dtypes, dimensions, feature order, projection, normalization constants, action mapping and version before enabling the bot. Use float32 batch-one tensors. Export a single recurrent step. The offline trainer owns model design and weight updates.

| Tensor | Shape | Contents |
| --- | --- | --- |
| vision | [1,8,96,96] | Proximity, three normals, two flow values, opponent and interactable masks, in that order |
| state | [1,32] | Self features listed below, all known at capture time |
| hidden_in | [1,128] | Last committed GRU state, initially zero |
| action | [1,10] | Four signed axes and six button probabilities in InputState order |
| hidden_out | [1,128] | Updated recurrent state |

State indices 0–2 are local velocity, 3 pitch, 4–5 previous committed yaw and pitch deltas, 6–10 grounded/crouched/sprinting/sliding/colliding, 11 health, 12–13 magazine and reserve fractions, 14 reload remaining, 15 cooldown remaining, 16 ADS blend, 17 bloom, 18–19 slide remaining and cooldown, 20 time since previous observation, 21 damage received since previous observation, 22–31 previous tick's applied InputState. Zero history on reset. Record raw values plus exact divisors and clipping rules in the manifest. Use the same scales in the external reader and runtime.

Suggested fixture architecture uses a spatial CNN producing 128 values, a 32-value state encoder and a 128-unit GRU. If recurrent operators cause backend incompatibility, export equivalent primitive operations and verify outputs. Threshold buttons at 0.5, constrain movement length and look, reject nonfinite values. Each actor owns its own hidden state. Keep a CPU copy for failover. Invalidate pending results on pause, model change or respawn. On model change reset memory.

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

## Godot parity checklist and source map

The following reference details come from the supplied Godot handoff. Verify them against the project before sign-off. They describe the baseline and do not override the browser and recording contracts above.

### 1.1 Movement (`scripts/pawn/bean_pawn.gd`)

| Feature | Behaviour |
|---|---|
| Walk / sprint / crouch | 5.0 / 7.5 / 2.6 m/s. Accel 70, decel 55, air accel 14 m/s² |
| Sprint rules | Needs forward input ≥ 0.5 and to be on the floor. Blocked by crouch, ADS, firing and slide. Carries through a jump |
| Slide | Crouch pressed while sprinting at ≥ 5.5 m/s. +3 m/s boost (cap 11), friction 7, steerable, at most 1 s, 0.4 s cooldown. Ends on low speed, timeout, releasing crouch, or 0.15 s airborne |
| Jump | Separate rise (0.33 s) and fall (0.28 s) times, 1.1 m height, 0.1 s coyote time, 0.12 s jump buffer. A slide-jump keeps horizontal speed |
| Air control | Steers without removing existing momentum |
| Crouch | Height 1.8 → 1.1 m with a visual "squish". In the air the legs tuck up, so crouch-jumps clear more. Standing is blocked when there is no headroom |
| Collision | Capsule, radius 0.4. Floor snap 0.35 m, max floor angle 46° |

### 1.2 Camera and viewmodel (`scripts/player/`)

- Look is applied every rendered frame. The camera follows the interpolated 60 Hz body.
- Pitch is limited to ±89°.
- The FOV setting is horizontal at 16:9 and converted to vertical (wider screens see more). Sprint adds 6 and slide adds 10, each scaled by 0.6. ADS multiplies by 0.72.
- Eye height smoothing, spring-damped landing dip, head bob.
- Gun model with hip/ADS blend, look sway, move bob, fire kick, muzzle flash and light, sprint tilt, slide cant, reload dip.

### 1.3 Weapon and combat (`scripts/combat/`)

- One full-auto hitscan rifle: 600 RPM, 20 damage, 2× headshot, 30-round magazine, 150 reserve, 1.8 s reload, 200 m range.
- Reload by button, or automatically on a trigger pull with an empty magazine. No firing while sprinting, sliding or reloading.
- Spread: hip 1.2°, ADS 0.15°, plus movement (1.5°), airborne (3°) and bloom (0.25° per shot, max 2.5°).
- Recoil: 0.55° pitch, ±0.25° yaw. 60% returns on its own and 40% stays in your aim.
- Separate body (capsule) and head (sphere) hitboxes. Shots hit the world and hitboxes, never movement capsules.
- Health (100), death, respawn after 2 s with ammo refilled.
- Tracers and fading impact marks.

### 1.4 Input layer (the part the bot depends on)

A pawn acts **only** on the `InputState` returned by its `InputSource`, once per 60 Hz tick.

| # | Field | Range |
|---|---|---|
| 0–1 | `move.x`, `move.y` (strafe, forward) | [-1, 1], length ≤ 1 |
| 2–3 | `look.x`, `look.y` (turn rate) | [-1, 1], fraction of 1080°/s |
| 4–9 | `fire, ads, jump, crouch, sprint, reload` | held state, not edges |

- `look_assist` is stored separately from human intent. It is not one of the 10 floats.
- Mouse movement faster than the maximum turn rate is clipped, so a human can't exceed what a bot can output.
- Sources that exist: **human** (keyboard/mouse and gamepad) and **scripted** (static, strafe, strafe-crouch, strafe-jump).
- A **replay** source and a **bot** source do not exist yet. `from_dict()` and `from_array()` are ready for them.

### 1.5 Controller support and aim assist

- Radial deadzones, response curve, separate pitch rate, click-to-latch sprint.
- Aim assist (controller only) slows the stick near a target, tracks the target's angular movement and pulls toward the chest.
- It is limited by line of sight, distance (45 m, falloff from 20 m), stick input, a 120°/s cap, and a 1.3× strength while aiming.

### 1.6 Recording

- F5 or the dev panel records JSON Lines: a header (format version, tick rate, tuning, settings), then one line per tick with input and pawn state.
- Desktop saves to `%APPDATA%/Godot/app_userdata/firstPersonPrototype/recordings/`. Web downloads the file.

### 1.7 Level (`scripts/level/level_builder.gd`)

- A 40 × 40 m arena with 5 m walls, built in code from boxes.
- Cover: low wall, jumpable crate, tall wall, side wall, crawlspace (1.25 m clearance), raised platform with a 10° ramp.
- Player spawn at (0, 0.05, 14). Five orange dummies, one or more per scripted mode.
- World-space grid textures, one directional light with shadows, flat ambient light, filmic tonemapping.

### 1.8 UI and tools

- **HUD:** crosshair sized to the real spread cone, hitmarkers (white, yellow for headshot, red for kill), ammo, reload bar, health, damage vignette, REC indicator, toasts, death message, debug readout (F3).
- **Menus:** pause, click-to-play, automatic pause on focus or pointer-lock loss.
- **Settings (saved):** FOV, mouse/stick/ADS sensitivity, invert Y, crouch hold/toggle, aim assist, debug readout, deadzones, stick curve.
- **Dev panel (F1):** live sliders for every tuning value, named presets, copy as JSON, record button, respawn dummies.
- **Testing:** self-damage key (K) and a scripted smoke test (`scripts/dev/autotest.gd`).
- **Web export:** preset configured with threads off.

### Controls

| Action | Keyboard / mouse | Xbox layout |
|---|---|---|
| Move / look | WASD or arrows / mouse | Left / right stick |
| Fire / aim | LMB / RMB | RT / LT |
| Jump / sprint / crouch | Space / Shift / C (Ctrl on desktop) | A / L3 / B or R3 |
| Reload / pause | R / Esc or P | X / Start |
| Dev panel / debug / record / self-damage | F1 or ` / F3 / F5 / K | Back / none |

---

### 3.4 Baseline from the smoke test

| Measure | Value |
|---|---|
| Walk / sprint speed | 5.00 / 7.50 m/s |
| Slide speed at start / later | 9.80 / 6.30 m/s |
| Jump peak | 1.16 m (tuned 1.10) |
| Sprint FOV (vertical, at saved FOV 110) | 81.2° |
| Crouched height under slab | stays 1.10 m |
| Static dummy at 8 m, ADS burst | 6 shots, 5 hits, killed |
| Reload after 6 shots | magazine 30, reserve 144 |

The shot and hit counts depend on unseeded spread and timing, so treat them as approximate. These measurements are coarse. For real parity testing, record per-tick traces in Godot and replay the same inputs in the new engine **before retiring the prototype**.

---

## Appendix: file map

```
scripts/
  main.gd              builds arena, player, dummies, HUD, menus
  autoload/            settings.gd, tuning.gd, game_input.gd
  core/layers.gd       collision masks
  pawn/bean_pawn.gd    body, movement, crouch, slide, hitboxes, respawn
  player/              player.gd (camera), viewmodel.gd
  input/               input_state, input_source, human, scripted, aim_assist, recorder
  combat/              hitscan_weapon, hitbox, health, shot_fx
  level/               level_builder.gd
  ui/                  hud, crosshair, menus, settings_menu, dev_panel, ui_util
  dev/autotest.gd      smoke test
assets/                blasterL.glb, four grid textures
```

Credits (from the README): jump timing model, coyote time and jump buffering from Chaff Games' Godot 4 FPS Template (MIT); Kenney Blaster Kit (CC0, see §3.3 item 7).

The original handoff reports conflicting metadata in blasterL.glb. Verify the asset's provenance before distribution and use a placeholder while unresolved. Preserve applicable credits.
