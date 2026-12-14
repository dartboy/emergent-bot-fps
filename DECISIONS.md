# Build decisions (agreed 2026-12-12)

`rebuild.md` holds the plan and contracts. The code in this repository is the
source of truth for behaviour.

| Topic | Decision |
| --- | --- |
| Scope of first push | Phases 1–3: baseline, headless Rust sim, playable browser build. Vision, recording and ONNX later. |
| Visuals | Flat-shaded minimum: solid colours, simple lighting, no textures or shadows. Placeholder box gun. |
| Input | Keyboard/mouse **and** gamepad (Gamepad API) with deadzones, curve, sprint latch and aim assist in phase 3. |
| Location | `C:\dev\fps-rust` (outside OneDrive). |
| Version control | Local git, no remote. Commit at each phase gate. |
| Toolchain | rustc 1.100.1 (MSVC) with `wasm32-unknown-unknown`; `wasm-bindgen-cli` 0.2.130, so the `wasm-bindgen` crate is pinned to `=0.2.130`; Node 26 + Vite. |

## Behaviour notes

- Pawns collide with each other (`CHARACTERS` mask) and the stand-up headroom check includes other pawns.
- Scripted dummy timing and weapon spread are seeded per world.
- Weapon runs after the pawn each tick, so sprint reads the previous tick's `is_firing` / `is_ads`.
- Mid-air crouch raises the feet (`position.y += old_h - new_h`).
- Look is clamped on the committed tick command at 18°/axis.

## Phase 2 (headless Rust), 2026-12-12

| Topic | Decision |
| --- | --- |
| Workspace | `crates/sim` (library, only dependency `libm`), `crates/replay` (native runner: bench, tuning export, recording checks). `crates/vision` and `crates/browser` come in later phases. |
| Numbers | f64 state. Every transcendental function goes through `libm`, so native and wasm32 builds produce the same bits. Packed buffers for JS can narrow to f32 in the adapter. |
| Collision | Grounded move-and-slide over a motion test (4 × 40 % penetration recovery, exact convex time of impact, contacts within the 0.001 margin). Movement treats box edges as rounded (radius up to 0.04); shots use the exact box. |
| Randomness | SplitMix64 streams per (world seed, kind, actor), version `splitmix64-v1`. Kinds: scripted timing and weapon spread/recoil. |
| Tick order | Respawn timers first, then each pawn in ID order: sample input, look, move, weapon. A pawn's shots see later pawns at their pre-move positions. |
| Commands | Ten f32 per actor in ID order, plus an optional two-float look assist per actor. Scripted actors ignore their slot unless replay override is on. Scripted output is passed through the f32 wire format, so `applied_inputs()` replays exactly. Replay needs the same seed, because weapon spread and recoil draw from the gameplay streams. |
| Snapshots | `World::snapshot()` / `restore()` clone the whole world. `state_hash()` covers tick, seed, tuning and its change log, every pawn field (timers, latches, previous inputs, lifetimes), weapons, controllers and stream state. |
| Respawn | On death tick + round(respawn_time × 60) + 1 (died t30, respawned t151). |
| Every pawn has a weapon | Dummies never press fire. Bots will need weapons. |
| Deferred to phase 3 | Aim assist (computes `look_assist`), camera, viewmodel and FOV effects, frame-look preview, settings, and the native/WASM parity run. |

## Phase 3 (playable browser), 2026-12-12

| Topic | Decision |
| --- | --- |
| Adapter | `crates/browser` (wasm-bindgen `=0.2.130`) exposes one `Sim` object. JS calls `step(commands, assist)` once per tick. State comes back through packed f32 buffers (pawns, events, applied inputs, static boxes), read through views on WASM memory. Their layout is described by `Sim.layout()` (version 1), and the client refuses a layout version it does not know. Views are recreated on every access, so memory growth can't leave stale views behind. |
| Starting tuning | `Sim.with_tuning(seed, json)` creates a world with tuning as its starting configuration. `set_tuning` is a logged change and is part of the state hash, so recordings and parity runs must use the constructor. |
| Aim assist | Lives in `sim::assist` (pure reads of the world) and belongs to the human input source, not the world. Target choice and tracking rate run once per tick (`assist_tick`). Slowdown and correction run per frame (`assist_frame`) against the displayed angles. Corrections accumulate separately and travel as the two-float assist per actor. Line of sight uses level boxes only (`World::line_of_sight`). |
| Time | TypeScript owns time. Whole 1/60 s ticks, at most 5 per frame. Any further backlog is dropped and counted as an overrun, shown in the debug readout. Frame dt is capped at 0.25 s. Pausing clears controls. Resuming resets the accumulator. |
| Look preview | Mouse and stick degrees accumulate per frame (human look clamped to 18° per axis per tick, assist clamped to the remaining room). The camera shows tick pose + accumulated preview. Each tick commits the accumulated total as the normalised look command and zeroes it, so rotation is applied exactly once. The body position is interpolated between the previous and current tick. |
| Rendering | WebGL 2 and one shader: flat colour, a hemisphere-plus-sun light, a faint 1 m world-space grid on level boxes, distance fog. No textures or shadows. Dummies are capsules with a visor. The placeholder box gun is drawn in camera space after a depth clear, so it never clips into walls. There are no dynamic lights, so the muzzle flash casts none. |
| FOV | The settings FOV is horizontal at 16:9 and converted to vertical. Windows narrower than 16:9 keep the 16:9 horizontal FOV instead of losing width. |
| Pointer capture | Click Play to capture. Losing capture, focus or visibility pauses (losing focus only pauses keyboard/mouse play). Esc is not user activation, so Esc only pauses and steps back through menus; P or Play resumes. If capture is refused before ever succeeding (embedded or automated browsers), play continues with drag-to-look. If it is refused after Esc (Chrome's re-lock cooldown), the menu stays open with a hint. |
| Shortcuts | Browser defaults are blocked for F1, F3, F5, Space, arrows, Tab and backquote. Tested in the Chromium pane: F1/F3/F5 reach the game, with no help page, find bar or reload. Every shortcut also has a clickable control: the pause menu has Play, Settings, Dev tuning, Toggle debug readout and Take 25 damage; the dev panel has Record, Respawn dummies, presets, Copy JSON and snapshot/restore/hash. Crouch is C only (Ctrl+W and similar cannot be blocked). |
| Gamepad | Standard mapping. Last-used device switches on button press or axis > 0.35. Start resumes without pointer capture. Button edges are detected by polling once per frame, so a press shorter than one frame can be missed (an API limit). |
| Recordings | `fps-recording-v1` JSON: seed, tuning, the player's ten command floats and two assist floats per tick, and the state hash after every tick. It always starts from a fresh arena (starting a recording resets the world). The dev server saves recordings to `recordings/` (gitignored); production builds download them. This is a replay/parity format; the trainer recording contract comes with the sensor phase. |
| Parity | Both directions are checked by tests. `replay gen-fixture` writes a 3600-tick native recording (shots, hits, kills, jumps, slides, assist), and `client/tests/parity.mjs` reruns it through the WASM build in Node; every tick's hash is identical. A 140-tick browser recording (`fixtures/parity/browser_session_v1.json`) is rerun natively by `cargo test`, also identical. Hashes cover all f64 state, so this is bitwise agreement for these fixtures. |

## Movement, pickups and controls, 2026-12-12 (`sim-0.2.0`, layout v2, observation format v2)

| Topic | Decision |
| --- | --- |
| Sprint-jump slide | A pawn remembers whether it left the floor at a sprint (`sprint_airborne`, set on take-off from a jump or a ledge). Crouch held on the first floor tick then starts a slide, under the usual speed and cooldown gates. A walking jump never qualifies, and neither does a slide-jump (sliding is not sprinting). Crouch pressed after landing still uses the old rule (sprint held). |
| Crouch sprint | New `MoveState::CrouchSprint` (7) and tuning `crouch_sprint_speed` (default 5.0 = walk). Gates mirror sprint: sprint held, forward ≥ threshold, on floor, not sliding, ADS or firing, with crouch held or forced by headroom. |
| Ammo pickups | `sim::pickup`: three static crates in `arena_v1`, world state (`active`, `respawn_tick`) in the state hash. Checked after each pawn's weapon step, in ID order. Collecting sets reserve to `reserve_ammo`, leaves the magazine and any reload alone, and is skipped when the reserve is already full. Respawn after `ammo_pickup_respawn` (default 10 s). Events `PickedUp`, `PickupRespawned`. Pickups never block movement or shots. |
| Sensor | Observation format v2: pickups are drawn by the sensor (nearer than the scene hit wins), flagged INTERACTABLE in B.b, and the AMMO bit (bit 0) goes in B.a, previously reserved zero. |
| Adapter | Layout v2: `crouch_sprinting` pawn flag (bit 9), move state `crouch_sprint`, events 12/13, a pickup buffer (`pickups_ptr/len`, 10 floats each) and `observation_format`. |
| -0 in commands | `InputState::from_array` turns -0 into +0. The browser produced `move_y = -0` with no stick input; JSON writes it as 0, so replays hashed differently. Physics was never affected. |
| Rebinding | Keyboard and mouse only, two slots per action, codes are `KeyboardEvent.code` or `Mouse<n>`; binding steals the code from other actions. Esc stays fixed (browsers own it for pointer lock). Live-adjust keys are ordinary actions. Gamepad stays fixed. |
| Fixtures | `wasm_parity_v1.json` regenerated; `browser_session_v1.json` re-recorded in the browser (180 ticks: sprint, sprint jump into a landing slide, crouch sprint, reload). |

## Source of truth, 2026-12-12

| Topic | Decision |
| --- | --- |
| Behaviour | The Rust sim in this repository is the source of truth for game behaviour. There is no external reference to match, so movement, camera and weapon feel may change freely. |
| When behaviour changes | Bump `SIM_VERSION`, regenerate the parity fixtures and update the game specification in `rebuild.md`. |
| Guards | Determinism, movement and pickup tests, plus native/WASM parity over `fixtures/parity`. |

## Traversal: vault, mantle and climb, 2026-12-13 (`sim-0.4.0`, `gen_v2`, observation format v3)

| Topic | Decision |
| --- | --- |
| Input | Shared with jump; no new button, so the recording format and the bot's action space are unchanged. Humans, scripts, replays and the future bot all go through `Pawn::simulate`. |
| Trigger | A buffered jump press (on the floor, or a fresh press mid-air), or jump held for `traversal_hold_time` (0.2 s). A tap released earlier never grabs, so jumping at a wall does not auto-mantle. Pulling back (move.y ≤ -0.3) never traverses. |
| Reach | Heights are relative to the current feet, not the ground, so a jump or a raised floor extends reach. With the defaults, jump + mantle reaches 2.5 m full walls and 3 m pillars. They stay open on purpose (perches); only the outer walls are `no_mantle`. |
| Vault vs mantle | Vault only over thin obstacles (`vault_max_depth` 0.5 m). 1 m deep low walls and cover are mantled onto and never vaulted over, so the player is never carried over something they meant to stand on. |
| Bands | Defaults: vault ≤ 1.2 m, mantle ≤ 1.6 m, climb ≤ 2.2 m, minimum 0.35 m; durations 0.35 / 0.45 / 0.8 s; reach 0.6 m beyond the capsule plus 0.1 s of forward speed (added after a walking press 1 m out was found to miss: detection runs before the tick's move). |
| During | Physics suspended; the capsule follows a collision-checked path. No firing or ADS, no cancel, look free, damage applies; a blocked path drops the pawn into free fall. Vault keeps forward speed (≥ `vault_min_exit_speed`); mantle and climb exit at `mantle_exit_speed` scaled by forward input. |
| Path | Rise (eased) while closing linearly to just short of the face, then cross at the apex. An earlier single eased curve cut the rail's corner when started pressed against it. |
| `no_mantle` | `Obb::no_mantle` (sensor flag bits are full). Set on outer walls (arena and generated) and on the playground's `no_mantle` demo block; pickups' sensor boxes too. |
| Sensor | Observation format v3: `CLIMBABLE` (bit 7) = `Cover` without `no_mantle`, a static property of the box. The bot-vision dev view shows climbable cover in violet. |
| Adapter | Move states 8–10 `vault`/`mantle`/`climb`, event 14 `traversal_started` (p0 = kind 0/1/2). The layout version is unchanged (both lists come from `Sim.layout()`). |
| Map generation | `gen_v2`: thin vault rails (0.9 × 0.2 m, 2–5 m) take a 10 % share of general pieces from low walls. Reachability rules are unchanged (traversal is not assumed). 1000-seed sweep: 0 fallbacks, 6.4 % of attempts rejected. |
| Playground | Traversal corner added at the right rear, plus `no_mantle` outer walls. The `no_mantle` demo block is 1.5 m: at 1.2 m a plain jump perched on its rounded edge. |
| Fixtures | All regenerated. New `traversal_v1.json` (`replay gen-fixture --traversal`): a scripted 1245-tick route doing vault ×2, mantle, climb, step mantle + wall mantle, a refused `no_mantle` jump and a hold-grab, identical in WASM. `browser_session_v1.json` re-recorded in the browser pane (237 ticks: walk, jumps, strafe jump, sprint, crouch). Older recordings in `recordings/` (sim-0.3.0, gen_v1) no longer replay. |

## Procedural maps, 2026-12-12 (`sim-0.3.0`, `gen_v1`)

Agreed with the user (spec: `docs/archive/procedural-map-plan.md`):

| Topic | Decision |
| --- | --- |
| Map style | Arena blockout: one open walled arena with generated cover, crates, walls, pillars, platforms with ramps and crawlspaces. |
| Symmetry | Chosen per seed: 180° rotation about the centre or mirror across z = 0. |
| Size | 40–80 m per side in 4 m steps; depth (the spawn axis) ≥ width. |
| Contents | Outer walls and symmetric ammo always; verticality on most maps (~80 %), a crawlspace on most (~70 %). |
| Seeds | Same map seed + `MAPGEN_VERSION` = identical map, native and WASM. Shown and typeable in Settings. The map seed is separate from the world seed. |
| Validation | No spawn-to-spawn line of sight, spawns and pickups reachable from both spawns, cover near each spawn. No bot nav data. |
| Rounds | New Map (or changing the map settings) resets the world; nothing else ends a round. Deaths keep the 2 s respawn at the pawn's own spawn. |
| Opponent | Actor 1 is the opponent slot: a scripted Strafe dummy on the other spawn via `world::opponent_controller()` until the bot exists. |
| Sides | A / B / Random; Random is resolved at round start and the resolved side is what recordings store. |
| Default | The playground (`arena_v1`) stays the launch default. |

Implementer's calls:

| Topic | Decision |
| --- | --- |
| Step-up | The body never steps up (Godot-style move-and-slide, no step logic). Verified by `low_platforms_need_a_jump`: walking into a 0.75 m platform edge stays on the floor, a jump gets on. Validation therefore treats every rise above 0.3 m between walk cells as a jump (≤ 0.9 m), and platforms above that are ramp-only. No crate staircases. |
| Generator tuning source | Movement limits come from `Tuning::default()`, not live tuning, so dev-panel changes never change a seed's map. Changing those defaults changes maps: bump `MAPGEN_VERSION` (`generator_output_is_pinned` fails as a reminder). |
| Open-lane rule | Reject when more than 30 % of eye-height lanes along the spawn axis (every 2 m, skipping the strips beside the side walls) run wall to wall (`MapGenParams::max_open_lane_fraction`). A repair step first breaks up the widest open run with a tall piece, and another closes a remaining spawn-to-spawn sightline with a wall on that line. Without repairs mirror maps (whose pieces stack on the same lanes) were rejected far more, skewing symmetry to 94 % rotation; with them it is ~50/50. |
| Placement | Exact rectangle gaps (1.5 m between pieces and from the walls) instead of an occupancy grid; groups (platform + ramp, crawlspace roof + walls) may touch internally. Crates are 1.25 m (0.25 m grid). Ramps start 0.5 m under the floor so the low end has no lip; their centres follow from trig and are not on the grid. |
| Reload | A reload restores the last procedural map (mode, seed and side persist in `fps.settings.v1`). |
| Side change | Changing the side on a procedural map restarts the round on the same seed. |
| Level info | `Sim.layout()` is static, so a world's own level is reported by `Sim.level_info()` (`level_id`, `map`, `symmetry`, `generator_attempts`, `fallback`, size); `layout().level_id` stays the default level. |
| Recordings | `map` holds the spec with the seed as a decimal string; recordings without it are the arena. `replay verify` and `parity.mjs` refuse a recording whose `level_id` this build does not produce (generator version guard). |
| State hash | Unchanged: it covers the level id (which includes the map seed) and box count, so arena hashes are identical to `sim-0.2.0`. |
| Fixtures | Arena fixtures untouched (they still say `sim-0.2.0`; verify warns and passes). New `gen_rotate_v1.json` (map seed 1, side A) and `gen_mirror_v1.json` (map seed 9, side B), 1800 ticks each, with packed level boxes compared exactly in WASM. |
| Measured | 1000-seed sweep: 0 fallbacks, 5.8 % of attempts rejected, worst 2.9 ms native; in WASM (Node, release) 1.3 ms mean and under 6 ms worst including world construction. |

## Bot perception, memory, actions and training program, 2026-12-13 (planned, not built)

Agreed with the user; full write-up in `docs/archive/bot-plan.md`, which supersedes the policy-input parts of `rebuild.md` ("External policy contract v1") and the open questions in `docs/archive/handoff-bot-io.md`.

| Topic | Decision |
| --- | --- |
| Principle | The bot perceives like a human: mostly vision planes, plus what a player also knows (own motion and inputs, HUD, sound, damage direction). No through-wall, off-screen or map-coordinate knowledge. The sensor is independent of the game's look. |
| Vision | `[1,10,96,96]`, observation format v4: proximity, 3 normals, 2 flow, opponent mask, ammo mask, opponent body spot, opponent head spot (soft spots with a minimum size, line of sight and on-screen only). Binary planes per category, never a packed colour channel. Climbable and walkable stay out of the first model. |
| ADS | The sensor zooms 90° → 30° vertical following the ADS blend; flow reprojects with each frame's FOV. |
| State | `[1,52]`: adds heading sin/cos, traversal kind and progress, jump held time, sprint-airborne, ammo as fraction and raw count, damage direction, 8 hearing sectors (gunshots; sprint and walk footsteps, crouch silent). No hit marker. |
| Memory | GRU 256, reset on own respawn, round/map change and model change. Recordings keep each life unbroken; the trainer picks the window. Object-permanence auxiliary head: decided later (true opponent poses recorded as diagnostics). |
| Actions | Model outputs logits `[1,52]`: move mean and spread (continuous), 21 look bins per axis, 6 button logits. Rust samples with a seeded per-bot stream and a temperature, at 20 Hz, one shared jump button. Configurable reaction delay, default 0. |
| Tuning | Nothing frozen yet; revisit `max_turn_rate`, stand/crouch height, `traversal_hold_time` and sensor FOVs before a large human dataset. Robustness through ±10–15 % feel jitter in self-play; no tuning values as inputs. |
| Stand-in policies | Scripted and random, switchable per actor; also usable as RL opponents. |
| Code home | Rust `sim::bot`, shared by native, WASM, the environment and readers. The new senses are built in the I/O phase, before any data exists. |
| Actors | Browser: the bot takes actor 1. Native tests: bot vs bot. |
| Training | A separate program in `trainer/` (same repo): a batched Rust environment crate with Python bindings, and a Python/PyTorch trainer on the local NVIDIA GPU (recurrent PPO first, self-play pools, configurable rewards, random maps, free-for-all). RL from scratch first, imitation of human play later. The game never trains. |
| Watching training (revised same day) | Saved episodes only, no live stream: the trainer saves sample episodes (setup plus every actor's applied inputs per tick; default one every N iterations plus one per checkpoint, configurable), and the client opens them with the file picker and replays them through the deterministic sim. The client never connects to or starts a trainer. Progress charts out of scope for now. |
| Trainer hardware and Python | Headless CLI with a run config. Network on the RTX 5080 (CUDA 12.8+ PyTorch); sim and vision sensor stay on CPU threads for byte-identical observations, revisited only if measured throughput demands it. Python in a uv-managed `trainer/.venv` pinned to a PyTorch-supported version, with a lockfile. Cloud GPUs later, not built now. |
| Build order | The plan's order: contracts, sensor v4, `sim::bot`, browser bot, then environment crate, trainer, episode viewer, ONNX in the browser. |

## Bot contracts written, 2026-12-13 (step 1 of `docs/archive/bot-plan.md`)

Contracts only; no code changed. `rebuild.md` now has "Observation format v4" (replacing v3) and "Policy contract v2" (replacing "External policy contract v1").

Implementer's calls, to revisit freely until a dataset exists:

| Topic | Decision |
| --- | --- |
| Byte packing | v4 adds a third RGBA8 plane C (r body spot, g head spot, b/a reserved) after the unchanged A and B planes: 110,592 bytes per observation. |
| Spot visibility | The body spot needs any of head, chest, pelvis, feet + 0.1 m visible; the head spot needs the head sample visible, so a head behind cover is never marked. Pawns don't block the test. A point draws only if it projects inside the image. |
| Spot shape | `max(0, 1 − d / r)` with `r = max(2 px, projected hitbox radius)`; per-pixel max across opponents. |
| ADS FOV | Linear in degrees from 90° to 30° with the ADS blend. |
| State normalisers | Fixed SI divisors with clips (velocity / 10, look deltas / 54°, timers in seconds), fractions only where the plan asked (ammo, health, jump hold against `traversal_hold_time`). |
| Damage direction | Stored world direction to the shooter's eye, shown relative to the current yaw; intensity 1 on hit, linear to 0 over 1 s; newest hit wins. |
| Hearing | Sector 0 ahead, clockwise; linear decay to 0 over 0.5 s, then `base / (1 + (d/ref)²)` per sound: gunshot 1.0 / 30 m, sprint step 0.5 / 8 m, walk step 0.25 / 4 m. |
| Action decode | Move mean `tanh`, log spread clamped to [−5, 0.5]; look bins ±{0.005, 0.01, 0.017, 0.03, 0.05, 0.09, 0.17, 0.3, 0.55, 1} and 0 (0.27°–54° per decision at defaults); fixed draw order; T = 0 draws nothing. |
| Timing | A capture at tick t (t % 3 == 0) applies from t + 1 + reaction delay; exact in training and native tests, first tick at or after that in the browser. |
| Versions | `OBSERVATION_FORMAT = 4`, `STATE_LAYOUT = 1`, `ACTION_LAYOUT = 1`, `POLICY_CONTRACT = 2`, `manifest_version = 1`. |

## Sensor v4, sound and damage-origin events, 2026-12-13 (step 2 of `docs/archive/bot-plan.md`)

`sim-0.5.0`, observation format 4. Layout stays v2 (additive changes only).

| Topic | Decision |
| --- | --- |
| Sensor | Plane C (body spot, head spot) and the ADS zoom (90° → 30°, linear in degrees) as written in `rebuild.md`. `SensorCamera` carries its own `vfov_deg`, so flow reprojects through the previous observation's FOV. 110,592 bytes per observation. |
| Sounds | New `EventKind::Sound { kind, at }` with `SoundKind::{Gunshot, SprintStep, WalkStep}` and `SoundKind::loudness()` (base, ref). Gunshots ride along with every `Fired`. |
| Footstep cadence | Stateless: emitted when `(tick + 7 × actor) % period == 0` (18 ticks sprinting, 27 walking) while alive, grounded, not traversing, sliding or crouched, faster than 1 m/s. No new pawn state, so state hashes are identical to `sim-0.4.0`. |
| Damage origin | `Damaged` gains `from: Option<Vec3>`: the shooter's eye for shots, `None` for harness/self damage. Hearing and damage direction themselves (decay, sectors, intensity) are per-observer features and come with `sim::bot` in step 3. |
| Browser layout | Additive, still v2: event type 15 `sound` (kind, x, y, z); `damaged` payload gains `has_from, from_x, from_y, from_z`. The dev bot-vision view gains a "presence" tile and shows the live sensor FOV. |
| Fixtures | Hashes unchanged; the four native fixtures are regenerated (label `sim-0.5.0`) and now carry a `vision` block: FNV-1a 32 of the sensor bytes from actor 0 every third tick. `parity.mjs` compares them in WASM: 2,815 observations identical, 1,125 of them with presence spots, 1,272 ticks with ADS held. `browser_session_v1.json` is untouched (`sim-0.4.0`, warns, identical hashes). |
| Measured | `replay bench` release, arena, 600 observations, two runs each on this PC: v3 (`177cb96`) 2.81–2.87 ms mean, v4 2.81 ms mean. Plane C and the zoom add no measurable cost. The earlier ~2 ms figure came from another measurement; on this PC one core gives about 350 observations/s. |

## `sim::bot`, 2026-12-13 (step 3 of `docs/archive/bot-plan.md`)

No simulation behaviour changed: still `sim-0.5.0`, and every earlier hash is identical.

| Topic | Decision |
| --- | --- |
| Shape | `sim::bot`: `features`, `senses`, `action`, `policy` and `Bot` (one per actor: its own `VisionSensor`, senses, `Policy` sampler stream and `PolicyRandom` stream). Bots sit outside `World` and feed it ordinary external commands, so a recording of the commands replays with no bot code. |
| Opponent slot | `WorldConfig::opponent` (default scripted strafe); `ControllerSpec::name/from_name`. Browser adapter `Sim.with_opponent(seed, tuning, map, opponent)`. |
| Schedule | `capture` on `tick % 3 == 0` while alive; decisions start at capture + 1 + reaction delay, newest capture wins, neutral after 15 ticks; answers to anything but the latest capture are dropped and counted. Respawn resets senses, flow, history and pending decisions; the next capture reports `first_of_life`. No captures while dead. |
| Contract clarifications | Tuning divisors that are 0 give feature 0 (also for jump hold, which said "1"). "Colliding" is wall contact. `tanh`, `ln` and `atan` go through `libm`. |
| Scripted policy | Aims at the body spot, or the head spot when the body point's pixel shows no opponent (cover), and fires only with a visible opponent pixel under the crosshair within 1.5°. Assumes the default turn rate. Otherwise turns to the last hit or the loudest sector, or wanders and steers off walls. Two minutes on map seeds 2–5: 11–15 kills each; on map seed 1 the bots never meet. |
| Recordings | `fps-recording-v1` gains an optional `opponent` (controller name) and command rows of ten floats per actor; browser recordings keep ten-float rows. `replay gen-fixture --bots`. |
| Fixture | `bots_v1.json`: map seed 2, scripted@0 vs scripted@0.5, 3600 ticks (13 kills), with sensor digests; identical in WASM. Running the bot code in WASM (features, sampling) is checked in step 4. |
| Build | `[profile.dev.package.sim] opt-level = 2`, so bot matches run in tests quickly (bot tests 15 s; mapgen tests 25 s → 3 s). |

## Bot in the browser, 2026-12-13 (step 4 of `docs/archive/bot-plan.md`)

No simulation behaviour changed: still `sim-0.5.0`.

| Topic | Decision |
| --- | --- |
| Where the bot runs | Inside the WASM adapter's `Sim.step`: bots capture before the step and replace their actors' command slots (assist zeroed). The client loop is unchanged apart from recording `host.commands()`. |
| Client | Settings → Opponent: strafing dummy, scripted bot or random bot for the opponent slot on procedural maps (persisted; default scripted bot), bot temperature and reaction delay in ms. A policy switch keeps the round; dummy ↔ bot starts a new round. The playground arena keeps its five dummies. Opponent and bot settings are locked while recording. Dev tuning can show the bot's own camera in the vision view; the debug readout gains a bot line. |
| Recordings | With a bot: ten floats per actor per tick, `opponent: "external"` and a structured `bots` list. `replay verify` re-runs the listed bots natively and fails on the first differing command; `parity.mjs` does the same in WASM. `bots_v1.json` now uses the structured list. |
| Checked | A 900-tick browser recording against the scripted bot verifies natively and in WASM with the bot re-run; `bots_v1.json` re-runs both bots in WASM over 3600 ticks. |
| Cost | The browser sensor takes about 8 ms on the decision tick (one in three) and under 0.1 ms otherwise, so the 60 Hz loop holds. Running the sensor on a later tick or a worker is left for when it matters. |

## Training environment, 2026-12-13 (step 5 of `docs/archive/bot-plan.md`)

No simulation behaviour changed: still `sim-0.5.0`; every hash and sensor digest is identical.

| Topic | Decision |
| --- | --- |
| Shape | `crates/arena-env`: `VecEnv` of `Arena`s (one world, two bots, episode setup, rewards, stats, optional recording) on a rayon pool. A step is one decision period. Outputs are flat slot-major arrays the caller owns. Contract in `rebuild.md`, "Training environment". |
| Python | Feature `python` (PyO3 0.30, abi3, numpy 0.30) built by maturin as `arena_env._native`, with a numpy wrapper `arena_env.ArenaEnv` that allocates the buffers once; steps release the GIL. `trainer/` is a uv project on Python 3.12 that depends on it by path; uv rebuilds it when Rust sources change (`cache-keys`). |
| Sampled actions | `action::sample` returns `Sampled` (move before the clamp, look bins, buttons); `decode` is `sample(..).command()`. `Bot::last_action`. Same draws, so nothing changed. |
| Rewards and done | Rewards accumulate per actor and are delivered with its next valid observation or with `done`, so the trainer gets whole transitions across dead time. Episodes are matches; a world restarts at once. |
| Free-for-all | Not built: worlds stay 1v1 until the generator has more spawns. The plan is in `docs/archive/bot-plan.md`, Known gaps. |
| Sensor speed | `World::ray_origin` / `raycast_from`: level boxes sorted nearest-first from the eye with bounding spheres; a box is skipped when its sphere misses the ray, and the loop stops once no box can be nearer than the best hit. Ties keep the lowest box index, so results are bit-identical (`tests/raycast.rs`; every fixture's sensor digests unchanged in WASM). A generated-map observation went from 7.8 ms to 2.1 ms; the browser's bot duel tick from 6.6 ms to 2.3 ms. |
| Throughput | 96 worlds, 24 threads: about 2,800 learner decisions/s (140 bot-seconds/s), the same from Python. |
| Exact floats | `serde_json` now has `float_roundtrip` (replay and arena-env). Without it, parsing jittered tuning values could be off by one bit and the replay diverged at tick 1. Browser recordings were unaffected (JavaScript parses exactly). |
| Windows notes | uv needs `--system-certs` here (TLS is intercepted), and uv's managed Python must be installed from a normal terminal: the app's sandbox virtualises `%APPDATA%`. |

## Trainer, 2026-12-13 (step 6 of `docs/archive/bot-plan.md`)

No simulation behaviour changed: still `sim-0.5.0`. `arena-env` gained two read-only things: episode summaries name each actor's policy (`policies`), and `spec` carries the state feature table and sensor constants for the manifest.

| Topic | Decision |
| --- | --- |
| Stack | `trainer/fps_trainer` (config, model, train, export), CUDA PyTorch 2.14 (CUDA 13.0 wheels from the PyTorch index; the RTX 5080 needs 12.8 or newer, driver 621 runs 13), ONNX + onnxscript for export, ONNX Runtime to check exports. Configs are TOML (`tomllib`); unknown keys are refused. |
| Network | CNN over the 10 vision planes (Nature-style, 3 convolutions to 256) and an MLP over the 52 state features (128), fused to 256, `GRUCell(256)`, linear logits and a value head. Logit biases start with a moderate move spread, small looks preferred and rare crouch, jump and reload. Small on purpose: the CPU sensor, not the GPU, is the bottleneck. |
| Action scoring | `model.score` mirrors Rust's sampler (temperature, spread clamp, bin order). `scripts/check_sampling.py` compares it with thousands of real samples (frequencies, moments and E[log p] = −H). A mismatch would silently break PPO, so this is a test, not an assumption. |
| Rollout shape | A [steps, slots] grid with a validity mask, not packed per-slot sequences: dead time is masked and the GRU state held, so shapes stay fixed and minibatches are whole slot sequences. The rollout (128 decisions, 6.4 s) is also the BPTT window. |
| Rewards | A transition's reward is whatever arrives with that slot's next valid observation or `done`, so a kill scored just before dying still counts. Only `done` (match end) is terminal; a death is not, because the match goes on. At a rollout boundary a dead slot bootstraps from its last value and loses reward still owed to it (rare: only while dead across a boundary). |
| Rollout storage | Vision is stored as its observation bytes (exact inverse of the decode) on the GPU: about 1.1 GB for 96 slots × 128 steps instead of 4.5 GB as floats. |
| cuDNN | `cudnn.benchmark` is off: the number of valid rows changes every step and every minibatch, and re-tuning per shape made updates 6× slower (5.5 s to 0.85 s per iteration). |
| Opponents | Each world draws its non-learning actor from `[[opponents]]` by weight after each match (it applies from the following match, because `set_policy` takes effect at the next episode). Past-checkpoint opponents (self-play pools) are not built: every external actor is a learner. |
| Sample episodes | Requested every `record.every` iterations and at each checkpoint; the world's next whole match is recorded, so one file spans about `match_seconds × 20 / rollout_steps` iterations of learning (about 19 by default). The file name carries the requesting iteration. |
| Export | `ExportPolicy` writes the GRU out in plain ops (portable to ONNX Runtime Web) with batch-one shapes and opset 18; each export is checked against PyTorch with ONNX Runtime (max error under 1e-4) before its manifest is written. |
| Resume | `--resume` restores model, optimizer and counters; the environment seed then depends on the resume iteration so episodes are not replayed. |

## Episode viewer, 2026-12-13 (step 7 of `docs/archive/bot-plan.md`)

No simulation behaviour changed: still `sim-0.5.0`; parity fixtures identical.

| Topic | Decision |
| --- | --- |
| Playback | Step the same WASM sim with the file's commands and assist rows; never re-run bots or policies. What plays is exactly what was recorded, and the per-tick hash check proves it (the panel shows the first differing tick instead of silently showing a different match). |
| Refusals | Before building: format, `sim_version`, map generator (`mapgen_version`, or the `level_id` prefix for older files), command width. After building: the level id and actor count must match. These are the only checks that matter for replaying inputs; `policy_contract` is shown nowhere and not required, because bots are not re-run. The layout descriptor gained `mapgen_version` and `policy_contract` (additive; layout version unchanged). |
| Seeking | Forward runs ticks within a 24 ms per-frame budget; backward rebuilds the world from the file and fast-forwards. About 0.13 ms per tick, so the far end of a 2-minute match is about 1 s away. No keyframe snapshots needed yet. |
| Cameras | Chase (default: behind and above the followed actor, orbit and zoom), Eyes (the normal first-person rig, viewmodel, HUD and bot vision panel for that actor) and Free. Name tags are DOM labels projected from the head, drawn through walls on purpose so the actors can always be found. |
| Locks | While viewing, tuning, map changes, recording, snapshots, respawn and self-damage are refused: each would change the world under the replay. The pointer is not captured; the mouse drives the panel and the camera. |
| Opening | A hidden file input behind "Watch episode…" and drag-and-drop on the page. No dev-server endpoint for run folders: the file picker works the same for local runs and files copied back from a cloud GPU. |

## Model bot in the browser, 2026-12-13 (step 8 of `docs/archive/bot-plan.md`)

No simulation behaviour changed: still `sim-0.5.0`; parity fixtures identical.

| Topic | Decision |
| --- | --- |
| Runtime | ONNX Runtime Web 1.31, WASM backend only (`onnxruntime-web/wasm`), one thread so no cross-origin isolation headers are needed, `proxy` on so inference runs in a worker and the game loop never waits. Loaded with a dynamic import on first use: the game's startup bundle stays small and the 15 MB runtime `.wasm` is fetched only when a model is loaded. WebGPU is not used: the network is small (about 2 ms per decision after warm-up). |
| Where the bot runs | Unchanged from step 4: the Rust `Bot` in the WASM adapter captures, samples (temperature from Settings), schedules and applies; the page only answers `external` captures with logits. So the model bot obeys the same timing rules as every other bot, and the recorded commands are what was applied. |
| Timing | The page starts inference right after the step that captured, at most one in flight. A late answer (after the bot's next capture, 50 ms later) is dropped by the runtime and the bot holds its last command (neutral after 250 ms). Drops happen only when a frame runs several ticks (a heavily throttled tab). |
| Memory | The page owns the GRU state: zeroed on `first_of_life` (respawn, new round), on a new round and on a model change; committed only when `bot_submit` accepts the answer. |
| Checks | Contract fields and tensor shapes must match (refused with every reason listed); `training` never blocks, but a different `sim_version` is shown when the model loads. A trial run must give 52 finite logits. |
| Persistence | The last loaded model (manifest and ONNX bytes) is kept in IndexedDB and restored on reload. The runtime's worker takes ownership of the buffer it is given, so it gets a copy. |
| Recordings | A model bot goes under `agents` (with `model_id`), never under `bots`: `replay verify` and `parity.mjs` re-run `bots`, and a model cannot run there. Its commands are recorded like every actor's, so the recording replays exactly without the model. |

## Arena v3 (`gen_v3`, `sim-0.6.0`), 2026-12-13 to 2026-12-14

Built as six silos (A–F, `docs/archive/plan-arena-v3.md`), merged on `v3/base`, then fixed per `docs/archive/plan-v3-fixup.md`. The silo decisions are folded in below, with rows the fix-up superseded rewritten.

### Fix-up decisions

| # | Topic | Decision |
| --- | --- | --- |
| D1 | Who codes | Claude in the main checkout, no silos for the fix-up. |
| D2 | Branching | Merge the six silos as they are, then fix on `v3/base`. |
| D3 | Encounter rate | Keep hidden spawn pairs; pick match length from a survey. The survey showed length wasn't the problem (see below); the user chose to improve the bots' search instead of capping path distance. |
| D4 | Bot gate | A multi-map encounter survey with a threshold replaces the single-map bot test. |
| D5 | Respawn | Hidden-first on every generated-map respawn (table A). |
| D6 | Critic | Critic-only warm-up in PPO with `--init` (`ppo.critic_warmup_iters`, default 5). The BC value head stays frozen in BC. Warm-up doesn't advance the fade clock. |
| D7 | Versions | Reject other sim versions everywhere (replay, extraction, client viewer, parity). |
| D8 | Packaging and disk | Trainer is an installed package (`fps-extract`, `fps-bc`); vision shards are compressed. |
| D9 | Assignment IDs | Per actor slot; worlds hold exactly two actors. |
| D10 | Jitter | Preset-specific ranges that can make zero knobs nonzero (table B). |
| D11 | Manual checks | Claude goes through browser checks in the built-in browser; the user spot-checks feel and F5. |

### Encounter survey

`sim::survey`: classic vs classic at temperature 0.5 on map seeds 100–123, world seeds 7–9. Before the search memory, contact was all-or-nothing and didn't depend on length. On standard, 19/24 maps (seed 7) had a shot at every length from 60 to 180 s; on training, 19–20/24; 59–64 of 72 matches overall. The stateless classic policy looped through one region, and on symmetric maps the two bots stayed 23–60 m apart all match. After the search memory:

| Profile | 60 s | 90 s | 120 s | 180 s | Median first shot |
| --- | --- | --- | --- | --- | --- |
| standard, maps with a shot (seed 7) | 24/24 | 24/24 | 24/24 | 24/24 | 2.5 s |
| training, maps with a shot (seed 7) | 24/24 | 24/24 | 24/24 | 24/24 | 1.8 s |

Every one of the 72 matches on each profile had a kill within 60 s. Pool and league keep `match_seconds = 60`. The gate `scripted_bots_meet_on_most_maps` requires ≥ 20/24 standard maps at 60 s (release builds). Table: `cargo test --release -p sim --test encounter -- --ignored --nocapture`.

**Tagger evidence** (report only): Tagger vs classic, 48 matches of 60 s on standard maps, averaged 1.67 tags (median 2, max 4). Five tags never happened, because classic kills the tagger and each death ends the round.

### Measurements

- **Reset cost** (`crates/arena-env/examples/reset_cost.rs`, one world, one thread): training 14.1 ms per episode reset (about 3.9 map generations including the size-band search), standard 11.1 ms (about 2.1). That is about 0.5% of a 60 s match's step time, so no optimisation was made.
- **Shard compression** (a real 78 s human recording): raw vision is 7.96 GB per hour. zlib-6 gives 0.46, zstd-3 0.41 and zstd-9 0.32 GB per hour. Chunk size barely matters (32 rows 0.327, 256 rows 0.316 GB per hour); 64-row chunks decode in about 3 ms.
- **Fixtures**: regenerated for `sim-0.6.0`. `gen_rotate_v1` moved to map seed 2 (seed 1 is mirror_z under gen_v3). `browser_session_v1` keeps its browser inputs and is rehashed (`replay rehash`).

### A: procedural maps (`gen_v3`)

| Topic | Decision |
| --- | --- |
| Identity | Use `gen_v3:<profile>:<hex16>`. Standard covers 40–80 m, Training 20–80 m. Keep gen_v2 in Git. The world seed and pair mode leave geometry unchanged. |
| Geometry | Gate by shorter side. Through 32 m use only pillars and high and low walls. Count placed half-map pieces toward density. At 36 m allow 3 m mesas, at 44 m two tiers, at 52 m twin mesas with a 2 m wide bridge. Leave 2.5 m below the deck. Allow up to two crates on tops at least 5 m wide. |
| Traversal | Keep 10°, 15° and 20° low ramps. Use 35° for the final rise to 3 m. Follow continuous ramp planes with capsule clearance corrected for slope. Require reachable tops and separate grid nodes under decks. |
| Visibility | Keep the 30% open-lane cap. Reject a standing cell at 3 m if it sees at least 80% of the walkable floor samples on a 5 × 5 lattice. |
| Starts | Store 6–16 candidates in adjacent symmetry pairs. Require 2 m clearance, cover at least 1 m high within min(6 m, width / 5), and 6 m pickup separation. Validate all eye fan combinations and max(10 m, 45% of diagonal) separation. Require at least two pairs including a mirrored one even on fallback. |
| World selection | Filter pairs by mode and draw from `StreamKind::Spawn` (6), actor 0, indexed by tick; identical to the silo's local derivation (checked over 5,000 seeds). Swap the selected endpoints by side. Keep reference starts on Level. |
| Respawns | (fix-up D5, supersedes the 2 m rule) Draw a pair for simultaneous returns. A single return takes the mirror of its last start if the living opponent can't see it, else a hidden candidate from the Spawn stream, else the farthest clear candidate. With no living opponent the last start is kept. Playground unchanged. |
| Layout check | `Level::check_spawns` (even candidates, ≥ 2 in-range pairs, a mirrored pair) runs in `World::try_new`; `World::new` panics with its message. |

### B: scripted bots

| Topic | Decision |
| --- | --- |
| Policy contract v2 stand-ins | Keep the observation, action layout, sampler and 20 Hz schedule. Accept `scripted` as an alias for `scripted:classic`. The six canonical suffixes are classic, hesitant, overcorrector, tagger, camper and parkour. Exact classic defaults call the original pure function. |
| Scripted settings | `ScriptedKnobs::values()` supplies all 20 effective numeric fields in recording order. The declarations in `bot/preset.rs` define inclusive bounds. Engage modes are fight 0, tag 1 and hold 2. Browser updates patch current values atomically. Jitter (fix-up D10) draws each knob in the preset's `jitter_ranges()` (common ranges plus the preset's own; each contains the preset value) by moving it from its value toward a uniform draw from the range, the whole range at amount 1, so a jittered classic can gain hesitation, bursts, noise and flourishes. Other nonzero settings are scaled by `1 ± amount`. Values are clamped, integer durations rounded and the delay endpoints ordered. Mode and the five-tag threshold stay fixed. |
| Memory and randomness | Derive the private brain stream from the initial per-actor PolicyRandom state XOR 0x425241494e5f7633. Neither sampling nor random-policy draws advance it. Clear memory and queued commands on own respawn, policy change or knob application. RNG streams continue. Respawn keeps overrides and switching policies discards them. |
| Aim and timing | Use screen displacement corrected by observed camera rotation, smoothed with the previous velocity estimate. Apply extra lateral gain for three decisions on reversal. Draw ADS and hesitation on acquisition. Burst timing follows continuous visible tracking in 50 ms increments. |
| Tagger | Use visible mask depth at the spot or nearest visible opponent pixel. After each approach, sprint away and turn back. Require visible separation beyond range plus 0.5 m before another close approach. Clamp sampled fire off before tag five even at high temperature. Tag five immediately enables classic. Any public Died event ends the round: the brain forgets tags and modes and pending fire is dropped, while senses, hearing and the previous observation stay (fix-up step 4). No reward or world rule changes. |
| Camper and parkour | Compare three proximity regions for side cover, exits and faces. Camper scans a 70 degree arc and relocates after 8 s, damage or hearing over 0.6. Parkour uses per-decision movement probabilities, a 300 ms jump hold and a release decision for traversal. |
| Search memory | (fix-up step 3) Every preset dead-reckons its own position from its velocity and heading features, keeps 4 m coverage cells, heads along its spawn facing first, then to the least-covered nearby area, and abandons blocked or slow waypoints. It steers only when nothing is seen, heard or felt. Own stream (PolicyRandom state XOR 0x5345415243485f31). |

### C: browser matches and recordings

| Topic | Decision |
| --- | --- |
| Match identity | Procedural rounds keep the decimal u64 map seed, profile, resolved side and mirrored pair mode. Every fresh world draws 53 independent random bits for an exactly representable JSON seed. Rematch retains the resolved map. |
| Match limits | Count kills and player deaths from all death events, then compare kills after the complete tick. Stop catch-up immediately at the first limit. Defaults are 5 kills and 18,000 ticks. Practice disables both limits. Playground stays open-ended. |
| Opponents | Migrate scripted to scripted:classic. A policy, model or sampling change starts a fresh procedural round. Browser presets use their defaults. Save effective knobs, reaction ticks and temperature from bot_info. World seed and actor index reproduce the bot streams. Parity restores knobs before stepping. |
| Models | Allowlist six original Fragger pairs in dev. Migrate the old IndexedDB current entry to its model_id and save imports by id. Preserve contract checks and the trial inference. Training version is informational. External commands replay directly, with identity in agents and meta. |
| Capture | Start at tick zero and record stepped commands, actor-zero assists and state hashes. Automatic files need at least 1,200 ticks and a nonzero player command. Count devices on active input ticks. F5 takes over with a fresh manual round. Refuse unrecordable debug mutations during capture. |
| Durability | Store JSON fragments under session id and starting tick in IndexedDB. Commit a matching header with each chunk every 300 ticks, on hide and on finalization. Export concatenates each field in tick order into one JSON file per session in a store-only ZIP32 archive. Warn at 80% of the configurable 256 MB budget and stop at capacity without evicting older data. |
| Archive | Dev uploads completed sessions and removes the local copy after acknowledgment. Failed uploads remain available for retry or export. Server paths use UTC, sanitized policy and profile, with exclusive creation. Clear operates on selected local sessions only. |

### D: training environment

| Topic | Decision |
| --- | --- |
| Map sampling | Draw a shorter-side band, then try up to 32 deterministic seeds using the profile generator. Fall back to the first seed and report requested_band and size_miss. Skip impossible small draws on standard and bypass selection for fixed seeds. Save the exact map spec in summaries and recordings. |
| Assignment | Configured actors start at episode and assignment zero. Queue replacements for the next start. Assignment IDs are tracked per actor slot (fix-up D9); `assignment_id` remains actor 1's for the league. Active IDs follow the observation through auto-reset. Completed IDs travel with stats. External actors share one interface and the trainer chooses learner rows. |
| Scripted actors | Apply preset overrides before per-episode jitter using separate actor streams. Store effective knobs, temperature and reaction ticks in bots. The file seed and actor index seed bot execution. Preserve commands for both actors and the existing assist layout. |
| Shaping | Scan plane B opponent flags once per capture. Count visible ticks and shots using that observation. Count newly visited cells after each living tick, clearing on respawn. Keep counters active at zero weight. Patches affect future events and preserve pending rewards. |
| Match end | Preserve Fragger defaults. For v3 the trainer supplies signed event weights, positive win magnitude and 5 kills / 60 s. Finish all events on the terminal tick and add ±win once to base return before delivery, including dead slots. Equal kills draw. Report actual elapsed ticks. |

### E: trainer

| Topic | Decision |
| --- | --- |
| Learner identity | Resolve learner slots once from configured actors. In league play actor 0 learns. Actor 1 can become external for a frozen match. Queue after reset and each auto-reset, verify C4 IDs and rate the completed assignment. Batch valid frozen rows by snapshot and reset per-slot memory on first. |
| Delayed rewards | Reserve rollout row zero for the previous open action per learner. Defer that action until valid or done, carrying its pre-action GRU state, observation, anchor logits, action, log probability, value and accumulated reward. Bootstrap preceding decisions at the deferred value. Death alone does not terminate GAE. |
| Schedules | Count one step per world per decision period including dead time. Patch the two shaping weights before each rollout. Fade the independent frozen anchor on the same counter. Cache its no-gradient recurrent outputs on valid observations. PPO adds forward KL summed over pre-clamp Gaussian move, both categorical looks and six Bernoulli buttons. |
| Metrics | Report base, shaping and total returns per completed match. Prefer env visibility and fall back to channel 6 at decision cadence. Correct the final period from elapsed ticks. Both simulation rates include rollout and update time. |
| Pool and promotion | Start 32 worlds with equal map bands. Draw hesitant, overcorrector and tagger at twice the other presets' weights. Init loads weights only. Promotion starts a new run with the parent's latest model as the first snapshot, preserving optimizer, counters, schedule, rating history, RNG and SHA-256 anchor reference. Resume uses the saved config. Both restart worlds and memory. Compare policy contracts, treating training sim versions as informational. |
| Snapshot sampling | Sample without replacement with 80% PFSP, 10% uniform and 10% weighted by loss rate. Use one virtual win and loss, draws worth half. Active and queued references share the cap. Use the pool while outgoing snapshots drain. Keep 16 recent, every 500th iteration, four highest Elo and four lowest smoothed win rates below half after at least five games. Protect the last committed snapshot set until latest.pt is replaced. |
| Elo and evaluation | Online Elo uses K=16, fixed scripted ratings and a fixed random baseline. Classic is 1000. Import the other presets from a preset-only evaluation. With no calibration, ratings start provisionally at 1000. Evaluate A/B games on identical fixed seeds and mirrored starts, omitting the initial match so record_next captures both sides. Report literal wins per match and time-weighted no-target shots per minute. Evaluation data never enters snapshot discovery. |
| Exports | Pass pool, league, calibration, schedule, init, anchor and parent provenance through the existing manifest training dictionary. No ONNX graph change. |

### F: human imitation

| Topic | Decision |
| --- | --- |
| Recording eligibility | Keep raw files. Extract verified C3 human sources regardless of outcome. Require current sim, level ID, default tuning, device, end reason, complete tick rows and matching hashes. Accept a Git prefix of HEAD (at least seven digits) or the C3 dev fallback. Use `--client-build SHA` to specify the expected revision when running a matching binary elsewhere. Replay in-sim opponents with recorded seed, actor, policy, temperature, delay and knob overrides. Replay model commands directly. |
| Replay and storage | Two workers by default, configurable from 1 to 16. Verify before writing, then replay a second time with a passive external Bot on actor 0. Stream four C-order NPY arrays per match; `fps-extract` then replaces vision with zstd-9 chunks of 64 rows (fix-up step 7). The manifest maps numeric prefixes to source paths, full metadata, counts, versions and window settings. The arrays are packed v4 vision, 52 float state features, ten float action labels and integer flags [capture tick, first, alive, source ID]. The file boundary is the episode boundary. |
| Timing and labels | Capture before tick t every three ticks. Reject any death, dead tick, gap or incomplete span through the final label tick. Exclude neutral runs of at least 20 seconds and start fresh chunks after gaps. Average movement and sum raw normalized look rates over three applied inputs starting at t+1. Assist affects replay only. ADS and sprint use majority, fire, jump, crouch and reload use any press. Short crouches survive, but holding them can extend a slide. A held action loses within-window timing, reversals and release/repress edges. |
| Data split and augmentation | Group by level and world seed to keep duplicate exports together. Hold out about 10% of unique matches, at least one. Mirror half the training chunks in expectation, including burn-in. Reverse pixel columns, negate normal x and flow x, strafe and horizontal look. Negate state 0, 4, 6, 32, 42, 44 (right velocity, sin yaw, yaw change, damage direction sine, previous strafe and horizontal look). Map hearing sector k to (-k) mod 8 at 34–41. Keep cosine features, buttons and validation unchanged. |
| Pretraining | Reset on first or gap, then warm each truncated sequence from zero with up to 16 preceding observations without gradients. Train up to 64 subsequent decisions. Mask padding. At temperature one, use applied movement as a proxy for unavailable pre-unit-disk Normal samples, without atanh. Divide summed look by the window length and interpolate the neighbouring contract bins. Use button BCE. Freeze the value head. AdamW, cosine schedule, CUDA bfloat16 and early stopping by validation NLL. Save best weights for fresh PPO initialization and anchoring. |

### Known gaps carried forward

- Map tuning (elevated visibility threshold, density) is initial; browser performance on gen_v3 is unmeasured.
- A hard browser shutdown can lose the latest uncommitted chunk; recovery reaches the last committed tick.
- Elo needs a preset calibration (`fps_trainer.eval`) before it means much.
- Trainer restarts discard unfinished worlds and pending actions; checkpoints resume at saved counters.
- Extraction accepts only recordings from the current client build (or `dev`); old recordings must be re-recorded, not rehashed, to be used for imitation.

## Trainer v4, Phase 1 (run layout and forks), 2026-12-14

| Topic | Decision |
| --- | --- |
| Run identity (T16) | `fps-train` creates `runs/<program>/<name>`. Default program is `misc`. Explicit names are unique within a program. Unnamed runs take the first free config stem plus a number starting at 1. Flat runs stay in place. |
| Lineage (T10) | `fps-runs` reads one registry row per run. Resolve latest to its numbered checkpoint when available. Store the parent, milestone and changed dotted keys in `run.json`. Compare arrays as a unit and use null for absent keys. |
| Fork state | Start from weights with fresh RNG and an explicit optional anchor. Keep Adam state, counters (including the fade clock) and league independently. The destination learning rate applies even with inherited Adam state. Resume restores the full checkpoint. |
| Models | Use `program/run@itN` across manifests, evaluation and league ratings. A stage, when supplied, prefixes `itN` with `stage.`. ONNX filenames use the last component. League files use a hash of the full id so parent and child iterations can coexist. |
| Historical forks | Pruned league snapshots are still deleted once the next checkpoint commits, so league folders stay bounded on long runs. `--keep league` copies the selected checkpoint's snapshots into the child; from an older checkpoint whose snapshots were pruned it fails with "missing league snapshot" (fork without `league` instead). |

## Trainer v4, Phase 2 (robustness), 2026-12-14

| Topic | Decision |
| --- | --- |
| Commit boundary (T9) | Publish numbered checkpoints and then `latest.pt` by same-directory temporary file, fsync and replacement with bounded PermissionError retries. New runs and forks save a baseline without export or recording. Resume trims uncommitted metrics using the checkpoint's byte offset. Only clean exits save progress. |
| Retention | Check both iteration and elapsed time after each update. Keep 10 recent checkpoints, every 500th iteration and numbered fork points from the registry. Milestones live outside the prune scan. |
| Numerical recovery | Skip bad minibatches. On the fourth in 20 iterations or non-finite parameters, restore model, Adam and RNG, clear the bad-update window and halve scheduled LR for 50 iterations. Counters and league progress continue. The third rollback within an hour exits 3. |
| World recovery | Retry the interrupted rollout with a new seed, fresh worlds, assignments, GRU histories and deferred transitions. Keep current weights. Five rebuilds per hour per trainer process, then exit 4. |
| Side jobs and faults | Four consecutive exceptions disable a job. Recording requests and writes have separate counts. Replay fault and disable events on resume so a crash before the next save cannot repeatedly fire the same injection. |
| Supervision (T9) | The trainer announces its actual run folder after name allocation. Restart with that folder, using a rolling six-restart hourly budget and 10/30/120/300 s delays. Exit 4 gets one retry per supervisor invocation with a minimum 120 s delay. Stop on 0, 2 and 3. Windows uses a child process group for Ctrl-Break forwarding and a thread-scoped keep-awake request. |

## Trainer v4, Phase 3 (logs and status), 2026-12-14

| Topic | Decision |
| --- | --- |
| Console (T11) | One writer appends UTF-8 output to `train.log`. The supervisor owns it when `FPS_SUPERVISED` is set. Print every iteration and summarize every 25 by default. Zero disables either cadence independently. |
| Match summaries | Weight interval means by completed learner episodes. Compare mean reward with the previous interval. Reset the window and comparison on resume. Keep full PPO diagnostics in `metrics.jsonl`. |
| Time budget | Count monotonic time in the training loop. Resume from the last published elapsed time, excluding downtime. Forks start at zero hours. Check both limits between iterations and checkpoint on clean exit. |
| Status (T11) | Replace `status.json` atomically each iteration and on state changes. Keep ten events without embedded log tails. Full exit and restart details stay in `events.jsonl`. The supervisor publishes its PID during backoff. |
| Progress queries | Rank registered folders by the newer of registry update and status modification time. Check a running PID immediately and warn independently after five minutes without an update. |

## Trainer v4, Phase 4 (scenarios, `sim-0.7.0`, observation format v5), 2026-12-14

| Topic | Decision |
| --- | --- |
| Episodes (T4, T8) | Draw in config order by relative weight using a separate episode salt (5) with the existing root seed, world index and episode number. A new distribution replaces all weights at the next episode per world. Omitted IDs get zero. Absent scenarios run the original match. The TOML and defaults are in `trainer/README.md`. |
| Actors (D9) | Keep two slots and the assignment queue through every reset. Move, navigate and explore use one pawn. Dummy uses a sim controller. Neither case requests slot 1 decisions. Bot uses a scripted opponent at temperature zero. Only matches use and rate queued opponents. |
| Maps and placement | Square rooms have a centre spawn and seeded 1 m and 3.5 m cover. Generated drills use the training profile. Shuffle reachable standing floor nodes within the horizontal range, bearing and minimum directed path length. Far selects the longest path. Visible requires a sensor pixel. Hidden needs obstructed sight lines and no pixel. When constraints cannot fit, retain a reachable target and flag `placement_miss`. Dummies respawn at their initial position. |
| Bot variants | Passive clamps fire off after sampling. Weak caps each look axis at six bins from neutral (9% of max turn rate), gain 0.23, 9° aim noise and a 12° fire cone. This spreads the bot's aim while preserving the learner's tuning. Both use only ordinary policy inputs. |
| Beacon (T5) | A 0.5 × 3 × 0.5 m non-solid sensor box has normal depth testing, flow, INTERACTABLE and B.a OBJECTIVE (bit 1). Channel 7 reads 0 empty, 1 ammo, 2 objective. Match input values are unchanged. Policy contract 2 stays at [B,10,96,96]. Rejected a plane C presence spot because the reserved channels are absent from the tensor and adding one would require policy contract 3 and break checkpoints. v5 accepts v4 model weights and manifests. Recordings still require an exact sim version. |
| Reward (T3) | Patch weights by scenario over the live global schedule. Only goal drills pay `goal_reached` within 1 m horizontally plus `goal_approach` times previous minus current path distance. Use directed unit edges on the generator's 0.5 m grid, with its ramp, jump, crouch and drop rules. Reverse flood once per target. Project airborne positions onto the grid and retain the previous finite distance if disconnected. Close the old potential before replacing a goal. Distances never enter observations. |
| Reporting | Success is learner completion of the goal or kill count, exploration timeout or a match win. Report first goal and first hit in seconds, null when absent. Movement is horizontal above 0.1 m/s, crouch at half blend, shares over all elapsed ticks. Engagement distance averages 3D pawn separation over ticks with a visible opponent in the last capture. Empty accuracy and engagement means use zero. Numeric means in the trainer skip nulls and group by scenario ID. |
| Replay | Store the ID, resolved setup, actual actor count and commands. Rebuild the base map and apply setup on load and rewind. Recreate the six drill and match fixtures with `replay gen-fixture --scenario KIND`. Regenerate native fixtures with the original seeds and lengths, rehash the original browser inputs. All six pre-existing fixtures retained commands, assists, hashes and available vision digests. |

### Scenario throughput

`cargo run --release -p arena-env --example scenarios` on this workstation, 96 worlds,
24 Rayon threads, five warm-up periods then 100 timed periods. Count accepted
slot 0 decisions with zero logits. Includes sim, sensor and output buffers.
Excludes initial world creation, Python, neural inference and PPO.

| Kind | Learner decisions/s |
| --- | ---: |
| move_goal | 11,143 |
| navigate_goal | 7,643 |
| explore | 8,315 |
| dummy | 11,656 |
| bot | 3,118 |
| match | 3,391 |

## Trainer v4, Phase 5 (curriculum engine), 2026-12-14

| Topic | Decision |
| --- | --- |
| Resolution (T3, T8) | Resolve the file beside the run config and embed the expanded plan in the checkpoint. Build all referenced scenarios before episode zero with the current weights. Match inherits game reward and scheduled shaping. Self-play rejects drills. |
| Foundation (T6) | Use 30–300 focus iterations per drill pending Phase 6 calibration. Use 512 completions for the first four gates and 256 for tracking and engagement. One kill in a six-second static drill makes success the deadline metric. Navigation requires both success and median first-goal time, skipping missing times. |
| Mixed drills (T8) | Mix room strafe, jump, random and generated strafe concurrently at 4:2:2:2. Gate on room strafe alone at a provisional mean of 3 kills/min per episode. Mix passive and weak at 3:1 with one kill in 30 seconds across both. Use the run's scripted opponent pool for full play. |
| Progression (T7) | Split the non-focus share by blend weight and add contributions to shared scenarios. A pass wins a timeout tie. Double timed-out and regressed weights by default. Only a regression clears on a passing review. Blend on terminal unlock, keeping the terminal stage name for reporting. |
| Review | Evaluate up to 32 worlds per gated stage (raised from eight after the Phase 6 rehearsal: a six-stage review took about 3 minutes) with separate fixed root seeds, per-world quotas and fresh GRU histories. Arena reset captures current observations, so reuse the seeded streams, discard partial episodes across reviews and restart the streams after process restart. Review the configured sample size independently of training windows. Schedule the next review from completion on the monotonic training clock. |
| Control (T6) | One pending UUID in control.json. Checkpoint changes and acknowledgements at iteration boundaries. Temporary holds redirect focus without relocking stages. Age and samples accrue while held. Advance at the frontier records advanced without a pass or milestone. |
| State and IDs (T10, T16) | Force a checkpoint at transitions, controls and reviews. Use the training stage for that update's model ID and save the next focus in the same checkpoint. All forks reset curriculum and return moments, even with inherited global counters, so changed stages or rewards cannot inherit stale statistics. |
| PPO | Label decisions before step and carry labels with deferred rows. Merge finite raw return moments per scenario. Divide advantages by running population standard deviation (unit divisor for near-zero variance), then apply the existing global standardization. Leave critic targets, warm-up, anchor KL and observations unchanged. Numerical rollback restores return moments alongside optimizer state. |

## Trainer v4, Phase 6 (queue and day config), 2026-12-14

| Topic | Decision |
| --- | --- |
| Queue (T12) | Atomically replace an ordered JSON list. Keep terminal entries until removed. A PID file with an OS lock excludes other runners and releases on process death. A short separate lock serializes edits during training. Resolve references at execution and save the announced folder. Prefer the running entry for latest status. |
| Recovery (T9) | Give each entry a fresh Phase 2 supervisor. Record queue events in each announced run. Continue after failures. Wait for signal handlers before forwarding Ctrl-C, leave the interrupted entry pending and resume its folder first. After runner death, refuse takeover while its announced child is alive. |
| Budgets | Explicit hours or iterations set the total limit and clear the other. Resume permits these two config overrides only. Reapply them on retries before a new checkpoint has captured them. |
| Day run (T3) | Six hours at 96 worlds. Use the six scripted presets from pool.toml with their existing weights, game reward and 50 M step explore and no-target-shot fade. Save every 50 iterations or ten minutes plus transitions and reviews. Keep ten recent checkpoints, every 500th and milestones. Disable recordings to limit disk use; export ONNX at each checkpoint so models can be watched (Claude review). |
| Unlock estimate (T7) | 96 × 128 = 12,288 decisions per iteration. Phase 4 move, navigate, explore and dummy rates of 11,143, 7,643, 8,315 and 11,656/s exclude training. Budget stages 1–5 at the Phase 5 mixed learner rate of 1,300/s at 32 worlds. Estimate engagement from the 96-world match learner rate times the Phase 4 bot/match ratio, 1,700 × 3,118 / 3,391 ≈ 1,563/s. Five caps of 190 and one of 160 give 12,288 × (950 / 1,300 + 160 / 1,563) ≈ 10,238 s or 2.84 hours before overhead. Allow about nine minutes for reviews and saves, then about three hours of blending. Recheck against rehearsal timings. |
| Rehearsal (T6) | Apply positive finite curriculum.iteration_scale once at load, rounding stage minima and maxima and keeping maxima at least one. Save the expanded plan. Leave gates, windows and review timing unchanged pending calibration. |

## Trainer v4, Phase 6 (rehearsal and calibration), 2026-12-14

20-minute rehearsal of `configs/foundation-day.toml` through `fps-queue` and `fps-supervise queue`: 96 worlds, the real foundation curriculum and gates with `curriculum.iteration_scale = 0.1` and reviews every 5 minutes, and an export failure, a crash and a NaN injected at iterations 20, 30 and 50. Separately, a live Ctrl-C test.

| Topic | Decision |
| --- | --- |
| Recovery | The export failure was logged and training continued. The crash at it 30 restarted from it 19 (the last stage-change checkpoint) with identical curriculum state, losing 10 iterations, within one checkpoint interval. The NaN was skipped as a bad minibatch without a rollback. The queue entry ended `done`. A real Ctrl-C to the console running `fps-supervise` (Ctrl-C enabled, as in a terminal) stopped the trainer with a checkpoint, `final.pt` and exit 0, and the supervisor did not restart it. |
| Throughput | Learner decisions/s at 96 worlds with each stage in focus: move/move_search ~3,370, navigate ~3,010, aim_static ~3,140, track ~3,280, engage_passive ~2,290, full_game blend ~2,400. Iterations of 12,288 decisions take ~3.8 s on drills and ~5.4 s with bots. |
| Stage budgets (T7) | `max_iters` 420 for the five drill stages and 340 for engage_passive. Worst case, with every stage timing out, is about 2.7 h plus reviews, so every stage unlocks by about 3 h and the rest of the 6 h run blends. Codex's first estimate (190/160 at 1,300 decisions/s) would have unlocked everything in about 1.3 h. |
| Gates | Random floor (early training episodes, near-uniform policy): move 3%, static dummy 1%, passive bot 3%, weak bot 1%, strafe 0.4 kills/min. Learning is fast on movement: after 19 focus iterations each plus blending, review success was 1.0 on move and 0.91 on move_search (gates 0.85 and 0.80 kept). Navigate reached 0.52 success with a median time-to-goal of 17 s (gate 0.70 and ≤ 25 s kept). The aim, track and engage stages had too few focus iterations to show a curve, so their draft gates stay. The timeout path keeps them in the mix with extra weight. Recalibrate them from the day run. `kills_per_minute` counts dummy kills (actor kills equal `dummy_kills` in dummy drills). |
| Reviews | Raised the review env from 8 to 32 worlds after a six-stage review with 64 episodes each took about 3 minutes on 8 worlds. |
| Open | The keep-awake request could not be checked: `powercfg /requests` needs an elevated prompt. |

## Trainer v4, Phase 6 (day run `found-a`, aim_static timeout), 2026-12-14

| Topic | Decision |
| --- | --- |
| Diagnosis | `aim_static` timed out at success 0.0 (iterations 190–610, 21,273 episodes, no dummy kills). The scenario works (`dummy_kill_records_hit_and_ends_early`; hits were logged early on). The policy stopped firing: shots per episode fell from 3.7 to 0.0 by about iteration 380. The dummy was on screen for only about 0.8 s of 6 s, so about 85% of shots paid the `no_target_shot` penalty (−0.017 after fading), while a hit paid +0.2 and only about 2% of shots hit. A kill needs 5 body hits, so the +1 kill reward was never seen. With no shots there was no aiming signal, and `track` inherited the non-firing policy. |
| New stage `aim_visible` | Placed before `aim_static`: static dummy on screen (`placement = "visible"`, bearing ±35°, 5–15 m), `health = 20`, so one body hit kills. Same rewards, gate success ≥ 0.80 over 512 episodes, `max_iters` 420, blend weight 0.5. Random-policy floor 2.0% (196 episodes) against 0.0% for `static` (384 episodes). Worst-case stage time rises to about 3.2 h. |
| Drill-only `no_target_shot` | Possible without code changes: `Scenario::weights` patches the scenario's `reward` table over the annealed base weights at every episode reset, so `reward = { no_target_shot = 0 }` on a dummy scenario turns the penalty off there only. Matches keep the annealed value. Applied to all six dummy drills (`visible_dummy`, `static`, `strafe`, `jump`, `random`, `generated`); bot scenarios and matches keep the penalty. |

