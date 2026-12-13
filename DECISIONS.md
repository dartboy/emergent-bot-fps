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

## Procedural maps, 2026-12-12 (`sim-0.3.0`, `gen_v1`)

Agreed with the user (spec: `docs/procedural-map-plan.md`):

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
