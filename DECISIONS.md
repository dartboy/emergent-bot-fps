# Build decisions (agreed 2026-12-12)

Source of truth for the port: `rebuild.md` plus the Godot project at
`C:\Users\nmdar\OneDrive\Documents\first-person-prototype` (Godot 4.7, Jolt).

| Topic | Decision |
| --- | --- |
| Scope of first push | Phases 1–3: baseline, headless Rust sim, playable browser build. Vision, recording and ONNX later. |
| Godot traces | Add `scripts/dev/trace_export.gd` to the Godot project (no other Godot changes). User runs Godot headless to produce traces. |
| Visuals | Flat-shaded minimum: solid colours, simple lighting, no textures or shadows. Placeholder box gun. |
| Input | Keyboard/mouse **and** gamepad (Gamepad API) with deadzones, curve, sprint latch and aim assist in phase 3. |
| Location | `C:\dev\fps-rust` (outside OneDrive). |
| Version control | Local git, no remote. Commit at each phase gate. |
| Toolchain | rustc 1.100.1 (MSVC) with `wasm32-unknown-unknown`; `wasm-bindgen-cli` 0.2.130, so the `wasm-bindgen` crate is pinned to `=0.2.130`; Node 26 + Vite. Godot 4.7.2 at `C:\Users\nmdar\Downloads\Godot_v4.7.2-stable_win64.exe\`. |

## Notes from reading the Godot source

- Pawns collide with each other (`CHARACTERS` mask) and the stand-up headroom check includes other pawns.
- Scripted dummies and weapon spread use unseeded RNGs; the port seeds them per world.
- Weapon runs after the pawn each tick, so sprint reads the previous tick's `is_firing` / `is_ads`.
- Mid-air crouch raises the feet (`position.y += old_h - new_h`).
- Mouse look is clamped per frame in Godot; the port clamps the committed tick command at 18°/axis.
- Movement uses Jolt `move_and_slide` (snap 0.35 m, max floor 46°); the Rust capsule-vs-OBB solver will differ slightly, to be measured against traces.

## Phase 2 (headless Rust), 2026-12-12

| Topic | Decision |
| --- | --- |
| Workspace | `crates/sim` (library, only dependency `libm`), `crates/replay` (native runner: Godot parity, bench, tuning export). `crates/vision` and `crates/browser` come in later phases. |
| Numbers | f64 state. Every transcendental function goes through `libm`, so native and wasm32 builds produce the same bits. Packed buffers for JS can narrow to f32 in the adapter. |
| Collision | Port of Godot 4.5's `move_and_slide`, plus a Jolt-style `body_test_motion` (4 × 40 % recovery, exact convex time of impact, contacts within the 0.001 margin). Boxes are rounded by Jolt's convex radius. Parity results and residuals are in `docs/parity.md`. |
| Randomness | SplitMix64 streams per (world seed, kind, actor), version `splitmix64-v1`. Kinds: scripted timing and weapon spread/recoil. |
| Tick order | Respawn timers first, then each pawn in ID order: sample input, look, move, weapon. A pawn's shots see later pawns at their pre-move positions, as in Godot's tree order. |
| Commands | Ten f32 per actor in ID order, plus an optional two-float look assist per actor. Scripted actors ignore their slot unless replay override is on. Scripted output is passed through the f32 wire format, so `applied_inputs()` replays exactly. Replay needs the same seed, because weapon spread and recoil draw from the gameplay streams. |
| Snapshots | `World::snapshot()` / `restore()` clone the whole world. `state_hash()` covers tick, seed, tuning and its change log, every pawn field (timers, latches, previous inputs, lifetimes), weapons, controllers and stream state. |
| Respawn | On death tick + round(respawn_time × 60) + 1, which matches Godot's idle-step timer (died t30, respawned t151). |
| Every pawn has a weapon | Dummies never press fire, so the behaviour matches Godot's weapon-less dummies. Bots will need weapons. |
| Deferred to phase 3 | Aim assist (computes `look_assist`), camera, viewmodel and FOV effects, frame-look preview, settings, and the native/WASM parity run. |
