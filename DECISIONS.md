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
| Toolchain | User installs rustup (MSVC). Then: `wasm32-unknown-unknown` target, `wasm-bindgen-cli` pinned to the crate version, Node 26 + Vite. |

## Notes from reading the Godot source

- Pawns collide with each other (`CHARACTERS` mask) and the stand-up headroom check includes other pawns.
- Scripted dummies and weapon spread use unseeded RNGs; the port seeds them per world.
- Weapon runs after the pawn each tick, so sprint reads the previous tick's `is_firing` / `is_ads`.
- Mid-air crouch raises the feet (`position.y += old_h - new_h`).
- Mouse look is clamped per frame in Godot; the port clamps the committed tick command at 18°/axis.
- Movement uses Jolt `move_and_slide` (snap 0.35 m, max floor 46°); the Rust capsule-vs-OBB solver will differ slightly, to be measured against traces.
