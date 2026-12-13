# Handoff: dialing in the controls

> Superseded for the next phase by `docs/handoff-bot-training.md`. Still accurate
> for the mouse-look pipeline and tuning workflow; key bindings are now
> rebindable (Controls menu), so the fixed keys below are only the defaults.

Context for an agent helping the user tune game feel (mouse look, movement,
camera, gun) in the browser build. Written 2026-12-12 after the live-adjust and
bot-vision work landed on `master` (commits `681ad73`, `c71245f`).

## The project in one paragraph

A single-player browser FPS ported from a Godot prototype. The simulation is a
deterministic 60 Hz Rust crate (`crates/sim`). It's compiled to wasm through
`crates/browser` (wasm-bindgen) and driven by a TypeScript + Vite + WebGL2
client (`client/src`). `crates/replay` is a native CLI covering Godot parity,
bench, tuning dump and recording verification. Long-term goal (`rebuild.md`):
record human demonstrations and run a neural opponent locally. Phases 1–3 are
done (`DECISIONS.md`). Bot vision now exists as a sensor; recording of
observations and ONNX are later.

## Running it

```powershell
npm --prefix client run dev
```

- This builds wasm (`client/scripts/build-wasm.mjs`) and starts Vite on 5173. `.claude/launch.json` has a `client` config for 5173. It also has an uncommitted `client-5174` config (`--bypass-lock`) for when another session already holds 5173.
- After changing Rust, the dev script must rebuild wasm, so restart it or run `node client/scripts/build-wasm.mjs`.
- Automated browsers refuse pointer lock. The game then falls back to drag-to-look, so **raw mouse input and real mouse feel can't be verified by an agent**. Only the user can judge feel. Your job is to make changes fast and explain them.
- `window.__game` exposes `host`, `input`, `menus`, `live`, `pawns`, `rawMouseActive`, `resume()`, `pause()` for scripted checks.
- The browser tools' `key` action sends events with an empty `code`. Live-adjust keys fall back to `e.key`, but other bindings (e.g. KeyP) won't respond to synthetic keys.

## Tools the user now has in game

- **Live adjust** (Settings, off by default)
  - Two slots, each bound to any player setting or any dev tuning value. `[` and `]` step slot A; `-` and `=` (numpad too) step slot B. Shift steps ×10, and holding a key repeats.
  - The top-right panel shows the value and where it sits in its range.
  - Code: `client/src/liveadjust.ts`. Key routing: `LIVE_KEYS` in `client/src/input.ts`. Dropdowns: `liveSelect` in `client/src/menus.ts`.
  - Player settings persist in localStorage (`fps.settings.v1`).
  - Dev tuning values are session-only. Keep them via Dev panel → Save preset (`fps.presets.v1`) or Copy JSON. They're locked while recording.
- **Look sensitivity:** `mouse_sensitivity` (horizontal; degrees per count = value × 0.022) and `mouse_pitch_ratio` (vertical multiplier, default 1.0). The user chose a base + ratio design over two independent sliders. `ads_sensitivity_mult` scales both.
- **Raw mouse input** (default on): pointer lock requests `unadjustedMovement` to bypass Windows "Enhance pointer precision". It falls back to plain lock on `NotSupportedError` (`resume()` in `client/src/main.ts`). It applies on the next capture.
- **Bot vision** (Dev panel toggle): the real 96×96 sensor, `crates/sim/src/vision.rs`, shown at 2x. It doesn't matter for tuning except as a curiosity.

## Mouse look pipeline (where "floaty" could come from)

1. **Accumulate:** `mousemove` adds `movementX/Y` to `mouseAccum` (`input.ts`, constructor).
2. **Convert, every rAF frame:** `Input.frame` computes `k = 0.022 × mouse_sensitivity × adsMult` in degrees. Y is also multiplied by `mouse_pitch_ratio` and the invert flag. There's no acceleration and no smoothing.
3. **Clamp, per tick:** `tickHuman = clamp(tickHuman + mouse, ±max_turn_rate × 1/60)`.
   - **Look beyond the clamp is discarded.** The design intent is that humans can't out-turn bots.
   - Default 1080 °/s gives 18° per tick. At sens 2.0 that's about 409 counts per tick before clipping.
   - The user chose to keep the cap and tune `max_turn_rate` live (up to 3600) rather than exempt the mouse.
   - If they still feel clipping, the follow-up is a mouse-only exemption. That needs a sim change, because commands are normalized by `max_turn_rate` (`pawn.rs` `physics_process`: `k = max_turn_rate × dt`). It would also affect recordings and parity, so discuss it first.
4. **Preview:** the camera uses the sim's yaw/pitch minus the not-yet-committed `previewDeg()`, every frame, with no lerp (`main.ts` "player pose"). Rotation should feel immediate.
5. **Commit:** `sampleTick` writes the normalized look into the command, and `sim.step` applies it.

### Other camera motion that can read as "detached"

- **Body position:** interpolated between ticks (`alpha = acc / DT`), so it lags up to one tick (16.7 ms) behind rotation, which is immediate.
- **`camera.ts`:**
  - eye-height lerp, rate 25/s
  - landing spring (k = 160), scaled by `land_dip_scale`
  - head bob: `head_bob_amount`, `head_bob_freq`
  - FOV lerp: `fov_lerp_speed`, `sprint_fov_add`, `slide_fov_add`, `ads_fov_mult`
- **Recoil:** `recoil_pitch`, `recoil_yaw`, `recoil_recovery`, `recoil_return_fraction`, `ads_recoil_mult`. These move the view while firing.
- **Viewmodel sway:** `client/src/viewmodel.ts`.
- **Frame pacing:** `MAX_CATCHUP = 5`. The debug readout (F3) shows fps and overruns.
- **Aim assist is gamepad-only** (`input.device === "pad" && settings.aim_assist`). It never touches the mouse. If the user wants it gone entirely, the setting is in Settings.

Quick experiments to offer when the mouse feels floaty:

- Set `head_bob_amount` and `land_dip_scale` to 0.
- Raise `max_turn_rate`.
- Check Windows pointer precision is off, or that raw input took effect (`__game.rawMouseActive`).
- Try a higher monitor refresh rate.

## Tuning values (`crates/sim/src/tuning.rs`, one macro: default, min, max, step)

| Area | Values |
| --- | --- |
| Movement | `walk_speed` 5.0, `sprint_speed` 7.5, `crouch_speed` 2.6, `ads_move_mult` 0.6, `ground_accel` 70, `ground_decel` 55, `air_accel` 14, `sprint_forward_threshold` 0.5 |
| Jump | `jump_height` 1.1, `jump_peak_time` 0.33, `jump_fall_time` 0.28, `coyote_time` 0.1, `jump_buffer_time` 0.12 |
| Crouch / slide | `stand_height` 1.8, `crouch_height` 1.1, `crouch_transition_speed` 10, `slide_boost` 3, `slide_max_speed` 11, `slide_friction` 7, `slide_min_start_speed` 5.5, `slide_max_time` 1.0, `slide_cooldown` 0.4, `slide_steer` 2 |
| Camera | `max_turn_rate` 1080, `sprint_fov_add` 6, `slide_fov_add` 10, `ads_fov_mult` 0.72, `fov_lerp_speed` 12, `head_bob_amount` 0.035, `head_bob_freq` 1.8, `land_dip_scale` 0.012, `stick_look_rate` 200, `stick_pitch_ratio` 0.7 |
| Gun | `fire_rate_rpm` 600, `ads_time` 0.18, `hip_spread` 1.2, `ads_spread` 0.15, `move_spread` 1.5, `air_spread` 3, bloom (`bloom_per_shot` 0.25, `bloom_max` 2.5, `bloom_recovery` 6), recoil (see above) |
| Aim assist (pad) | `assist_*` |

Player settings (client-only, `client/src/settings.ts` plus `SETTING_SLIDERS` in `liveadjust.ts`): `fov` 90, `mouse_sensitivity` 2.0, `mouse_pitch_ratio` 1.0, `ads_sensitivity_mult` 0.8, stick sensitivity, deadzones and curve, `invert_y`, `crouch_toggle`, `aim_assist`, `raw_mouse`.

## Rules when changing things

- **Determinism matters.** Tuning values are part of the state hash, and `set_tuning` changes are logged. Recordings store starting tuning.
- **Changing defaults in `tuning.rs` may break Godot parity.** Before committing new defaults, run these and see whether parity fixtures depend on defaults:

  ```powershell
  cargo run -p replay -- parity
  ```

  ```powershell
  npm --prefix client run parity
  ```

  If the fixtures depend on defaults, say so and agree an approach with the user, for example keeping the Godot values for parity and storing a "feel" preset separately. Bump `SIM_VERSION` (`crates/sim/src/lib.rs`) if sim behaviour changes.
- **Client-only feel changes are cheap and safe:** settings defaults, camera.ts smoothing constants, viewmodel. They don't affect the sim, recordings or parity.
- **Tests:**

  ```powershell
  cargo test --workspace
  ```

  ```powershell
  npm --prefix client run typecheck
  ```

- Commit on `master` (the repo's only branch), with the attribution line the session gives you.
- Docs to keep current: `docs/browser.md` (controls, live adjust, mouse notes).

## Suggested workflow with the user

1. Ask what feels off, and in which situation (flicks, tracking, strafing, after landing, while sprinting, ADS).
2. Set live-adjust slots to the two most likely values and have them sweep while playing. Ask for the numbers they settle on.
3. Turn the settled numbers into presets or new defaults (respecting the parity rule above). For anything the sliders can't reach (smoothing constants in `camera.ts`, the turn cap behaviour), propose a code change and explain the trade-off.
