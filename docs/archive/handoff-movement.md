# Handoff: extending the movement system

Context for the next agent, who will extend player movement. Written 2026-12-13
on `master` at `6b0a34f`, after procedural maps landed (`sim-0.3.0`,
`gen_v1`). For running the game, the in-game tools and the tuning workflow,
read `docs/archive/handoff-controls-tuning.md` first. Its "Running it" and "Rules"
sections still apply.

## State of the project

- **The game:** a deterministic 60 Hz Rust sim (`crates/sim`), compiled to wasm
  (`crates/browser`) and driven by a TS/WebGL2 client (`client/src`).
  `crates/replay` is the native CLI.
- **The Rust sim is the source of truth.** Movement feel may change freely
  (`DECISIONS.md`, "Source of truth").
- **Maps:**
  - Settings → Map switches between the playground (`arena_v1`, the default:
    scripted dummies, crawlspace, ramp) and seeded symmetric generated arenas.
  - **New Map** starts a new round.
  - On generated maps, actor 1 is a scripted Strafe dummy standing in for the
    future bot.
- **Not built yet:** the bot (a neural opponent trained on recorded
  demonstrations, see `rebuild.md` and `docs/archive/handoff-bot-training.md`).

## Where movement lives

- **`crates/sim/src/pawn.rs`:**
  - `Pawn::simulate` (`:305`) is the per-tick movement: timers, coyote time,
    jump buffer, sprint/crouch/slide gates, jump with asymmetric gravity
    (`:431`), and landing.
  - Helpers: `target_speed` (`:476`), `update_crouch` / `can_stand` (`:494`,
    `:518`), and hitboxes (`:532`).
  - `MoveState` (`:31`) has Idle, Walk, Sprint, Crouch, Air, Slide, Dead and
    CrouchSprint. Its numeric values are part of the browser layout.
  - `RADIUS = 0.4`.
- **`crates/sim/src/body.rs`:**
  - Character body: Godot-style move-and-slide with floor snap 0.35 m, max
    floor angle 46°, and 6 slides.
  - **There is no step-up.** Any ledge needs a jump (tested by
    `low_platforms_need_a_jump`).
- **`crates/sim/src/collide.rs`** and **`geom.rs`:** contact recovery and
  ray/OBB intersection.
- **`crates/sim/src/tuning.rs`:** every movement number is a tuning value, in
  the groups Movement, Jump and Crouch. Each value gets a dev-panel slider
  (F1) and a live-adjust target automatically.
- **`crates/sim/src/input.rs`:**
  - The command is a 10-float array
    `[move.x, move.y, look.x, look.y, fire, ads, jump, crouch, sprint, reload]`.
  - Adding a button changes the recording format and the bot's action space.
    Avoid that unless a new action is really needed; if so, update
    `rebuild.md`'s input section.
- **Client:**
  - `client/src/camera.ts` handles slide FOV and landing dip.
  - `client/src/main.ts` has the `MOVE_STATES` list (`:24`) and the debug
    readout.
  - `client/src/sim.ts` has the pawn field layout.
  - `client/src/bindings.ts` holds rebindable actions.

## Existing movement rules

These are in `DECISIONS.md` under "Movement, pickups and controls". Keep them
or change them on purpose.

- **Sprint-jump landing slide:** `sprint_airborne` is remembered from take-off.
  Holding crouch on the first floor tick slides. A walking jump or a slide-jump
  never qualifies.
- **Crouch sprint:** uses its own speed, `crouch_sprint_speed`. Its gates mirror
  sprint's.
- **Slide:** gated by `slide_min_start_speed` and a cooldown. Slide-jump keeps
  horizontal momentum.

## Things that will bite

1. **Map generation depends on movement.**
   - `crates/sim/src/mapgen.rs` validates reachability with fixed movement
     limits. It takes these from `Tuning::default()`, not live tuning:
     - no step-up
     - rises above 0.3 m count as a jump, with a 0.9 m maximum
     - crawlspace clearance is `crouch_height + 0.15`
     - platforms are reachable by ramp only
   - If you change jump height, crouch height or radius, or add step-up or
     mantling:
     1. Update the reachability rules there.
     2. Bump `MAPGEN_VERSION`.
     3. Update `generator_output_is_pinned` in `crates/sim/tests/mapgen.rs`.
     4. Regenerate the generated-map parity fixtures.
   - Then run `cargo run -p replay -- mapgen --count 1000` and keep the
     fallback rate under 1%.
2. **Determinism:**
   - Use only `crate::math`/`libm`, with no platform float functions.
   - New pawn state must go into the state hash and snapshots (see
     `rebuild.md`, snapshot test).
   - Native and wasm must match, which `npm --prefix client run parity` checks.
3. **On any behaviour change:**
   1. Bump `SIM_VERSION` (`crates/sim/src/lib.rs:35`).
   2. Regenerate the parity fixtures (`replay gen-fixture`). Re-record
      `browser_session_v1.json` in the browser if movement inputs changed.
   3. Update `rebuild.md`.
   4. Add a dated row to `DECISIONS.md`.

   The old arena fixtures still say `sim-0.2.0`. `replay verify` warns about
   them but passes. Regenerate them with your bump.
4. **New `MoveState` or pawn flags** change the browser layout. Update
   `crates/browser/src/lib.rs`, `client/src/sim.ts` and `MOVE_STATES` in
   `main.ts` together.
5. **The vision sensor** (`vision.rs`) derives walkability from surface normals
   and has a `CLIMBABLE` flag bit (`level.rs` `flags`) that is reserved and
   unused. Use it if you add climbing or mantling, and note it in the
   observation-format section of `rebuild.md`.
6. **Feel can only be judged by the user.** Automated browsers have no pointer
   lock, so make changes tunable (new `tuning!` entries) and let the user dial
   them in with live adjust.

## Tests and checks

- `cargo test --workspace`. The movement tests are in
  `crates/sim/tests/movement_pickups.rs`; add new ones there, using its
  `solo()` and `step()` helpers.
- `npm --prefix client run typecheck` and `npm --prefix client run parity`.
- In the browser, use launch config `client` (5173) or `client-5174`. Try new
  moves on the playground first, then on a few generated seeds (Settings → Map,
  type a seed).
