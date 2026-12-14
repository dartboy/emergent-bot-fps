# Plan: procedurally generated symmetric maps

## Current generator rules (gen_v3, 2026-12-13)

This section supersedes the historical implementation plan below. The
playground retains its fixed starts. Generated layouts use the map seed
and profile. Their IDs are `gen_v3:<profile>:<16 lowercase hex digits>`.
Recover gen_v2 from the pre-v3 Git revision. Reject incompatible recordings
before rebuilding them.

- Standard spans 40–80 m and Training spans 20–80 m in 4 m increments.
  The shorter dimension controls feature gates. Fill accounts for pieces
  already placed in the A half. At 20–32 m use tall walls, pillars and a
  mirrored low wall only. Lane repairs can add tall blockers.
- From 36 m, 4–7 m square mesas rise to pillar height (3 m). A 35° ramp
  reaches each top. From 44 m the approach may start with a 10°, 15° or
  20° ramp to a 1.5 m ledge. Ramp feet continue 0.5 m into their base.
  Mesas at least 5 m wide can carry zero to two crates. From 52 m a
  2 × 10 m bridge can join symmetric mesas with 2.5 m clear underneath.
- Keep distinct grid nodes for stacked surfaces. Test capsule clearance
  with a slope correction and connect ramp nodes along their plane and
  into landings. Require reachable decks and mesa tops. Keep the 30%
  ground lane limit. Each standing cell at 3 m must see less than 80%
  of the walkable floor samples on a 5 × 5 lattice, measured from
  standing eye height to 0.1 m above the floor.
- Publish 6–16 floor candidates in adjacent symmetry pairs. Reserve 2 m
  clearance, require 1 m or taller cover within min(6 m, width / 5) and
  keep pickups 6 m away horizontally. Check mutual reachability through
  the reference start. Cross-side pairs must be at least max(10 m, 45%
  of the diagonal) apart with all standing and crouching eye fan rays
  blocked. Require two valid pairs including a symmetric one. The fixed
  fallback uses a fixed candidate stream.
- Generated specs accept `profile` (default `standard`) and `pair_mode`
  (default `mirrored`, or `any` for all valid pairs). The world seed picks
  the pair. Swapping sides exchanges endpoints. Simultaneous respawns
  draw again at the current tick. With a living opponent inside 2 m of
  the previous start, prefer its hidden counterpart, then another sampled
  hidden point at least 2 m away, then the farthest clear point. Equal
  distances favor the later candidate. Never overlap a living pawn.

## Historical gen_v1 handoff

Handoff for an agent implementing seeded, symmetric 1v1 arenas. Written
2026-12-12 against `master` at `45c2e98`. Decisions below were agreed with the
user; anything marked **Implementer's call** is open.

## The project in one paragraph

A single-player browser FPS. The simulation is a deterministic 60 Hz Rust
crate (`crates/sim`, no engine, no physics crate: oriented boxes + a custom
character body). It is compiled to wasm through `crates/browser`
(wasm-bindgen) and driven by a TypeScript + Vite + WebGL2 client
(`client/src`). `crates/replay` is a native CLI (bench, tuning, verify,
gen-fixture). The long-term goal (`rebuild.md`) is to record human
demonstrations and train a neural opponent. **No bot pawn exists yet**
(`rebuild.md:207`); only the vision sensor (`crates/sim/src/vision.rs`).
See `docs/archive/handoff-controls-tuning.md` for running the game and tooling.

## What we are building

- A **map generator in the Rust sim** that turns a `u64` map seed into a
  `Level`: an enclosed arena blockout with two spawns (side A, side B) that is
  exactly symmetric.
- The existing test map **`arena_v1` ("the playground") stays as-is** and stays
  the launch default, with its five scripted dummies and three ammo pickups.
- A **Map section in the Settings menu**: mode (Playground / Procedural), seed
  (shown and editable), player side (A / B / Random), and a **New Map** button
  that generates from a fresh random seed and starts a new round.

### Agreed decisions

| Topic | Decision |
|---|---|
| Map style | Arena blockout: one open, walled arena with generated cover, crates, walls, pillars, platforms/ramps, crawlspaces. |
| Symmetry | Generator picks per seed: **180° point rotation** about the centre or **mirror** across the midline (z = 0). |
| Size | Small–medium, varied by seed: roughly 40–80 m per side. |
| Contents | Outer walls (always), ammo pickups (symmetric, always), verticality (most maps, not all), something to crouch under (most maps, not all). |
| Seeds | Deterministic: same seed + generator version → identical map. Seed shown in Settings and typeable to replay a map. |
| Validation | Reject and retry unless: no line of sight between spawns, every spawn/pickup reachable from both spawns, each spawn has nearby cover. (Bot nav data is **not** in scope.) |
| New Map button | New random seed → regenerate → reset world (respawn both sides, reset health/ammo/pickups) → close menu, playing. |
| Round end | Nothing new. Rounds only change via New Map (or reselecting the mode). Deaths use the existing 2 s respawn at the pawn's own spawn. |
| Opponent | Until the bot exists, a **scripted dummy (Strafe) stands on the opponent spawn**. Actor 1 is reserved as the "opponent slot" so the real bot swaps in by changing its controller only. |
| Sides | Player side selectable (A / B / Random). The map spec (seed + side) is stored in recordings so replays rebuild exactly. |
| Playground switch | Mode selector in Settings. Playground is the default at launch. |

## Where things are today

- **Level**: `crates/sim/src/level.rs`. `Level { id: &'static str, boxes:
  Vec<Obb>, player_spawn, dummy_spawns, pickup_spawns }` (`:80`).
  `Level::arena()` (`:93`) builds `arena_v1` with an `add` closure that assigns
  box ids in push order. `ARENA_LEVEL_ID` (`:7`). `SurfaceKind` is Floor / Wall /
  Cover. The renderer colours by kind.
- **World**: `crates/sim/src/world.rs`. `WorldConfig { seed, tuning, populate }`
  (`:80`). `World::new` hardcodes `Level::arena()` (`:126`), adds the player as
  actor 0 (External) and the dummies (Scripted). Pawns respawn at the fixed
  `spawn_pos` they were created with (`pawn.rs:557`), which already gives
  "respawn on your own side" for free. `respawn_all` is at `:273`.
- **RNG**: `crates/sim/src/rng.rs`. Splitmix64 streams via
  `Rng::stream(seed, StreamKind, actor)`. `StreamKind` has `Script = 1` and
  `Weapon = 2`. There is no `rand` crate; don't add one.
- **Pickups**: `crates/sim/src/pickup.rs`. `PickupSpawn { kind: Ammo, base }`.
  Pickups never block movement.
- **Browser adapter**: `crates/browser/src/lib.rs`. `Sim::with_tuning(seed,
  tuning_json)` (`:160`). The layout JSON publishes `level_id` (`:221`).
  `boxes_ptr` is documented as "published once, never changes" (`:266`), which
  stays true **per Sim instance** because a new map means a new `Sim`.
- **Client**: `client/src/sim.ts` `SimHost.reset(seed, tuningJson)` (`:81`)
  replaces the wasm `Sim`. `client/src/main.ts` reads `host.boxes()` **once**
  into a `const boxes` (`:86`) and builds `levelModels` once (`:365-380`).
  This must become rebuildable. Recording start (`main.ts:260-292`) is the
  existing "reset the world" pattern to copy (reset → `assist_reset` →
  `refreshPawns` → `fx.clear` → `cam.reset`).
- **Menus**: `client/src/menus.ts`, hand-built DOM. `buildSettings` (`:235`),
  hooks interface `MenuHooks` (`:10-27`), wired in `main.ts:111-125`. The
  `locked` hook (`main.ts:105`) already blocks dev tuning while recording;
  reuse it for New Map.
- **Settings persistence**: `client/src/settings.ts` (`DEFAULTS`, localStorage
  key `fps.settings.v1`).
- **Recording / replay**: the client recording object (`main.ts:25`, `:280`)
  and `crates/replay/src/recording.rs` (`:48` version check, `:233` writes
  `level_id`).
- **Versioning**: `SIM_VERSION = "sim-0.2.0"` (`crates/sim/src/lib.rs:31`).

### Movement limits the generator must respect

Read these from `Tuning::default()` and constants. Don't copy the numbers, since
tuning can change.

| Value | Default | Source | Used for |
|---|---|---|---|
| Pawn radius | 0.4 m | `pawn.rs:15` `RADIUS` | Min passage width ≥ 2·r + 0.4 = 1.2 m (use 1.5 m). |
| Stand height | 1.8 m | `tuning.stand_height` | Crawlspace clearance must be < this. |
| Crouch height | 1.1 m | `tuning.crouch_height` | Crawlspace clearance must be > this (arena uses 1.25 m). |
| Jump height | 1.1 m | `tuning.jump_height` | Max ledge a pawn can jump onto. Use ≤ 0.9 m for "reachable by jump" in validation, to leave margin. |
| Floor snap | 0.35 m | `body.rs:10` | Step-down tolerance. **Implementer's call:** verify whether the body steps *up* at all. If not, any ledge > ~0.05 m needs a jump or ramp. |
| Max floor angle | 46° | `body.rs:15` | Ramps must be well under this (use 10°–25°). |

Proven-good piece sizes already exist in `arena_v1`: 1.0 m crouch cover,
1.2 m jumpable crate, 2.5 m full wall, a 0.8 m platform with a 10° ramp, and a
crawlspace with 1.25 m clearance. Start the generator's kit from these.

## Design

### 1. Map spec and level plumbing (sim)

```rust
// crates/sim/src/level.rs (or a new mapgen.rs)
pub enum MapSpec {
    Arena,                                     // arena_v1, unchanged
    Generated { map_seed: u64, player_side: Side },
}
pub enum Side { A, B }
pub enum Symmetry { Rotate180, MirrorZ }
```

- Add `map: MapSpec` to `WorldConfig`, with default `MapSpec::Arena`.
  `World::new` calls `Level::from_spec(&config.map)`.
- The **map seed is separate from the world seed.** The world seed still drives
  weapon spread and scripts, so the same map can be replayed with other
  gameplay randomness, and the reverse.
- `Level.id` becomes an owned `String`. Generated ids look like
  `gen_v1:<map_seed hex>`, where `gen_v1` is the generator version (see
  Versioning).
- Add to `Level`: `symmetry: Option<Symmetry>` and `spawns: [SpawnPoint; 2]`
  (A and B; `None`/unused for the arena). Keep `player_spawn`,
  `dummy_spawns` and `pickup_spawns` so the arena path doesn't change.
- **Generated population**:
  - Actor 0 is the player (External) at the chosen side's spawn.
  - Actor 1 is the opponent slot: a `Dummy` with `Scripted(Strafe)` at the other
    spawn, yaw facing the player spawn.
  - Leave a comment and a single `opponent_controller()` function so the future
    bot only changes the controller.
  - No other dummies on generated maps.
- **The arena must stay byte-identical.** Existing `arena_v1` state hashes and
  `fixtures/parity/*.json` must still pass unchanged. If they don't, the
  refactor changed behaviour. Fix that; don't regenerate fixtures.

### 2. Generator algorithm (sim, `crates/sim/src/mapgen.rs`)

Deterministic, pure function: `generate(map_seed: u64, tuning: &Tuning) ->
GeneratedMap`. Use `Rng::stream(map_seed, StreamKind::MapGen /* = 3 */, 0)`.
Add the new `StreamKind` variant; existing streams are untouched.

**Determinism rules:**
- Snap every position and size to a 0.25 m grid. Ramp angles come from a fixed
  list (10°, 15°, 20°).
- Iterate `Vec`s in index order only; no `HashMap` iteration.
- Use `libm`/`crate::math` only.
- The result must be identical on native and wasm. This is covered by a parity
  fixture (Testing).

**Pipeline:**

1. **Roll map parameters**:
   - Symmetry: 50/50 Rotate180 / MirrorZ.
   - Footprint: width and depth each 40–80 m in 4 m steps. Depth is the
     spawn-to-spawn axis; bias it ≥ width.
   - Cover density.
   - `has_verticality`: ~80% of maps.
   - `has_crawlspace`: ~70% of maps.
   - Ammo pair count: 1–2, plus an optional centre pickup.

   Put the probabilities in a `MapGenParams` struct with defaults, so they are
   easy to tune.
2. **Shell**: floor, then four outer walls 5 m tall, matching `arena()`'s
   construction (walls outside the floor edge).
3. **Spawns**:
   - Side A is at `(0, 0.05, +depth/2 − 4)`, yaw facing −z. Optionally shift x
     by ±(0…width/4).
   - Side B = S(A), where S is the symmetry transform.
   - Keep a clear radius of 2 m around each spawn.
4. **Half-map fill**: place pieces only in the A half (z > margin).
   - Use a coarse occupancy grid (0.5 m cells) to prevent overlaps and keep
     ≥ 1.5 m walkable gaps.
   - Placement order:
     1. **Spawn cover**: 1–2 pieces within 3–6 m of spawn A, at least one
        ≥ 1.0 m tall, and not directly between spawn and the arena centre.
     2. **Verticality** (if rolled): a platform 0.8–1.6 m tall. Every platform
        needs at least one ramp. Taller platforms may also get a crate
        staircase (≤ 0.9 m per step).
     3. **Crawlspace** (if rolled): roof slab + two side walls, clearance
        `= crouch_height + 0.15`, length 4–8 m.
     4. **General cover**: low walls (1.0 m), crates (1.2 m), full walls
        (2.5 m, 3–8 m long), pillars (1×1×3 m). Place until density is
        reached.
   - Piece yaw is 0° or 90° only. Ramps add a pitch about their local x axis.
5. **Centre feature (optional)**: one piece centred on the origin that is
   invariant under S, e.g. a pillar cluster or a cross-shaped low wall. It
   blocks the dead-centre sightline and keeps the midline from feeling empty.
6. **Symmetrize**: for every A-half piece emit S(piece).
   - Work on a small **piece description** (`centre, size, yaw_quadrant,
     pitch, kind`), not on `Obb`.
   - Transform the description, then convert to `Obb` at the end. This sidesteps
     reflecting a rotation basis.
   - Rotate180: `(x, z) → (−x, −z)`, `yaw → yaw + 180°`.
   - MirrorZ: `(x, z) → (x, −z)`, `yaw → 180° − yaw`. A ramp's rise direction
     flips with it.
   - Box ids: A pieces first, then their mirrors in the same order. Ids stay
     stable for a given seed.
7. **Pickups**: place in the A half on reachable floor or platform tops,
   ≥ 6 m from spawn A, then mirror. Put the optional centre pickup only on an
   S-invariant point.
8. **Validate** (next section). On failure, re-roll with
   `Rng::stream(map_seed ^ attempt_salt(attempt), MapGen, 0)` for up to 32
   attempts. If every attempt fails, emit a **fallback layout**: the shell plus
   a fixed, known-valid symmetric cover set. This guarantees a map for every
   seed. Record `attempts` in the result for diagnostics.

### 3. Validation (sim)

All checks are deterministic and run on the generated boxes.

- **No spawn-to-spawn line of sight**:
  - Cast rays between the two spawns' eye points: stand eye height plus
    crouch eye.
  - Use a small fan of offsets (±0.5 m lateral). Every ray must hit a box.
  - Reuse the existing ray-vs-OBB code that shots use. Find it in `geom.rs` /
    `world.rs` `raycast_*`; don't write a new intersector.
- **Reachability**:
  - Build a walkability grid at 0.5 m: floor cells plus platform-top cells,
    with a node per surface height.
  - A cell is walkable if a pawn radius 0.4 fits and nothing above lies within
    `crouch_height` (crouch-only cells are allowed and marked).
  - Edges:
    - same height: neighbour
    - along a ramp's footprint: up or down
    - up ≤ 0.9 m (jump)
    - down any height
  - BFS from spawn A must reach spawn B and every pickup. By symmetry, B
    reaching A follows, but assert it in tests.
- **Spawn cover**: some cover piece ≥ 1.0 m tall within 6 m of each spawn, and
  the spawn's 2 m clear radius is free and walkable.
- **Implementer's call**: also reject maps with too little cover overall, e.g.
  a long uninterrupted floor-level sightline across most of the arena. Keep the
  threshold in `MapGenParams`.

### 4. Browser adapter (`crates/browser/src/lib.rs`)

- Add a constructor:
  `Sim::with_map(seed: u64, tuning_json: &str, map_json: &str)`.
  - `map_json` is `{"kind":"arena"}` or
    `{"kind":"generated","map_seed":"<u64 as decimal string>","side":"A"|"B"}`.
    Send the u64 as a string to avoid f64 precision loss.
  - Keep `with_tuning` delegating with arena.
- Layout JSON gains `map` (the spec echoed back), `symmetry`, and
  `generator_attempts`. `level_id` comes from `level.id` instead of
  `ARENA_LEVEL_ID`.
- The boxes buffer is still built once per `Sim`. No change to "published
  once".

### 5. Client

- `SimHost.reset(seed, tuningJson, mapJson = '{"kind":"arena"}')`
  (`client/src/sim.ts:81`).
- `main.ts`:
  - Make `boxes` a `let`.
  - Extract the `levelModels` build into `rebuildLevel()`.
  - Add `startRound(map)`:
    1. `host.reset(seed, host.sim.tuning_json(), mapJson)`.
    2. `host.sim.assist_reset()`, `vision_reset()`, `refreshPawns()`,
       `rebuildLevel()`, `fx.clear()`, `cam.reset()`.
    3. Show a toast with the map id, seed and side.
    4. Resume play.
  - Recording start should call the same function with the current map, so it
    records the map in use and not always the arena.
- **Settings menu** (`menus.ts` `buildSettings`): add a "Map" group:
  - **Mode** select: Playground / Procedural. Changing it starts a round on that
    map. For Procedural, use the current seed (or a random one if none).
  - **Seed** text input (decimal or `0x` hex, parsed to BigInt) plus an
    **Apply** button. It shows the current map seed and is disabled in
    Playground mode.
  - **Side** select: A / B / Random. Random is resolved at round start, and the
    resolved side is what gets recorded.
  - **New Map** button: `crypto.getRandomValues` → new u64 seed → mode becomes
    Procedural → `startRound` → `show("playing")`.
  - Add hooks to `MenuHooks`: `newMap()`, `applyMap(spec)`, `currentMap()`.
  - While recording, the `locked` hook disables these controls with the
    existing message style. Changing the map mid-recording would break replay.
- **Persist** `map_mode`, `map_seed` (string) and `map_side` in `settings.ts`
  `DEFAULTS`. On page load, start in the persisted mode. The default is
  Playground, so a fresh install launches into the playground. **Implementer's
  call:** whether reload should restore the last procedural map; the
  recommended default is yes.
- **Pause menu** (optional, small): show the current map id/seed in the pause
  header so the user can note a seed.

### 6. Recording and replay

- Recording object (`main.ts:25`) and `crates/replay/src/recording.rs`: add
  `map` (the spec, including `map_seed` as a string and the resolved `side`).
  `level_id` stays for display and checks.
- `replay verify` rebuilds the world with `WorldConfig.map` from the
  recording. Recordings without `map` are treated as `Arena`, so old recordings
  keep working.
- New CLI command, `replay mapgen`:
  - `--seed <u64>` prints the parameters, symmetry, attempts and an ASCII
    top-down view (boxes rasterized at 1 m, with heights as digits and S/P
    markers).
  - `--count N --start <seed>` sweeps seeds and reports rejection rate,
    fallback count and worst-case generation time.

  This is the main debugging tool. Build it before the client UI.

## Versioning and rules (from the existing handoff docs)

- Add `MAPGEN_VERSION = "gen_v1"` next to `RNG_STREAM_VERSION`. Bump it whenever
  the output for a given seed changes. It is part of the level id, so old
  recordings fail loudly instead of silently replaying on a different map.
- Bump `SIM_VERSION` (`crates/sim/src/lib.rs:31`), since the recording schema
  and world construction change.
- Arena parity fixtures must not change. Add a new parity fixture for one
  generated seed with each symmetry.
- Update `rebuild.md` (Level section around `:215`, input sources, and the dev
  panel / settings list), and add a dated row to `DECISIONS.md` for the
  agreed decisions above.
- Commit on `master`, following the existing workflow.

## Testing

Add to `crates/sim/tests/`, e.g. `mapgen.rs`:

1. **Deterministic**: the same seed generates twice and produces identical
   `boxes`, spawns and pickups (compare with `==`). Different seeds differ.
2. **Symmetric**: for each box/pickup there is a partner equal to S(it) within
   1e-9, and spawns map to each other. Run over 200 seeds.
3. **Valid**: over 1000 seeds, every map passes validation. Assert the fallback
   rate is < 1%; tune the generator until it is.
4. **Constraints**: no box intersects the spawn clear radius. Crawlspace
   clearance is in (crouch_height, stand_height). Ramp angles are < 46°. Every
   piece is inside the walls.
5. **Arena unchanged**: existing `determinism.rs` / `movement_pickups.rs` and
   parity fixtures pass untouched.
6. **Snapshot test on a generated map**: same as the arena snapshot test.
7. **Physical reachability smoke test** (stronger than the grid BFS): for a
   handful of seeds, drive a scripted pawn up each generated ramp and onto each
   platform using the real body. This catches grid-vs-physics disagreement.
8. Client: run `npm --prefix client run typecheck` and `parity`. In the
   browser, check New Map, the seed round-trip (type the seed, get the same
   map), and side B spawn. Also check that recording on a generated map
   verifies with `replay verify`.

Performance target: generation plus validation in < 10 ms in wasm for the
worst seed in a 1000-seed sweep (measure with `replay mapgen --count`).

## Suggested phases

1. **Plumbing**: `MapSpec`, `WorldConfig.map`, `Level.id: String`, spawns
   array. Arena still byte-identical, all existing tests green.
2. **Generator + validation + `replay mapgen`**, with tests 1–4 and 6. Iterate
   on the ASCII view until maps look right.
3. **Browser adapter + client rebuild path**: `with_map`, `rebuildLevel()`,
   `startRound()`, opponent dummy on the other spawn.
4. **Settings UI**: Map group, New Map, seed input, side select, persistence,
   recording lock.
5. **Recording/replay integration, versions, docs, fixtures**, then test 7 and
   the browser checks.

## Out of scope / later

- The real bot (neural or scripted AI), bot navigation data, and round
  scoring or win conditions.
- More map styles (rooms and corridors, lanes, terrain).
- Size/density sliders in Settings. `MapGenParams` is the hook for them.
