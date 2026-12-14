# Handoff v3-A: map generator v3 (tall pieces, training profile, LOS-free spawns)

Read `docs/archive/plan-arena-v3.md` first, especially contracts C1 and C6 and the ownership matrix. Read `docs/archive/procedural-map-plan.md` and the "Procedural maps" rows in `DECISIONS.md`. Your branch is `v3/a-mapgen`.

## You own

- `crates/sim/src/mapgen.rs` and `level.rs`.
- The spawn and respawn selection code in `crates/sim/src/world.rs`.
- Map-spec parsing in `crates/browser/src/lib.rs`, so that a `profile` is accepted.
- `crates/sim/src/lib.rs`, module lines only.

Do not touch `bot/`, `arena-env`, `client` or `replay`.

## Facts you need (as of the base commit)

- Everything is an oriented box (`Obb`, `level.rs`). There is no heightfield and no step-up: the body never steps up, so ramps must start below floor level, as they already do by 0.5 m.
- Floor limit is 46° (`body.rs`), so 35° slopes are walkable.
- Climb reaches 2.2 m from the current feet and mantle 1.6 m (`tuning.rs`). A 3 m mesa face is **not** climbable from the floor, but it is from a 1.5 m ledge. Treat climbs as optional shortcuts: reachability validation should not depend on them.
- `RAMP_ANGLES = [10,15,20]`, `PLATFORM_HEIGHTS = [0.75..1.5]`, `RAMP_THICKNESS 0.25`, and `platform_with_ramp()` (around line 655).
- The pillar is 1×3×1 m, inline at around line 753. Promote it to `PILLAR_HEIGHT = 3.0` and reuse that as the mesa height.
- Validation: `WalkGrid::build`, a reachability check, `spawn_los_clear` (six eye-to-eye rays), the open-lane rule, and the `Reject` enum.
- `MapGenParams` already has density "per 100 m² of the A half", so density scales with area. What doesn't scale yet are the fixed features (centre feature, crawlspace, verticality) and the spawn distances.

## Tasks

1. **Profiles (C1).**
   - `MapGenParams::for_profile`: Standard is today's defaults; Training is `size_min 20` and `size_max 80`.
   - `generate_profile`, and level id `gen_v3:<profile>:<hex16>`.
   - Archive gen_v2 in Git only. Carry profile and pair_mode through C1.
   - `MAPGEN_VERSION = "gen_v3"`.
2. **35° ramps.** Add `STEEP_RAMP_ANGLE = 35.0`. Use it for ramps ending at 3 m, including the second tier. Low platforms keep picking from {10, 15, 20}.
3. **Tall pieces**, gated by arena size (suggested gates, tune them):
   - **Mesa** (≥ 36 m): a 3 m top, 4–8 m across, with one 35° ramp (run ≈ 4.3 m). The top surface is walkable.
   - **Two-tier** (≥ 44 m): a ramp at {10, 15, 20} to a 1.5 m ledge, then 35° to 3 m.
   - **Bridge** (≥ 52 m): a 1.5–2 m wide walkway at 3 m joining a mesa to its symmetric twin, or to another mesa. Leave clearance under it of at least crouch height, or make the space under it solid.
   - **Top cover**: 0–2 low walls or crates on any mesa top of at least 5 m.

   At 20–32 m, only pillars, tall cover and one or two low walls appear: no mesas, crawlspace or centre feature. Keep density per area roughly constant across sizes.
4. **Validation updates.**
   - Allow extra rise only along a continuous walkable ramp surface. Keep side edges blocked. Track separate walkable heights and headroom under bridges or use solid undersides for v3.
   - Reachability covers mesa tops.
   - Add an **elevated sightline rule**: from each walkable cell at 3 m, the fraction of the arena floor visible (sampled rays) stays under a threshold, so top cover is what makes a mesa legal.
   - Add `Reject` variants as needed.
5. **Spawn candidates (C1).**
   - Generate 6–16 candidates, mirrored under the layout's symmetry so that fairness holds pairwise.
   - Each candidate is clear of boxes and has ≥ 1 m cover within `spawn_cover_radius`, which scales down on small maps.
   - Build the valid pairs:
     - No LOS, using the existing six-ray test at standing and crouched eye heights.
     - Distance ≥ max(10 m, 0.45 × arena diagonal).
     - Pickups ≥ `pickup_spawn_distance` from both.
   - Require at least two valid pairs including a mirrored pair, also on fallback layouts. Any mode admits asymmetric pairs. Mirrored mode samples only symmetric counterparts.
   - `GeneratedMap` exposes `spawn_candidates` and `spawn_pairs`.
6. **World selection** (`world.rs`).
   - At world start, pick a pair with stream `Spawn` from the world seed. The side swap selects which end of the pair is A.
   - Respawn on generated maps: when the opponent is within 2 m horizontally of the last spawn, try its mirrored counterpart first if clear, distant and hidden. Otherwise sample hidden clear candidates at least 2 m away. If none, take the farthest clear point outside 2 m, then farthest clear overall. Never overlap a pawn. Resolve simultaneous respawns as a fresh pair. Use deterministic tie breaks.
   - The playground arena keeps its fixed spawns.
7. **Browser.** The map spec JSON accepts `"profile"`. Don't change the client: silo C adds the menu.
8. Write `docs/archive/decisions-v3-A.md` and update `docs/archive/procedural-map-plan.md` with the gen_v3 rules.

## Acceptance

Use existing map tests plus a small seeded sample covering both profiles, side swaps, close respawn and fallback. Check reachable tops and valid pairs. Note any missing features or frequent fallbacks. Leave broad distribution sweeps for tuning. Integrator owns SIM_VERSION.
