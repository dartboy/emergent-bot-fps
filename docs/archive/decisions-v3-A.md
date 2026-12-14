## Procedural maps, 2026-12-13 (`gen_v3`)

| Topic | Decision |
| --- | --- |
| Identity | Use `gen_v3:<profile>:<hex16>`. Standard covers 40–80 m, Training 20–80 m. Keep gen_v2 in Git. The world seed and pair mode leave geometry unchanged. |
| Geometry | Gate by shorter side. Through 32 m use only pillars and high and low walls. Count placed half-map pieces toward density. At 36 m allow 3 m mesas, at 44 m two tiers, at 52 m twin mesas with a 2 m wide bridge. Leave 2.5 m below the deck. Allow up to two crates on tops at least 5 m wide. |
| Traversal | Keep 10°, 15° and 20° low ramps. Use 35° for the final rise to 3 m. Follow continuous ramp planes with capsule clearance corrected for slope. Require reachable tops and separate grid nodes under decks. |
| Visibility | Keep the 30% open-lane cap. Reject a standing cell at 3 m if it sees at least 80% of the walkable floor samples on a 5 × 5 lattice. |
| Starts | Store 6–16 candidates in adjacent symmetry pairs. Require 2 m clearance, cover at least 1 m high within min(6 m, width / 5), and 6 m pickup separation. Validate all eye fan combinations and max(10 m, 45% of diagonal) separation. Require at least two pairs including a mirrored one even on fallback. |
| World selection | Filter pairs by mode and draw from the world seed using Spawn stream 6, actor 0, indexed by tick. Swap the selected endpoints by side. Keep reference starts on Level. |
| Respawns | Draw a pair for simultaneous returns. If the last start is within 2 m of the living opponent, prefer its hidden counterpart, then sample hidden starts outside 2 m. Otherwise use the farthest clear candidate, favoring the last index on ties. Keep playground behavior. |

## Requests to other silos

- Integrator, add `StreamKind::Spawn = 6` in shared `rng.rs` and replace the local stream initialization in `World::spawn_index` with `Rng::stream(self.seed, StreamKind::Spawn, 0).state()`. Preserve the tick offset. Refresh generator references in shared comments and regenerate parity fixtures with the Phase 2 version bump.
- C and F, reject incompatible versions before reconstruction and preserve profile, pair mode and world seed. Use the same world seed for paired side swaps.

## Open issues / known gaps

- The base RNG enum lacks Spawn. Silo A derives the equivalent SplitMix64 stream locally to stay within ownership.
- The elevated visibility threshold and density are initial tuning choices. The 64-map profile sample had 13 small layouts, 15 bridges, 58 steep ramps including 8 upper approaches, 68 top crates and no fallback. The existing 1,000-seed Standard test also observed zero fallbacks. Browser performance and integrated replay parity remain unmeasured in this silo.
