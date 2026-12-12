# Godot reference traces (format `godot_trace` v1)

Per-tick movement traces from the Godot 4.7.2 prototype (Jolt physics, 60 Hz),
used as the phase 1 parity baseline for `crates/sim`.

Produced by `tools/godot/trace_export.gd` (a copy of the exporter added to the
Godot project at `scripts/dev/`). To regenerate, from the Godot project folder:

```
Godot_v4.7.2-stable_win64_console.exe --headless --path . --fixed-fps 60 ^
  res://scripts/dev/trace_export.tscn -- --out=C:/dev/fps-rust/fixtures/godot_traces
```

## File layout

One `<scenario>.jsonl` per scenario:

1. Header: scenario name, engine, tick rate, spawn pose, extras (`blocker`,
   `kill_at`), full tuning table, pawn controller settings.
2. `{"tick": -1, "state": ...}`: state at spawn, before any physics tick.
3. One line per tick: `input` (the 10 InputState floats applied this tick) and
   `state` after the tick, plus `events` (jumped, landed(impact speed),
   slide_started, died, respawned, teleported).

Every scenario runs a single pawn in the empty arena (no dummies). The only other
pawn is the static `blocker` in `pawn_block`. Inputs use no frame look, so
`look` is the committed per-tick turn rate. Yaw is in radians, positive is left.

## Notes worth knowing before matching

- Pawns spawn 0.05 m above the floor and land on tick 3.
- A crouch held while airborne at spawn tucks the legs, so the feet rise to 0.59 m.
- `jump_buffer`: the second press (tick 34) lands at tick 41 and misses the
  0.12 s buffer by one tick. Godot reads `is_on_floor()` from the previous move.
- `ledge_coyote_jump`: the pawn keeps floor contact until its centre is about
  0.5 m past the platform edge (floor snap), then jumps on its 3rd airborne tick.
- `death_respawn`: dies on tick 30, respawns on tick 151 (2 s timer).
