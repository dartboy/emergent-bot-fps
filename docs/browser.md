# Browser build

## Run

```
cd client
npm install
npm run dev      # rebuilds the WASM package, then serves http://localhost:5173
npm run build    # release WASM + typecheck + bundle into client/dist
npm run parity   # release WASM, then native/WASM parity over fixtures/parity
```

Native side:

```
cargo test --workspace                        # includes both parity fixtures natively
cargo run --release -p replay -- verify recordings/*.json
cargo run --release -p replay -- gen-fixture  # regenerate fixtures/parity/wasm_parity_v1.json
```

## Controls

| Action | Keyboard / mouse | Pad (standard mapping) | Clickable |
| --- | --- | --- | --- |
| Move / look | WASD or arrows / mouse | left / right stick | — |
| Fire / aim | LMB / RMB (only while captured) | RT / LT | — |
| Jump / sprint / crouch | Space / Shift (hold) / C | A / L3 (latches) / B or R3 | — |
| Reload | R | X | — |
| Pause | Esc | Start | — |
| Pause / resume | P | Start | Play button |
| Dev panel | ` or F1 | Back | Dev tuning |
| Debug readout | F3 | — | Toggle debug readout; Settings |
| Record | F5 | — | Dev panel → Record |
| Self-damage | K | — | Take 25 damage |
| Live adjust slot A | `[` down / `]` up, Shift ×10 (hold to repeat) | — | Settings → Live adjust |
| Live adjust slot B | `-` down / `=` up (numpad − + too), Shift ×10 | — | Settings → Live adjust |

Live adjust (off by default) steps whichever value each slot names, a player
setting or any dev tuning value, by that value's own step. A panel in the top
right shows the value and its range. Settings save; tuning lasts for the
session (save a preset to keep it) and is locked while recording.

Mouse look: `mouse_sensitivity` is horizontal and `mouse_pitch_ratio` scales
vertical. With "Raw mouse input" on, capture asks for `unadjustedMovement`, so
OS pointer acceleration (Windows "Enhance pointer precision") doesn't apply;
unsupported platforms fall back to plain capture. Mouse look has no aim assist;
assist is pad-only. The per-tick `max_turn_rate` cap still applies to mouse.

Bot vision (Dev panel → "Show bot vision") runs the real sensor
(`crates/sim/src/vision.rs`, observation format v1 in rebuild.md) from the
player's eye every third tick and shows proximity, normals, motion and flags
at 2x. It is a CPU raycast against the shot geometry (level boxes, pawn
hitboxes), so it needs no GPU, reads the world without changing it, and gives
identical bytes natively and in wasm. Cost: about 2 ms native, 1-2 ms in wasm
per observation (`replay bench` prints it).

## Shortcut conflicts

| Key | Browser default | Result |
| --- | --- | --- |
| Esc | leaves pointer lock (Chrome swallows the key while locked) | the `pointerlockchange` handler pauses. Esc is not user activation, so it never resumes. |
| F1 | help page | blocked; tested in the Chromium pane |
| F3 | find in page | blocked; tested |
| F5 | reload | blocked; tested |
| Space / arrows | scroll | blocked |
| Tab | focus move | blocked |
| `[` `]` `-` `=` | none (Ctrl+`-`/`=` zoom is untouched) | blocked only while live adjust is on and playing |
| Ctrl+W, Ctrl+T, Ctrl+N | close / new tab / new window | can't be blocked, so Ctrl is unused (crouch is C) |

Chrome refuses a new pointer lock for about a second after Esc. Clicking Play too soon keeps the menu open with a hint. If a browser refuses capture outright, play continues with drag-to-look.

## Buffers

`Sim.layout()` returns the versioned descriptor (strides, field names, flag bits, event payloads). `client/src/sim.ts` checks the field order against its own constants at startup.
