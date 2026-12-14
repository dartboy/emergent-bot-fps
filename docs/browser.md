# Browser build

## Run

```
cd client
npm install
npm run dev      # rebuilds the WASM package, then serves http://localhost:5173
npm run build    # release WASM + typecheck + bundle into client/dist
npm run parity   # release WASM, then native/WASM parity over fixtures/parity
node tests/client-v3.mjs  # Node 26, after WASM build. Add --fragger for the six local exports
```

Native side:

```
cargo test --workspace                        # includes every parity fixture natively
cargo run --release -p replay -- verify recordings/<date>/<file>.json
cargo run --release -p replay -- gen-fixture  # regenerate fixtures/parity/wasm_parity_v1.json
cargo run --release -p replay -- mapgen --seed 42      # one generated map: parameters + ASCII top view
cargo run --release -p replay -- mapgen --count 1000   # sweep: rejections, fallbacks, worst time
```

Generated-map fixtures: `gen-fixture --map-seed M --side A|B` (the checked-in
ones are `gen_rotate_v1.json`, map seed 1 side A, and `gen_mirror_v1.json`, map
seed 9 side B, both `--ticks 1800 --seed 7`). They also carry the packed level
boxes, which `parity.mjs` compares exactly against the WASM generator.

## Maps

Settings → **Map**: **Playground** is `arena_v1` with its five dummies (the
default on a fresh install). **Procedural** builds a symmetric 1v1 arena from a
64-bit map seed. Choose **Standard** or **Training** (includes compact arenas),
enter decimal or `0x` hex and click Apply or press Enter. Choose A, B or Random
for your side. **New Map** rolls a seed and starts play. Mode, seed, profile and
side persist across reloads. Rematch keeps the map and resolved side. Every fresh
round gets an independent 53-bit world seed for the mirrored spawn pair and
simulation RNG. Recordings store both seeds, profile, pair mode and resolved side.
`window.__game.map` reports the spec and level info.

Settings → **Opponent** offers Classic, Hesitant, Overcorrector, Tagger, Camper,
Parkour, random, a strafing dummy and a trained model. Changing the opponent,
temperature or reaction delay starts a fresh procedural round. The HUD shows
your score first, elapsed simulation time and level id. Under **Matches &
recordings**, set the kill and time limits (defaults 5 kills and 300 seconds).
The first limit reached ends play after all events on that tick. More kills
wins, equal kills tie. Choose Rematch or New Map. **Unlimited practice**
disables both limits. Pause → **End match** also finishes practice.

## Saving and exporting matches

**Record matches vs bots** defaults on in development and off in production.
It starts at tick zero against presets, random or a model. Automatic recordings
need at least 20 simulated seconds and a nonzero player command. Ending a
match, changing map, opponent, rules or tuning, entering the viewer, or starting
F5 finishes the current automatic recording. Rule and recording switches start
a fresh procedural round. F5 starts a fresh manual world and F5 again stops it.
Manual recordings keep short and idle sessions. Stop manual recording before
changing the world or watching a file. Automatic recording resumes on the next
fresh match. Debug damage, snapshot restore and forced respawn are unavailable
during either kind of recording.

The client checkpoints every five simulated seconds and on hide. Resume the
same session with Play on return. Use **End match** before closing the tab to
give the browser time to finish saving. After interruption, Settings → **Matches
& recordings** lists prefixes through the last committed tick. Export combines
each eligible session into one standalone `fps-recording-v1` JSON from tick zero.

- Development posts completed files to `/__recordings`. The dev server archives
  them in `recordings/<UTC date>/<time>_<policy>_<profile>.json`. Failed posts
  remain local. Use **Retry saves** for completed files or export a ZIP.
- Production stores sessions in IndexedDB and also downloads F5 files as JSON.
  The local budget defaults to 256 MB. A warning appears at 80%. When full,
  recording stops and the last committed prefix remains. Export and clear space
  or increase the quota before starting a fresh round.
- **Refresh** updates the list. Select one session or all local recordings.
  **Export recordings (.zip)** includes eligible files. Unzip before viewing.
  **Clear** asks for confirmation and affects only the selected local cache.
  Archived files remain on disk. The current session is excluded.

## Playing against a trained model

Settings → **Opponent** → **Original Fragger** selects iteration 50, 100,
150, 200, 250 or 300. Development reads only these pairs from
`trainer/runs/fragger-20261213-150517/export/`. If missing, or for a production
build or custom model, use **Load model…**
and pick both files from a trainer export folder,
`trainer/runs/<run>/export/<model_id>/`: `manifest.json` and
`<model_id>.onnx`. Dropping both on the page works too. The bot then plays on
procedural maps with the temperature and reaction delay sliders. Temperature
1 is how it was trained; 0 always takes its most likely action. A model whose
manifest doesn't match the game's contracts is refused, with the reasons. The
training version is informational. Imported pairs are stored by model id,
including the previous single saved model. The last selection reloads. The debug readout (F3) shows the
model's time per decision and how many answers came too late.

## Watching episodes

Pause menu → **Watch episode…** (or drop a `.json` file on the page) opens a
recording: a training episode from `trainer/runs/<run>/episodes/` or one of
your own from `recordings/`. The panel at the bottom plays, pauses, seeks,
changes speed and camera, and shows each actor's kills and deaths and whether
every tick still matches the file's state hashes. Expand **Recording metadata**
to inspect build, opponent, profile, device and outcome when present. **Exit** (or the pause
menu's **Exit episode viewer**) returns to the game on the map you were on.

| Key | Action |
| --- | --- |
| Space | Play / pause |
| ← / → | Back / forward 5 s |
| , / . | One tick back / forward (pauses) |
| [ / ] | Slower / faster (0.25–16×) |
| C | Camera: Chase, Eyes, Free |
| Tab | Follow the next actor |
| Drag, wheel | Turn the chase or free camera; zoom the chase camera |
| W A S D, Q / E, Shift | Fly the free camera (Shift is faster) |
| Esc | Pause menu |

Eyes shows the followed actor's own view with its HUD; with Settings → bot
vision on, the side panel shows what that actor's sensor sees. A file made by
another `SIM_VERSION` or map generator is refused, because it would not replay
the same match.

## Controls

Keyboard and mouse controls are rebindable in **Controls** (pause menu, or
Settings → Controls…). Each action has two slots. Click a slot, then press any
key or mouse button, side buttons included (they are reported as Mouse 4 /
Mouse 5; their browser back/forward default is blocked). Esc cancels. A code
already in use moves to the new action, with a toast. Esc itself is fixed and
gamepad buttons are not rebindable. Bindings save to localStorage
(`fps.bindings.v1`, code module `client/src/bindings.ts`). Mouse buttons act
only while the mouse is captured; a live-adjust step bound to a mouse button
repeats while held (350 ms delay, then every 50 ms), like OS key repeat.

Defaults:

| Action | Keyboard / mouse | Pad (standard mapping) | Clickable |
| --- | --- | --- | --- |
| Move / look | WASD or arrows / mouse | left / right stick | — |
| Fire / aim | LMB / RMB (only while captured) | RT / LT | — |
| Jump / sprint / crouch | Space / Shift (hold) / C | A / L3 (latches) / B or R3 | — |
| Crouch sprint | crouch + sprint held, moving forward | B/R3 + L3 | — |
| Reload | R | X | — |
| Pause | Esc | Start | — |
| Pause / resume | P | Start | Play button |
| Dev panel | ` or F1 | Back | Dev tuning |
| Debug readout | F3 | — | Toggle debug readout; Settings |
| Record | F5 | — | Dev panel → Record |
| Self-damage | K | — | Take 25 damage |
| Live adjust slot A | `[` down / `]` up, Shift ×10 (hold to repeat) | — | Settings → Live adjust |
| Live adjust slot B | `-` down / `=` up (numpad − + too), Shift ×10 | — | Settings → Live adjust |

Movement notes: a slide starts from a crouch press while sprinting at
`slide_min_start_speed`, or from crouch held on the tick you land after leaving
the floor at a sprint (sprint jump or running off a ledge). A walking jump never
slides. Crouch sprint moves at `crouch_sprint_speed` (Dev → Movement, default
5.0 = walk speed) under the same gates as sprint (no ADS, not firing).

Vault, mantle and climb use the jump key. Press jump facing a ledge or rail
within reach, or press again (or keep holding jump) in the air near one. A
quick tap at a wall is still just a jump. Thin rails are vaulted, keeping your
speed; ledges with room on top are mantled (up to 1.6 m above your feet) or
climbed (up to 2.2 m). The weapon is lowered while it plays. Tuning: Dev →
Traversal; the playground's traversal corner is at the right rear.

Ammo crates (olive with a yellow band, three in the arena) set reserve ammo to
`reserve_ammo` without touching the magazine or reloading. A pawn with a full
reserve leaves the crate. A taken crate reappears after `ammo_pickup_respawn`
seconds (Dev → Pickups, default 10).

Live adjust (off by default) steps whichever value each slot names, a player
setting or any dev tuning value, by that value's own step. A panel in the top
right shows the value and its range. Settings save; tuning lasts for the
session (save a preset to keep it) and is locked during manual recording.

Mouse look: `mouse_sensitivity` is horizontal and `mouse_pitch_ratio` scales
vertical. With "Raw mouse input" on, capture asks for `unadjustedMovement`, so
OS pointer acceleration (Windows "Enhance pointer precision") doesn't apply;
unsupported platforms fall back to plain capture. Mouse look has no aim assist;
assist is pad-only. The per-tick `max_turn_rate` cap still applies to mouse.

Bot vision (Dev panel → "Show bot vision") runs the real sensor
(`crates/sim/src/vision.rs`, observation format v4 in rebuild.md) from the
player's eye every third tick and shows proximity, normals, motion and flags
at 2x. Ammo crates show orange in the flags tile (INTERACTABLE plus the AMMO
object-class bit). It is a CPU raycast against the shot geometry (level boxes, pawn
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
| any bound key | — | default blocked while playing |
| Mouse 4 / 5 | back / forward | always blocked on the page |
| Ctrl+W, Ctrl+T, Ctrl+N | close / new tab / new window | can't be blocked, so Ctrl is unused (crouch is C) |

Chrome refuses a new pointer lock for about a second after Esc. Clicking Play too soon keeps the menu open with a hint. If a browser refuses capture outright, play continues with drag-to-look.

## Buffers

`Sim.layout()` returns the versioned descriptor (version 2: strides, field names, flag bits, event payloads, the pickup record and the observation format). `client/src/sim.ts` checks the field order against its own constants at startup.
