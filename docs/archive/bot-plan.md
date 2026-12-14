# Bot plan: perception, memory, actions and the training program

Agreed with the user on 2026-12-13, at `177cb96` (`sim-0.4.0`, `gen_v2`,
observation format v3, layout v2), and revised the same day (saved episodes
instead of a live stream; trainer Python setup). Building has started at
step 1 of the build order.

This document replaces the bot I/O proposals in `rebuild.md` ("Observation
format v3" as policy input, "External policy contract v1") and the open
questions in `docs/archive/handoff-bot-io.md`. When it is built, the contracts move
into `rebuild.md`, and `DECISIONS.md` records what changed.

## The goal

The bot should perceive the game the way a human player does:

- **Most of what it knows comes through its eyes.** The sensor's vision
  planes carry the information, as images.
- **Its other inputs are things a human player also has:**
  - its own motion and what its hands are doing
  - the HUD (health, ammo)
  - sound
  - an indicator of where incoming damage came from
- **It has memory.** A GRU lets behaviour like "he went behind that wall, so
  he'll come out the other side or re-peek" emerge, instead of the bot
  forgetting the moment a frame no longer shows him.
- **It never gets superhuman knowledge:**
  - no seeing through walls
  - no knowledge of opponents outside its field of view
  - no map coordinates
  - no aim-offset fields
- **What the bot sees does not depend on how the game looks.** The sensor
  renders geometry and semantics, not the displayed frame. Art direction,
  lighting, camera effects and the HUD can all change without retraining.

## How tuning changes affect a trained bot

A tuning change does not always force a full retrain. It depends on what kind
of value changes:

| Kind of change | Examples | Effect on a trained bot |
| --- | --- | --- |
| Visual only | `head_bob_*`, `land_dip_scale`, `sprint_fov_add`, `slide_fov_add`, `fov_lerp_speed`, `traversal_cam_scale`, all rendering | None. The sensor never sees them. |
| Small gameplay feel | speeds ±10 %, `damage`, `fire_rate_rpm`, `reload_time`, spread, bloom | Gradual drift. A short fine-tune fixes it. |
| Changes what an input or output means | `max_turn_rate` (look output is a fraction of it), `stand_height`/`crouch_height` (eye height moves the whole image), `traversal_hold_time` (how long jump must be held), the sensor FOVs | Silent miscalibration: the same output now does something else. Retrain or fine-tune deliberately. |
| New mechanic or contract change | a new move state, button or vision plane, a reordered state vector | Model change and retrain. |

Decisions:

- **Nothing is frozen yet.** This phase builds plumbing and records no
  dataset.
- **Before any large human dataset is recorded**, revisit freezing the
  meaning-shifting values: `max_turn_rate`, `stand_height`, `crouch_height`,
  `traversal_hold_time` and the two sensor FOVs.
- **The human dataset is the expensive part, not the weights.** Weights can
  be fine-tuned with compute, but human play hours can't be re-recorded
  cheaply.
- **Robustness comes from randomisation in self-play.** Feel values are
  jittered ±10–15 % per episode, so the bot never depends on exact numbers.
  Tuning values are not fed to the network as inputs. Revisit that only if
  several shipped game modes need different tunings.
- **Datasets store the vision bytes.** A `SIM_VERSION` bump stops old
  recordings from replaying, so observations can't always be re-rendered
  later.

## Vision: `[1,10,96,96]`, observation format v4

| Plane | Contents | Encoding |
| --- | --- | --- |
| 0 | Proximity, `5 / (5 + distance)` | 0 = sky |
| 1–3 | Surface normal (bot right, world up, bot back) | signed |
| 4–5 | Screen flow x, y since the previous observation | signed, pixels / 32 |
| 6 | Opponent mask | binary |
| 7 | Ammo pickup mask | binary |
| 8 | Opponent **body spot** | 0–1 soft spot |
| 9 | Opponent **head spot** | 0–1 soft spot |

### Semantic masks

- **One binary plane per category.** We do not pack categories into one
  "colour" channel: the network would have to learn to decode an arbitrary
  number line, and blended values at edges would create false categories.
- **Masks in the first model:** opponent and ammo pickup.
- **Left out:**
  - climbable (traversal is learned from geometry and the normals)
  - walkable (slopes are learned from the normals)
  - hazard, destructible, moving and friendly (unused today)

  The sensor still produces all of these flag bits, so experiments can add
  them later as new planes.

### Presence spots: seeing distant opponents

**The problem.** At 96 px over 90° there is about 1 px per degree. An
opponent 30 m away is 1–2 px wide, and the head is under one pixel.

**The fix.** The sensor knows each opponent's exact 3D position. It projects
the body centre and the head into the image, and draws a soft spot at each
one: value 1 at the point, fading to 0 outward. The spot is at least about
3 px wide and grows with the opponent's on-screen size, so even a sub-pixel
opponent leaves a gradient that says "someone is here, this way."

**Rules that keep it human-like:**

- **Line of sight only.** A spot appears only if at least one sample point on
  the opponent is visible from the eye. The sample points are head, chest,
  pelvis and feet, and level boxes block the view.
- **On-screen only.** An opponent outside the field of view leaves no trace
  in the image. Sound covers that, as it does for a human.
- **Max, not sum.** Overlapping spots from several opponents take the maximum
  value.
- **Two planes.** Body and head are separate, so the bot can learn when to go
  for the 2× headshot.

### ADS zoom

- The bot's sensor zooms when it aims down sights: 90° wide to **30°
  vertical**, a 3× zoom. That is stronger than the human's `ads_fov_mult` on
  purpose. At 30°, an opponent 30 m away is about 4–5 px wide.
- The FOV follows the pawn's ADS blend, so it eases in over `ads_time`.
- Flow is computed by reprojecting with *each* frame's own FOV, so it stays
  correct during the zoom.
- The current sensor FOV is also given as a state input (see below).

### Rejected

A sharper centre crop (fovea) and a higher-resolution single view. ADS zoom
covers long range.

## State: `[1,52]`

Every value is known at capture time. Divisors, clipping and the exact order
go in the model manifest, and native and WASM use the same Rust code to
build the vector.

| Index | Feature |
| --- | --- |
| 0–2 | Local velocity (bot right, world up, bot forward) |
| 3 | Pitch |
| 4–5 | Heading as sin and cos of yaw: a compass, not a position |
| 6–7 | Previous committed yaw and pitch deltas |
| 8–12 | Grounded, crouched, sprinting, sliding, colliding |
| 13–15 | Traversal kind, one-hot: vault, mantle, climb |
| 16 | Traversal progress, 0–1 |
| 17 | Jump held time, measured against the hold-to-grab threshold |
| 18 | Sprint-airborne (left the floor at a sprint, so a landing slide is possible) |
| 19 | Health |
| 20–21 | Magazine: fraction of `mag_size`, and raw count / fixed divisor |
| 22–23 | Reserve: fraction of `reserve_ammo`, and raw count / fixed divisor |
| 24 | Reload remaining |
| 25 | Fire cooldown remaining |
| 26 | ADS blend (also gives the current sensor FOV) |
| 27 | Bloom |
| 28–29 | Slide remaining and slide cooldown |
| 30 | Time since the previous observation |
| 31 | Damage taken since the previous observation |
| 32–33 | Damage direction: sin and cos relative to yaw, scaled by an intensity that decays over about 1 s |
| 34–41 | Hearing: 8 sectors of 45° around the yaw, loudness decaying over about 0.5 s |
| 42–51 | Previous tick's applied `InputState` (what its hands are doing) |

Notes:

- **Ammo is stored twice on purpose.** The fraction says "how full"; the raw
  count keeps its meaning if `mag_size` or `reserve_ammo` change.
- **Crouch-sprinting has no flag.** It follows from crouched + sprinting +
  speed.
- **Hit markers are not included.** The user chose this.

### Hearing

Two kinds of sound make noise:

- **Gunshots:** loud, audible across the map.
- **Footsteps:** sprint is loud and walking is quiet. Crouch, crouch-sprint,
  slides, jumps and landings make no sound, so sneaking is a real tactic.

How it works:

- Each sound adds loudness to the sector it comes from, with a falloff over
  distance.
- **v1 has no occlusion.** Walls don't muffle sound, as in most shooters.
- The sim emits the sounds as events, so they are deterministic and part of
  replays.
- The bot only hears other pawns, never itself.

## Memory: GRU

- **Hidden state:** `[1,256]`, one per bot.
- **Reset:** zeroed on the bot's own respawn, on a new round or map, and on a
  model change. Each life starts blank.
- **How long it remembers is learned, not set.** The GRU decides what to keep
  and for how long. The trainer's sequence length only caps what it can
  *learn* to remember: credit flows back only through the decisions in a
  training sequence. So recordings must keep **each life as one unbroken
  sequence**, and the trainer chooses its window length. Start at about 5 s
  (100 decisions) and lengthen it as needed.
- **Object-permanence helper task: decide later.** Recordings and
  environments still expose the true relative positions of opponents as
  diagnostics. They are never policy inputs. A training-only head can later
  predict them while they are hidden.

## Actions

The runtime still drives the pawn with the 10-float `InputState`. The model
outputs **logits**, and Rust turns them into an input.

| Output | Size | Meaning |
| --- | --- | --- |
| Move mean | 2 | strafe, forward |
| Move log spread | 2 | sampling spread per axis |
| Look x bins | 21 | finer near zero, coarse for flicks; bin values in the manifest |
| Look y bins | 21 | same |
| Buttons | 6 | fire, ads, jump, crouch, sprint, reload logits |

Total: `[1,52]` (the same size as state; that is a coincidence).

- **Sampling** happens in Rust, from a seeded random stream per bot, with a
  **temperature** setting. Temperature 0 means always the most likely action.
  Inference may differ slightly between WebGPU and WASM, but the *applied*
  inputs are what is recorded, so replays stay exact.
- **Look uses bins** because human aim is "flick left *or* flick right." A
  single averaged value would learn hesitation. Each bin decodes to a fraction
  of `max_turn_rate`.
- **Move is continuous:** sampled from the mean and spread, then clamped to
  the unit disk. If imitation shows "strafe left or right" collapsing into
  standing still, switch to direction bins. The runtime contract is the same
  either way.
- **Buttons:** sampled (or thresholded at 0.5 at temperature 0), then held.
  The pawn derives edges.
- **Jump:** one button, as humans have. A tap jumps, a press near a ledge
  vaults or mantles, and holding for at least `traversal_hold_time` grabs a
  ledge in reach. The bot sees how long jump has been held (state 17).
- **Scheduling:**
  - decide at **20 Hz**, on every third tick
  - apply the newest valid decision on the next tick, and hold it between
    decisions
  - neutralise the controls after 250 ms without a fresh decision
  - drop stale or out-of-order results
  - on respawn, clear the controls, the history, flow and memory
- **Reaction delay:** a configurable runtime handicap. It delays applying a
  decision by N ticks, 0 by default. It is not used in training, and together
  with temperature it acts as a difficulty setting.

## Policies before any model exists

Every bot has a **policy source**, which can be switched per actor at
runtime:

- **Scripted:** reads only the same vision and state tensors as a model, and
  outputs logits the same way. For example: turn toward the body spot, walk,
  fire when the spot is centred, reload when the magazine is empty.
- **Random:** random logits from a seeded stream.
- **Model:** ONNX in the browser (later) or the trainer's network (via the
  training program).

The scripted and random sources also serve as RL opponents and baselines, and
the trainer can mix them into its opponent pool.

## The training program

**Training is a separate program, not part of the game.** The game only
plays: it runs bots from a model file and can show a training run. All
learning happens in the trainer.

### Pieces

| Piece | What it is |
| --- | --- |
| `crates/sim` | Unchanged role: the deterministic game. It gains the new senses (presence spots, ADS zoom, sound events, damage direction) and the `bot` module: feature building, logit sampling and decoding, and decision scheduling. The code is shared by everything below. |
| Environment crate (proposed `crates/arena-env`) | A headless, batched Rust environment. It runs many worlds side by side, each with any number of bot actors, and owns episode setup (random map seed, side, tuning jitter), reward calculation and the per-actor sensors. It hands vision, state, rewards and done flags out as flat arrays. |
| Trainer (proposed `trainer/`, Python + PyTorch) | A separate program that drives the environment. It owns the network, RL algorithms (recurrent PPO to start), self-play opponent pools, reward experiments, logging, checkpoints, and ONNX export with its manifest. It also trains by imitation from human recordings when those exist. |
| Game client | Plays against exported models, and replays episodes the trainer saved (below). It never trains and never connects to a running trainer. |

The trainer drives the Rust environment through Python bindings (PyO3), so
the arrays are shared without copying.

Agreed with the user:

- **Location:** the trainer lives in `trainer/` in this repo. It is a
  separate program and process, but shares git history with the sim, so any
  trainer commit matches the sim it trains against.
- **Hardware:** the NVIDIA RTX 5080 (16 GB) on this PC, 24 CPU threads. The
  trainer uses CUDA PyTorch: the network trains on the GPU, and the CPU
  threads run the environments, including the vision sensor. The sensor
  stays on the CPU so observations remain byte-identical with the browser.
  Revisit only if measured throughput shows the CPU sensor is the
  bottleneck.
- **Headless:** the trainer is a command-line program driven by a run config
  file. It runs thousands of episodes with no window and no game client.
- **Python:** a uv-managed virtual environment in `trainer/.venv`, pinned to
  a Python version that CUDA PyTorch supports (the system Python is 3.15,
  which is left untouched), with a lockfile. The RTX 5080 needs a PyTorch
  build for CUDA 12.8 or newer.
- **Cloud GPUs later:** not built now. The lockfile and file-based episodes
  are chosen so a cloud run is a copy of the same setup, with episode files
  copied back to watch.
- **First learning path: RL first, imitation later.**
  - The first bots learn with RL from scratch against scripted and random
    opponents on random maps. That needs no human data, so reward
    experiments can start immediately.
  - Imitation from recorded human play comes later, to make the bots more
    human-like. The trainer recording contract in `rebuild.md` is built then.

**Throughput (measured 2026-12-13, step 5):** 96 worlds on 24 threads make
about 2,800 learner decisions per second (140 bot-seconds of play per
second), plus the scripted opponents' own observations: about 5,600
observations per second in all. One observation on a generated map costs
about 2.1 ms on one core after the sensor's box culling (7.8 ms before).
12 threads give about 80 % of 24. At this rate 100 M learner decisions take
about 10 hours before network time; in self-play both actors learn, which
doubles the useful decisions per observation.

**Original estimate:**

- One observation is about 2 ms on one CPU core, so one core makes about
  500 decisions per second, roughly 25 bot-seconds of play per real second.
  Measured on this PC after sensor v4: 2.8 ms (arena, release), so about
  350 decisions per second per core.
- With 16 busy cores, 100 M decisions take about 3.5 hours, plus network
  time on the GPU. Measure this when the environment crate exists.

### Experiments it must support

- **Randomised maps:** a fresh generated map seed and side per episode.
  Feel-tuning jitter can be turned on per run.
- **Any number of bots per world:** 1v1 and **free-for-all**. In
  free-for-all, "opponent" means every other pawn. The friendly flag stays
  free for teams later.
- **Configurable rewards**, set per run in a config file. Examples:
  - *fragger*: +1 per kill, small reward for damage dealt
  - *survivor*: reward per second alive, penalty on death
  - mixtures of these, with optional terms such as ammo pickups
- **Opponent pools:** past checkpoints, scripted and random policies.
- **Episodes are matches, not lives.** A match lasts a set time and spans
  several lives. Memory still resets on each respawn.
- Every run records its config, seeds, `SIM_VERSION`, `MAPGEN_VERSION` and
  contract versions, so any episode can be replayed exactly.

### Watching training from the game

Watching is **saved episodes only** (revised 2026-12-13): there is no live
connection between the game and a running trainer.

1. The trainer saves **sample episodes** to its run folder. An episode file
   holds the setup (map spec, seed, tuning, actors and their policy sources)
   and every actor's applied inputs per tick. It stores no observations, so
   files are small (roughly 1–2 MB for a 5-minute match).
2. How often it saves is set in the run config. The default is one episode
   every N training iterations, plus one at each checkpoint, so the user can
   watch behaviour change over training ("watch an epoch").
3. The user opens an episode file in the client with the **file picker**,
   like the existing recordings. The client runs the same sim with those
   inputs and renders it, with a free or follow camera and playback speed
   controls. No network runs in the browser for this.

A version mismatch (`SIM_VERSION`, map generator, layout) refuses the file
instead of showing a wrong game. This is how the user watches bots fight each
other, including free-for-all matches. Files copied back from a cloud run
open the same way.

**The in-game training example is this episode viewer** (agreed). Training
never runs inside the browser, and the client never starts a training run:
there is no toy learner in the game. Training progress charts are out of
scope for now.

## Build order (when building starts)

1. Write the contracts into `rebuild.md`: observation format v4, state
   layout, action logits, manifest fields. **Done 2026-12-13:** "Observation
   format v4" and "Policy contract v2" in `rebuild.md`.
2. Sensor v4: presence planes, ADS zoom FOV with flow under zoom. Then sound
   and damage-direction events in the sim. Bump `SIM_VERSION`,
   `OBSERVATION_FORMAT` and regenerate the fixtures. **Done 2026-12-13:**
   `sim-0.5.0`, observation format v4; fixtures now also check sensor bytes
   native against WASM.
3. `sim::bot`: features, sampling and decoding, scheduling, scripted and
   random policies, per-actor sensors. Bot-vs-bot native tests and a replay
   fixture with bots, checked for WASM parity. **Done 2026-12-13:**
   `sim::bot`, `fixtures/parity/bots_v1.json`. The fixture replays the
   bots' commands in WASM; running the bot code itself in WASM comes with
   step 4.
4. Browser: bot in actor 1 with a policy toggle, and recordings that replay.
   **Done 2026-12-13:** Settings → Opponent (dummy, scripted bot, random
   bot; temperature, reaction delay) on procedural maps. The bot runs inside
   the WASM adapter's `step`. Browser recordings with a bot re-run it natively
   in `replay verify`, and `bots_v1.json` re-runs both bots in WASM: the bot
   code is identical on both targets. In the browser a decision tick costs
   about 8 ms (the sensor), the other two ticks under 0.1 ms.
5. Environment crate and Python bindings: batched worlds, rewards, episode
   setup, a free-for-all spawn plan. **Done 2026-12-13:** `crates/arena-env`
   (contract in `rebuild.md`, "Training environment") and `trainer/` (uv,
   Python 3.12, `scripts/smoke_env.py`). 1v1 only; the free-for-all spawn
   plan is under Known gaps. Episodes the trainer records replay natively and
   in WASM.
6. Trainer: recurrent PPO against scripted and random opponents, ONNX export.
   **Done 2026-12-13:** `trainer/fps_trainer` (config, model, train,
   export; described in `rebuild.md`, "Training environment"), CUDA PyTorch
   2.14 on the RTX 5080, `configs/fragger.toml` and `configs/smoke.toml`.
   Checkpoints export ONNX with a manifest checked against PyTorch, and sample
   episodes replay with identical hashes. First run (300 iterations, 2.6 M
   learner decisions, 21 minutes, about 2,000 decisions/s): per 2-minute
   match against the scripted bot, kills rose from 0.16 to 5.0 and deaths
   fell from 29 to 17.6, accuracy from 0.6 % to 4.2 %. The random opponent
   never meets the learner (0 kills either way), so it wastes a quarter of
   the worlds at weight 1.
7. Episode viewer in the client: saved training episodes opened with the
   file picker. **Done 2026-12-13:** pause menu → Watch episode… (or drop a
   file). Version checks refuse mismatched files; playback is checked against
   the recorded hashes every tick. Chase, eyes and free cameras, speed 0.25–16×,
   seeking (a whole 2-minute match fast-forwards in about 1 s), name tags and
   live score. Game recordings open the same way.
8. ONNX Runtime Web in the browser, running exported models.
   **Done 2026-12-13:** Settings → Opponent → trained model, Load model…
   (manifest + ONNX, or drop both). Manifest contract checks refuse
   mismatches. The iteration-300 fragger model runs in about 2 ms per decision
   in a worker; in a production build 119 of 119 decisions arrived in time.
   Recordings against it replay natively and in the viewer.

Steps 1–4 are the bot I/O phase from `docs/archive/handoff-bot-io.md`. Steps 5–8 are
the training program. Imitation learning comes after step 8: the human
recording pipeline, the archive reader and behaviour cloning in the trainer.

## Known gaps

- **Free-for-all needs more spawns.** Generated maps have exactly two spawns
  (`mapgen.rs`, `spawns: [SpawnPoint; 2]`). Free-for-all needs more spawn
  points and a rule for picking one on respawn (for example, the one farthest
  from any opponent), so this is a map-generator change.
- **Free-for-all spawn plan** (written in step 5, not built):
  - The generator places `2k` spawns (k ≥ 2) on the same symmetric layout as
    today's pair, mirrored or rotated with the map, each on walkable floor
    with clearance and not in line of sight of another spawn when possible.
    That changes generated levels, so it is a `MAPGEN_VERSION` bump.
  - `MapSpec::Generated` gains a player count; 1v1 keeps today's two spawns
    so existing maps and recordings stay valid.
  - Initial spawns: actor i takes spawn i in a seeded shuffle.
  - Respawn: the spawn whose nearest living opponent is farthest away
    (ties by index), never the one the actor died nearest to.
  - `arena-env` then allows any `actors` count; slots stay world-major.
- **The sim needs N-bot worlds.** Today the world assumes a player in actor 0
  and an opponent in actor 1. Step 3 made the opponent slot optionally
  external (`WorldConfig::opponent`), so 1v1 bot duels work. Free-for-all
  worlds with more pawns still need spawns and a spawn rule.
- **The scripted policy is weak at finding opponents.** It wanders forward
  and steers off walls. Two identical deterministic bots on a symmetric map
  can mirror each other and never meet (map seed 1). Use a temperature or
  mixed opponents in training.
- **Episodes still recording when a run stops are lost.** A sample episode
  is the world's next whole match, so the checkpoint request at the last
  iteration never finishes. Fine for long runs; shorten `match_seconds` to
  see more.
- **The env, not the GPU, limits training.** About 2,000 learner
  decisions/s with 96 worlds; rollout about 3 s and update under 1 s per
  iteration. Overlapping the next rollout with the update (two env halves)
  would gain up to about 25 %.
- **Watching depends on determinism.** The episode viewer requires the
  trainer to apply exactly what it records, which it does if every action
  goes through `World::step` commands.
