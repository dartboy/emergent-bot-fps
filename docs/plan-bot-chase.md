# Bot feel, memory and chasing

Status: **approved**, 23 December 2026. Based on `v3/base` at `30314f5`. Phase 1 is done on `bot-chase/phase-1`, and phase 2 is next.

**Updated the same day, after playtest A:** bots use inertia with no perception delay, the reversal miss rate is a measurement instead of a target, and healing is in the game. C2, C3, C6, C10 and C11 hold the current decisions. Results are in [log-bot-chase.md](log-bot-chase.md).

This plan answers [handoff-bot-aim-and-memory.md](handoff-bot-aim-and-memory.md) and replaces the earlier five-phase proposal. It comes before self-play (phase 7 of [plan-trainer-curriculum.md](plan-trainer-curriculum.md)).

## Goal

A bot that is fun and fair to fight: decent at aiming, and dangerous because it moves well and hunts you down. The first behaviour to train is **chasing**. When you break line of sight, the bot goes to where it last saw you, searches from there and re-engages. It can be fooled.

## Decisions

| # | Topic | Decision |
|---|---|---|
| C1 | Surprise | A player who catches the bot from behind and lands body shots usually wins. A turn-and-headshot should be very rare. |
| C2 | Tracking | How often a strafe reversal makes the bot miss is **measured, not a pass/fail target**. The user judges whether its tracking feels fair by playing it, first after hour 1. |
| C3 | Reaction | **Inertia only, no perception delay**, in training and play. The user preferred it in blind playtests. The delay stays as an option, off by default. If trained tracking feels too perfect, the first fix to propose is the short delay (50–100 ms). |
| C4 | Priorities | Movement, navigation, cover and pursuit matter more than aim. Aim is held to a target band. |
| C5 | Memory | Build an explicit marker. It is placed automatically on a sighting, and the bot can learn to move, clear or re-place it. How long it stays useful is learned, not set by a short timer. The recurrent memory (GRU) stays and may use it. A GRU-only comparison is optional and comes later. |
| C6 | Behaviours | Chasing first. Retreating when hurt is second. Healing is now in, but retreating still comes after chasing. |
| C7 | Playtests | Short blind playtests rate "fair", "readable" and "want a rematch". |
| C8 | Budget | One six-hour run for chasing. Stop and play after hour 1, and keep a version from every hour. |
| C9 | Aim band | 30–45% accuracy on strafing dummies counts as "pretty good". |
| C10 | Chase opponents | They have 40 health **and a 40 health maximum**, so healing can't take them higher. Finding them matters more than aiming. |
| C11 | Healing | Players and bots heal 25 health per second after 4 seconds without damage. Target dummies don't heal. Damage rewards don't pay again for health that was healed back. |

Other numbers below are starting values. Measure against them and report misses. Don't change a target to make a test pass.

## Working on this plan

Read [claude-context-overview.md](claude-context-overview.md) first for the code map, the rules that are easy to break and the test commands.

- Work on a separate branch and commit after each working step. Don't push or merge.
- Keep a short log in `docs/log-bot-chase.md`: what is done, the result of every test and "done when" item, anything done differently and why, and open questions.
- Don't edit this plan. Put questions and proposed changes in the log.
- Never delete or overwrite `trainer/runs/` or `recordings/`.

| Stop | What happens before continuing |
|---|---|
| After phase 1 | Code review against this plan. The user does playtest A and tries `found-b` untrained |
| After phase 2, with the phase 3 code and drills ready | Code review, especially the leak test. The user approves the training run |
| After hour 1 of training | The user plays it and decides go or no-go |

## Why the earlier plan changed

These are calculations from the code and default tuning, not measurements.

- **Inertia alone won't make the bot slip.** A 5 m/s strafe at 5 m needs about 57°/s of turning. The proposed motor can change by 180°/s each tick, so it can follow a reversal within one tick.
- **Inertia adds only about 100 ms to large turns.** A 180° turn goes from 167 ms to 267 ms. A 45° turn goes from 42 ms to 133 ms.
- **Reaction is the bigger lever.** Today new evidence affects the bot after about 17–67 ms. With the delay it takes about 117–267 ms. During the delay alone, a player reversing at 5 m/s ends up roughly 0.3–1.3 m from where the bot would predict.
- **Aim is already ahead.** In its last review `foundation/found-b` made 25.8 kills/min on strafing dummies against a gate of 3, while navigation failed its gate at 61% against 70%.

## Phase 1: Feel

**Done.** This section is kept as the record of what was built. The delay it describes exists but is off by default (C3), and its reversal target no longer applies (C2). With inertia only, the scripted Classic bot misses after 13% of reversals, against 75% with the full delay.

Everything here applies to every bot: scripted, random and learned, in training and in the browser. Human controls and raw replay input stay unchanged.

### Turn motor

- Keep the 21 look bins per axis. A bin now means **desired** turn speed.
- Cap combined yaw and pitch at `max_turn_rate` (1,080°/s). Move the velocity vector toward the request by at most 180°/s per tick, without passing it.
- Rotate each tick by the mean of the starting and ending velocity. A full-speed stop takes six ticks (100 ms) and travels 54°.
- At ±89° pitch, clip the movement and drop outward pitch speed. Keep yaw.
- Firing stays available throughout a turn. There is no aim assistance, forced miss or jitter.
- Advance the motor once per tick in `Bot::command`, after choosing the newest eligible decision. Guard against repeated calls for one tick.
- When a decision goes stale (15 ticks), release movement and buttons and brake. Clear motor state on death, respawn, episode reset and policy change.
- Emit ordinary look fractions, so recordings still replay without the model.

### Perception delay

- Keep capturing every three ticks. Store each captured frame and give the policy an older one: **2, 3 or 4 captures old** (100, 150 or 200 ms).
- Redraw the delay every 1–3 seconds from a seeded per-actor stream, moving at most one step each time. Rerolling every frame would mostly average out, and tying it to encounters could leak hidden information.
- Frames never go backwards. A shorter delay skips a frame and a longer one repeats a frame.
- Delay sight, sound and damage evidence together. Store sound and damage directions in world space, then express them relative to the bot's heading on delivery.
- The bot's own motion, health, ammo and weapon state stay current. The policy also receives the frame's age and how far it has turned since that frame, so it can aim relative to an old image.
- Until the first frame of a life is old enough, vision is empty and marked invalid.
- The existing `reaction_delay` setting stays as an optional extra handicap, default 0. It delays whole commands and is not used in training.

A pre-aimed doorway shot is still possible. The bot has to predict the crossing instead of reacting to it.

### Scripted bots

`brain.rs` aims from pixel offsets, so it must subtract its own rotation since the delayed frame. It must also brake into targets. Retune the presets under the new rules before using them as opponents.

### One contract change

Make every state and action addition in one version bump. Until phase 2 the marker fields are zero and the marker action does nothing.

| Group | New values |
|---|---|
| Motor (4) | Requested yaw and pitch rate, end-of-tick yaw and pitch velocity |
| Frame (5) | Valid, age, yaw and pitch change since the frame, ADS amount at the frame |
| Last seen (9) | Valid, kind (goal or opponent), checked, age, uncertainty, bearing sine and cosine, elevation, distance |
| Guess marker (6) | Valid, time since last changed, bearing sine and cosine, elevation, distance |

- State grows from 52 to **76** values. Vision v5 keeps its shape.
- Logits grow from 52 to **64**. The first 52 keep their positions. The 12 new ones are a single marker choice (see [phase 2](#phase-2-marker)), sampled last so the existing draw order is kept.
- Bump the policy contract, state layout and action layout. The look bins change meaning as well as the layout growing.
- Review `SIM_VERSION`. Regenerate only fixtures that involve bots. Human input fixtures must stay identical.
- Update together: `action.rs`, `features.rs`, `runtime.rs`, arena-env, PPO scoring and KL in the trainer, `model.py`, `export.py`, mirroring in `bc.py`, client `model.ts` and `sim.ts`, manifests and validators.
- Keep a build of `30314f5` for viewing `found-b`. The new client will reject its model.
- `BotConfig` gets a developer switch for instant or inertial turning and for delay on or off, so comparisons use one build. Manifests and recordings store the setting.

### Tests

Run fixed seeds with instant turning, inertia only, and inertia plus delay.

1. **Mechanics.** Partial requests, diagonal caps, reversals, pitch limits, ADS, stale input and resets. Native, trainer and WASM paths give the same commands and world hashes.
2. **Delay.** Changing the world inside the delay window changes no policy input except the bot's own state. Frames arrive in order.
3. **Surprise.** A scripted attacker opens fire from behind at 5, 10 and 20 m, landing every body shot and then 80% of them. Record who wins and how the bot kills.
4. **Reversal.** An unkillable target reverses its strafe at 5, 10 and 15 m. Record shots missed in the next 500 ms.
5. **Prepared shot.** The bot holds a doorway while a target crosses. Successful shots must still occur.

| Measure | Starting target |
|---|---|
| Attacker wins from behind, landing 80% of shots | At least 85% |
| Bot wins that encounter by headshot | At most 5% |
| Reversals followed by at least one miss | Originally 60–90%. Now measured only (C2) |

Tests 3–5 use scripted bots here and repeat on the learned bot in phase 3, where the surprise targets count.

**Playtest A.** Play the retuned classic bot under the three settings in shuffled order without labels. Rate each one. This needs no training.

**Just for fun: `found-b`, untrained.** Once the new contract works, run the [weight transfer](#starting-weights) early and play the result with no extra training. Try it with inertia only, then with inertia plus delay, and compare it with the original on the old build. Expect overshooting and late shots. Save a recording and the fixed-test scores as the "hour 0" baseline. This is not a gate, and a bad result doesn't block anything.

**Done when** the mechanics and delay tests pass, scripted bots can still track and win fights, and you pick a setting from playtest A. If reversals look too clean, lengthen the delay before slowing the motor.

## Phase 2: Marker

Bots now see the newest frame by default. Where this section says "delayed frame" or "delayed view", it means the frame the policy receives, whatever its age. The marker must work with the delay on or off, so run the tests both ways.

Each bot has two private points, fixed in the world. Players never see them in a match. The replay viewer can draw both.

| Point | Who controls it | Meaning |
|---|---|---|
| **Last seen** | Automatic | Evidence: "I saw him there" |
| **Guess** | The bot | A belief or plan: "I think he's going there" |

Every fresh opponent or goal sighting updates last seen and moves the guess to the same spot. From then on the bot may leave the guess, move it, clear it or place a new one.

Two points protect the memory. Early in training the bot's marker choices are mostly random, and with a single point it would keep scrambling its only record of the sighting.

### Last seen

- **Write.** The simulation places the point. The network never has to work out coordinates.
  1. In the delayed frame the policy receives, find the visible opponent (or goal) pixels and choose a representative one near the cluster centre.
  2. Read that pixel's stored proximity byte and convert it to distance: about `5 × (255 / byte − 1)` metres. `vision.rs` stores distance along the pixel's own ray, not flat depth, so no further correction is needed.
  3. Compute `eye + ray direction × distance`, using the eye position, view angles and field of view **saved with that frame**. Store the result as a fixed world point.
- **No fresh raycast.** Use the stored depth. A new cast into the live world would reveal where the opponent is now, not where it was seen. Never use actor coordinates, body or head spots, or hidden goal changes.
- **Expected error.** Rounding in the depth byte gives up to about 0.1 m at 10 m, 0.25 m at 20 m and 0.8 m at 40 m. The point is on the visible surface, not the opponent's centre.
- **Priority.** A visible opponent replaces a goal. In a goal drill there is no opponent.
- **Uncertainty.** Start from depth and pixel error. For an opponent, grow it with time at a plausible running speed, up to a cap.
- **Checked.** When the bot can see that the spot is empty, set `checked` and **keep the point**, so the bot can search outward from it.
- **Lifetime.** Keep it until the next sighting, with a 60-second safety cap. The bot sees its age and learns when to stop trusting it. Clear an opponent point when the bot kills that opponent, a goal point when the goal is reached, and everything on death or episode reset.

### Guess marker

The bot makes one of 12 choices with each decision:

| Choice | Effect |
|---|---|
| Keep | Leave it. The default. |
| Move (8) | Shift it forward, back, left or right of the bot's heading, by 1 m or 4 m |
| Place | Put it where the centre of the delayed view hits a surface, using the same stored-depth method. Do nothing if it shows only sky |
| Reset | Return it to the last-seen point |
| Clear | Remove it |

- Repeated moves carry it quickly: five 4 m steps shift it 20 m in a quarter of a second. That allows "he was running left, so I'll look over there".
- It can be moved behind or inside walls. The game never corrects it or reports whether the spot is reachable, because that would leak the map.
- Moves do nothing when no guess exists. It has the same 60-second cap, counted from its last change, and the same clearing rules.
- It only changes what the bot remembers. It has no effect on the world, other players or rewards.
- Start with about 99% probability on Keep, and leave this choice out of the entropy bonus. Otherwise training would push the bot to move the marker at random.

The policy only receives each point **relative to its own body**: how far away, in which direction from where it is facing now, and how far up or down. It never receives world coordinates, for itself or the point. They would mean nothing on a new map and could encourage memorising training maps. The simulation updates the relative values as the bot moves and turns, using its exact position. This is more precise than human dead reckoning and is an accepted advantage. Any error in the original sighting remains. Footsteps and shots stay separate inputs. They never move last seen, but the bot may use them to decide where to put its guess.

### Tests

1. Place a target at known positions, distances, view angles and ADS levels. The stored point matches the visible surface within the expected error, including when the bot turned or moved, or the target moved, during the perception delay.
2. Turn, move and go behind walls with new sightings suppressed and Keep chosen. Both points stay put within encoding tolerance.
3. **Leak test.** Run pairs with identical perceived history, seeds and choices but different hidden opponent routes, with differing sounds suppressed. Both points and all policy inputs must match exactly until new evidence arrives. Any difference stops the work.
4. Every guess choice does what the table says, including with no marker, at a wall and after a reset.
5. PPO scoring matches Rust sampling for the marker choice (`check_sampling.py`).
6. Check actor isolation, respawn, episode resets, occlusion versus empty, and never-seen targets.
7. Replay both points in the viewer with their age, uncertainty and changes.

**Done when** all seven pass on native, trainer and WASM paths where they apply. There is no separate long training phase for stationary goals. That becomes the warm-up drill below.

## Phase 3: Train chasing

### Starting weights

Start from `foundation/found-b@final` with a one-off, explicit transfer script:

- Copy all weights. Add zero weights for the 24 new state columns, so they have no effect at first. Add the 12 marker outputs with zero weights and a bias that favours Keep.
- Use a fresh optimizer and the existing critic warm-up.
- Keep the source file. Record its hash and the transfer in the new checkpoint. Ordinary resume and fork must still reject mismatched contracts.

Before the run, confirm that the original loads, exports and replays on the old build. Then confirm that original and transferred networks give matching values for the first 52 logits on the same input with the new values at zero.

The transferred bot still has to relearn aiming, because its actions and vision timing now mean something different. If a 15-minute smoke run shows no recovery on `aim_visible`, stop and compare against a fresh model.

### Drills

A new `chase` scenario uses an ordinary scripted actor that follows hidden routes chosen from the map's walk grid. The route-follower may know the map because it is a training prop. The learner gets no route, coordinates or scenario ID.

| Stage | What happens | Success |
|---|---|---|
| `recall` | A goal is seen, then lost behind a wall or after a turn | Reaches it |
| `hide` | The opponent is visible for 1–2 s, then ducks behind nearby cover and stops | Finds and kills it |
| `run` | The opponent keeps moving and picks one of several exits | Finds and kills it |
| `long_hide` | The opponent is seen across the map, then hides and waits. Reaching the hiding place takes about 20–40 s | Finds and kills it |
| `double_back` | The opponent mixes stopping, running and returning | Finds and kills it |
| `fight_back` | As above, with weak return fire | Finds and kills it |
| `match` | Ordinary matches against the scripted pool | Existing game reward |

Chase opponents have 40 health, so a kill takes two body hits and most of the challenge is finding them. Set their maximum to 40 as well, or healing takes them to 100. If they get away wounded they can heal back to 40.

**Healing and the damage reward.** The damage reward must not pay twice for the same health. Within one life of an opponent, pay only for damage that takes its health below the lowest point it has already reached. Otherwise the bot could let an opponent heal and hit it again for more reward. This applies in every drill and match. Kill rewards don't change. Build and test it before the smoke run.

**Rewards.** Chase drills use the existing kill and damage rewards, with the rule above. `recall` uses the existing goal rewards. Matches keep the game reward and the two approved fading terms. There is no new chase or marker bonus. `long_hide` makes a long memory worth having, so its useful length can emerge.

**If the guess marker goes unused.** A marker choice only pays off seconds later, so the bot may never discover it. Chasing can still work from last seen alone. If you want to push it after hour 6, the first option is a training-only lesson that compares the guess with the opponent's true position. The bot would never receive that position as an input. It is a form of guidance, so it needs your approval and is not part of this plan.

### Keeping aim in its place

| Share of training decisions | While aim recovers | Once aim is in its band |
|---|---|---|
| Aim drills | 25% | 5% |
| Chase drills, including `recall` | 40% | 55% |
| Navigation | 15% | 15% |
| Matches | 20% | 25% |

The band is 30–45% accuracy on strafing dummies. Also track the median time from an on-screen target appearing to the first hit, with 350–600 ms as a starting guide.

If aim passes the band, remove the aim drills. If it still climbs, propose the short delay (C3) or a slower motor and ask before changing either, because the bot would have to relearn some of its aim. Don't add a penalty for hitting. The current curriculum has no upper-band rule, so this needs a small addition to `curriculum.py`.

### Six hours, one hour at a time

1. **Smoke run.** Starting from the hour 0 bot, 15 minutes to check throughput, exports and recovery. Not counted in the six hours.
2. **Hour 1.** Run with `run.hours=1`, then stop. Review the fixed tests and play it.
3. **Go or no-go.** If it is learning the right thing, resume the same run with a six-hour total. If the drills or mix need changing, fork, which starts a new budget and needs your approval.
4. **Hours 2–6.** Save and export a named version every hour. This needs an hourly milestone option in `train.py`. Play versions as they land if you like. Stop early if two consecutive hours show no improvement.
5. **Playtest B.** Play hours 1, 3 and 6 in shuffled order without labels.

### Fixed tests every hour

Use the same held-out maps and seeds, never used in training. Report misses and timeouts.

| Area | Measures |
|---|---|
| Chasing | Found again after at least 1 s hidden, time to find, wrong exits taken, share abandoned |
| Memory | Goal return success, path length compared with the shortest path |
| Movement | Navigation success, time to goal, sprint and crouch share |
| Aim | Accuracy, time to first hit, misses after reversals (reported only) |
| Fairness | Surprise win rate, bot headshot wins from behind |
| Matches | Win rate against each scripted preset |

As a cheap diagnostic, also run the chase tests twice more: with all marker inputs zeroed, and with the guess locked to last seen. A drop in the first shows the bot relies on the markers. A drop in the second shows its own placements help. Log how often it moves, places and clears the guess, and how far the guess is from the opponent compared with last seen.

Neither test proves the markers beat a GRU trained without one.

### Playtest sheet

For each match, rate 1–5: **fair**, **readable**, **want a rematch**. Then note:

- When you hid, did it come after you?
- Did it search sensibly, or seem to know where you were?
- Could you fool it?
- When you surprised it, did you usually win?
- When you changed direction suddenly, did its tracking feel fair?

**Done when**

- Hour 6 finds a hidden opponent on held-out maps at least 60% of the time in `run`, and beats hour 1.
- Navigation success is at least 70%, the gate `found-b` missed.
- The phase 1 surprise targets hold for the learned bot. Its reversal miss rate is reported, not gated.
- In playtest B, you would rather play hour 6 than hour 1, and it doesn't seem to know where you are.

## Next

1. **Retreating when hurt.** Healing is in, so breaking off a fight can now pay. Some of this may appear in ordinary matches without extra drills.
2. **GRU-only comparison,** if you like the chasing and want to know whether the marker earned its place.
3. **Holding angles, re-peeking and cutting off exits.**
4. **Map objectives,** which would reward positioning in ordinary matches.
5. **Self-play** and the rest of the trainer v4 roadmap.

Weapon changes, new maps and further marker slots stay outside this plan.

## Risks

| Risk | Response |
|---|---|
| Without a delay, the trained bot's tracking feels too perfect | Judge it by playing after hour 1. If it does, propose the short delay |
| `found-b` skills don't survive the new controls | The 15-minute smoke run catches it before the main run |
| The bot never learns to use the guess marker | Last seen still supports chasing. Measure use before adding guidance |
| One hour is too short to show chasing | Judge hour 1 on direction, using the fixed tests as well as feel |
| The bot games a drill, such as camping one exit | Random routes and mixed stages, plus replay review every hour |
| Six hours isn't enough | Report the trend and ask before spending more |
