# Handoff for planning bot aim and spatial memory

**Next session: produce an implementation plan for review.** Inspect the current code, recommend a design for each open choice below, and lay out milestones, compatibility decisions and tests. Leave implementation and training for after review. This brief takes priority over resuming the earlier self-play roadmap.

## What success feels like

A prepared bot can land an exceptional shot as you cross a doorway. Surprise it from the side and you should see it commit to a turn. Reverse a strafe and it may overshoot, brake and correct. Break sight behind a long wall and it may check the wrong exit. The player can exploit those mistakes. The bot can also win by being hard to hit, taking cover, or anticipating where a wounded opponent will go.

Make good positioning and prediction valuable. Preserve the possibility of a great flick. All specialists should play under the same mechanical and information limits. Settle camera behavior before substantial spatial-memory training because it changes scanning, navigation and what the bot sees while turning.

## 1. Bot look controls

**Current behavior.** The simulation runs at 60 Hz. The policy chooses one of 21 signed turn-rate fractions per axis at 20 Hz. At the default 1,080 degrees per second, a held full-rate command can turn 54 degrees in one decision interval. The next command can stop or reverse instantly. The runtime schedules a decision for capture tick + 1 + optional reaction delay. That delay affects the entire command, including movement and fire.

**Agreed direction**

- Give turning persistent angular velocity with finite acceleration, braking and reversal. Keep fast large turns, fine corrections and steady aim at rest. The bot should learn when to brake.
- Allow shots throughout a turn. Avoid mandatory pauses on sighting a target, forced misses, automatic target locking and per-frame crosshair jitter.
- Preserve predictive play. A bot already holding an angle can fire as the opponent crosses it. A surprise turn should cost time naturally. Keep human controls unchanged.

**Decisions for the plan**

1. Compare keeping the existing bins as desired angular velocity with commanding acceleration directly. Explain zero input, stopping, direction changes, diagonal limits, pitch limits and ADS. Recommend a baseline with measurable turn and stop times. No tuning values are settled.
2. Identify where bot motion advances each simulation tick between decisions. Cover scripted bots, learned bots in training and deployment, stale inputs, respawn and replay. Specify what the policy can observe about requested versus applied motion. It already receives previous applied input.
3. Start with a deterministic comparison. Evaluate modest reaction-time variation separately. Distinguish delay in responding to new evidence from delaying aim alone or queuing all actions. Aim-only lag can desynchronize firing, and whole-command lag also changes dodging. Avoid stale decisions overriding newer ones.
4. If needed, compare a small motor error that persists through a movement. Keep any randomness seeded, reproducible and consistent between training and play. Noise may teach compensation instead of tactics. Retain it only if it improves observed behavior.

**Checks.** Compare instant turning, deterministic inertia and any timing variant on the same encounters. Record angular speed, time to acquire, overshoot, correction and hits for small corrections, large turns, reversals and stationary holds. Compare surprise encounters with anticipated peeks. Watch replays for wobble, sluggishness and scripted bots that can no longer track. Later compare whether cover, dodging and pre-aiming actually improve outcomes.

## 2. Spatial memory beacon

**Current behavior.** The existing scenario beacon is a world objective rendered with depth testing. Observation channel 7 distinguishes it from ammo. The policy already has recurrent memory. Neither fact settles how to represent a remembered point. Keep the visible training objective distinct from a bot's private memory of a place.

**Agreed direction.** A bot should retain a useful location after turning away, moving or losing line of sight. Start with a stationary objective. Extend the idea to an opponent's last observed location and eventually to route prediction. A remembered location can be wrong. Hidden movement must never silently update it. New legitimate cues such as footsteps can inform a prediction only to the extent the bot could perceive them.

**Decisions for the plan**

- Compare a recurrent-only baseline with an explicit per-bot spatial marker. For a concrete first candidate, consider one remembered point acquired from visible evidence, anchored in the world and read relative to the moving bot. This is a proposal. Decide whether to expose a bearing and distance, a separate visual representation, or another encoding. Explain how a point behind the camera remains useful.
- Decide who writes the marker and when. Compare automatic capture with learned placement. Specify what depth or position can be inferred from existing observations, and account for any new information granted. Avoid privileged coordinates, hidden pathfinding guidance and leaking the next goal.
- Define validity, age, uncertainty, replacement, revisiting an empty location, reacquisition, goal completion and life resets. Separate remembered evidence from live visibility. Decide whether one slot suffices before expanding scope.

**Checks and progression**

1. See a goal, turn away, move, then turn back or return. Compare against memory disabled and recurrent-only baselines on held-out maps.
2. Navigate around a wall while retaining the destination. Test a never-seen goal, an occluded goal and a goal behind the camera separately.
3. Have a passive opponent appear and hide. Score reacquisition first. Progress to branching exits, doubling back, return fire and ordinary matches. Temporary extra health or invulnerability are drill options.
4. Run paired cases with identical perceptible history but different hidden routes. With the same seed, memory should agree until fresh evidence arrives. Suppress differing sound cues for this check. Verify no cross-life or cross-actor leakage.

## Repository starting points

- Look decoding, scheduling and feedback — [action.rs](../crates/sim/src/bot/action.rs), [runtime.rs](../crates/sim/src/bot/runtime.rs), [features.rs](../crates/sim/src/bot/features.rs), [input.rs](../crates/sim/src/input.rs), [pawn.rs](../crates/sim/src/pawn.rs), [tuning.rs](../crates/sim/src/tuning.rs).
- Goal placement and perception — [scenario.rs](../crates/sim/src/scenario.rs), [vision.rs](../crates/sim/src/vision.rs), [world.rs](../crates/sim/src/world.rs).
- Training and contracts — [model.py](../trainer/fps_trainer/model.py), [trainer guide](../trainer/README.md), [decisions](../DECISIONS.md), [prior training handoff](handoff-trainer-v4.md).

Trace both runtime and external trainer paths before choosing an integration point. Address model input and action semantics, checkpoint reuse, recorded commands, determinism, native/browser parity and viewer diagnostics. The prior handoff reports a completed foundation run named `foundation/found-b`. Treat it as a potential baseline. Check compatibility before assuming it can resume under new control semantics.

## Longer-term context

Share movement, aiming, navigation, spatial memory and basic combat. Then fork fully trainable specialists with real matchup weaknesses. Deliberate pursuit, cover use, evasion and flanking are advanced objectives. Use purposeful scripted opponents and staged scenarios, then introduce other forks and historical snapshots early enough to test generalization. Evaluate matchups and behavior alongside win rate.

Weapon spread, ADS tradeoffs, map changes such as branching corridors, personality selection between lives and full specialist curricula are later work. Keep this plan focused on the two foundations and the smallest drills needed to validate them.
