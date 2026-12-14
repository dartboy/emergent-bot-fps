# Handoff v3-B: one scripted brain with knobs and six presets

Read `docs/archive/plan-arena-v3.md` first, especially contract C2, and `rebuild.md` "Policy contract v2", which covers stand-in policies. Your branch is `v3/b-scripted`.

## You own

- `crates/sim/src/bot/*`
- `bot_set_knobs` in `crates/browser/src/lib.rs`
- `crates/sim/src/lib.rs`, module lines only

## Facts you need

- `scripted_logits(vision, state, out)` in `bot/policy.rs` is a **pure function**. It turns toward the body spot (vision channel 8), or the head spot (channel 9) when the body is behind cover. It fires when an opponent pixel (channel 6) is within `FIRE_CONE_DEG` 1.5°. Otherwise it turns toward the last hit or the loudest hearing sector, or wanders and steers off walls (`WALL_AHEAD`).
- Bots decide every 3 ticks (`DECISION_EVERY`). Logits are 52 floats:
  - move mean (2) and move spread (2)
  - 21 look-x bins and 21 look-y bins (`LOOK_BINS`)
  - 6 buttons: fire, ads, jump, crouch, sprint, reload
- `PolicySource` and `Bot::set_policy` live in `bot/runtime.rs`. Reaction delay and temperature are already per-bot config.
- Traversal (vault, mantle and climb) triggers from the **jump** input near a face (`traversal.rs`). Slide is crouch while sprinting. A crouch-landing out of a sprint jump also slides.
- Bots **perceive like a human**. A scripted brain may read only the bot's own vision, state features and its own memory: no world queries and no opponent position from the sim. Distance to the opponent comes from vision proximity at the spot pixel, `d = 5/p - 5`.

## Design

`ScriptedBrain` holds per-bot state, reset on respawn and on policy or knob change. It is seeded from the bot's existing RNG stream, so runs stay deterministic. It contains:

- the target's screen position history (last few decisions) and its angular velocity estimate
- time on target, burst state and the hesitation timer
- the mode: `Search`, `Engage`, `Flee` or `Hold`
- the tag count and the hunter flag
- the hold anchor heading and timers

`scripted_logits` stays as-is and is called by `Classic` with unchanged knobs. Modified classic uses the configurable path. The new path is `ScriptedBrain::decide(knobs, vision, state, out)`.

Keep the unchanged classic RNG sequence intact. Give new brain randomness a deterministic independent stream. Use only a public round lifecycle signal to clear Tagger mode on either death, never enemy location. If no public death signal is available, reset on either respawn. Require separation and reacquisition before another tag. No navigation graph, shared map memory or new NN inputs.

Use named min/max fields for ranges. Jitter continuous settings within bounds, keep ordered endpoints, round counts, leave categories, fixed zeros and the five-tag threshold alone. Reject unknown or invalid overrides. Expose effective values for recording.

`ScriptedKnobs` (all Copy). Each field gets a documented range, used by `jitter`.

| Knob | Meaning |
| --- | --- |
| `fire_cone_deg` | aim error tolerated before firing |
| `fire_delay_ms` (min, max) | on-target time before the first shot (hesitation) |
| `burst_ms`, `burst_pause_ms` | trigger discipline |
| `aim_gain` | fraction of the angular error corrected per decision (1.0 = classic snap) |
| `aim_lead` | fraction of the target's angular velocity predicted. Negative means lag. |
| `overshoot` | extra correction applied for N decisions after the target reverses lateral direction |
| `aim_noise_deg` | Gaussian noise on the aim point |
| `ads_chance` | |
| `engage_mode` | `Fight`, `Tag` or `Hold` (u32 enum) |
| `tag_range_m` | 1.5 |
| `tags_to_hunt` | 5 |
| `flee_ms` | |
| `hold_relocate_ms` | |
| `hold_scan_deg` | |
| `move_jump_rate`, `move_slide_rate`, `move_traverse_bias` | parkour: seek faces and press jump near them |
| `strafe_while_firing` | |

Presets. Tune the values, but keep the character:

| Preset | Character |
| --- | --- |
| classic | Today's bot, exactly. It routes to `scripted_logits`, so its logits are bit-identical. |
| hesitant | Classic aim, `fire_delay_ms` 300–800, bursts with pauses. |
| overcorrector | `aim_gain` about 0.5, `aim_lead` negative (it lags), `overshoot` high on reversals, so strafing beats it. |
| tagger | `Tag` mode: search, close in, and tag when the opponent is visible and within `tag_range_m`. Then flee: turn away from the last seen bearing, sprint, prefer directions with far proximity, and slide or jump. After `tags_to_hunt` tags it becomes a **hunter** with classic aim and fires until either pawn dies (a respawn of either resets it). It never fires before hunter mode. |
| camper | `Hold` mode: move until cover (high proximity) is near on one side, crouch, and scan an arc facing the most open direction. Fire classic-style when the opponent is in view. Relocate after `hold_relocate_ms`, or on damage or loud hearing. |
| parkour | Overcorrector-to-hesitant aim, high jump, slide and traverse rates. It seeks faces and ramps, strafe-jumps and slide-jumps. |

## Tasks

1. Implement C2 exactly: names, `ALL`, `label`, `knobs`, `jitter` (clamped to range), `with_overrides`, `Bot::set_scripted_knobs`, and `PolicySource::Scripted(preset)` name round-trips. `"scripted"` aliases `"scripted:classic"`.
2. Add `ScriptedBrain` and the presets above.
3. Add `bot_set_knobs(actor, json)` to the browser crate. Reuse `parse_flat_json`.
4. Update `rebuild.md` notes in your decisions file only, `docs/archive/decisions-v3-B.md`. The integrator edits `rebuild.md`.

## Acceptance

Pin classic logits and run a short seeded preset smoke including a Tagger reset. Keep detailed matchup studies optional. Integrator owns SIM_VERSION.
