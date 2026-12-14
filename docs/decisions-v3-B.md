# Arena v3 scripted bots

| Topic | Decision |
| --- | --- |
| Policy contract v2 stand-ins | Keep the observation, action layout, sampler and 20 Hz schedule. Accept `scripted` as an alias for `scripted:classic`. The six canonical suffixes are classic, hesitant, overcorrector, tagger, camper and parkour. Exact classic defaults call the original pure function. |
| Scripted settings | `ScriptedKnobs::values()` supplies all 20 effective numeric fields in recording order. The declarations in `bot/preset.rs` define inclusive bounds. Engage modes are fight 0, tag 1 and hold 2. Browser updates patch current values atomically. Jitter (fix-up D10) draws each knob in the preset's `jitter_ranges()` (common ranges plus the preset's own; each contains the preset value) by moving it from its value toward a uniform draw from the range, the whole range at amount 1, so a jittered classic can gain hesitation, bursts, noise and flourishes. Other nonzero settings are scaled by `1 ± amount`. Values are clamped, integer durations rounded and the delay endpoints ordered. Mode and the five-tag threshold stay fixed. |
| Memory and randomness | Derive the private brain stream from the initial per-actor PolicyRandom state XOR 0x425241494e5f7633. Neither sampling nor random-policy draws advance it. Clear memory and queued commands on own respawn, policy change or knob application. RNG streams continue. Respawn keeps overrides and switching policies discards them. |
| Aim and timing | Use screen displacement corrected by observed camera rotation, smoothed with the previous velocity estimate. Apply extra lateral gain for three decisions on reversal. Draw ADS and hesitation on acquisition. Burst timing follows continuous visible tracking in 50 ms increments. |
| Tagger | Use visible mask depth at the spot or nearest visible opponent pixel. After each approach, sprint away and turn back. Require visible separation beyond range plus 0.5 m before another close approach. Clamp sampled fire off before tag five even at high temperature. Tag five immediately enables classic until a public Died event clears memory and pending inputs. No reward or world rule changes. |
| Camper and parkour | Compare three proximity regions for side cover, exits and faces. Camper scans a 70 degree arc and relocates after 8 s, damage or hearing over 0.6. Parkour uses per-decision movement probabilities, a 300 ms jump hold and a release decision for traversal. |

## Requests to other silos

None. Integrator can fold the rows above into the policy contract v2 stand-in and implementation notes in rebuild.md.

## Open issues / known gaps

- These are initial tuning choices. Short seeded matches check repeatability. Controlled observations exercise five distinct tags and both death resets. No matchup study or estimate of natural five-tag frequency on the new maps.
- In a multi-dummy playground any public death clears Tagger. The planned arena has two actors.
- Browser library tests run natively. End-to-end WASM recording and replay parity remain Phase 2 checks.
