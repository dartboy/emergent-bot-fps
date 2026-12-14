## Arena v3 browser matches and recordings, 2026-12-13

| Topic | Decision |
| --- | --- |
| Match identity | Procedural rounds keep the decimal u64 map seed, profile, resolved side and mirrored pair mode. Every fresh world draws 53 independent random bits for an exactly representable JSON seed. Rematch retains the resolved map. |
| Match limits | Count kills and player deaths from all death events, then compare kills after the complete tick. Stop catch-up immediately at the first limit. Defaults are 5 kills and 18,000 ticks. Practice disables both limits. Playground stays open-ended. |
| Opponents | Migrate scripted to scripted:classic. A policy, model or sampling change starts a fresh procedural round. Browser presets use their defaults. Save effective knobs, reaction ticks and temperature from bot_info. World seed and actor index reproduce the bot streams. Parity restores knobs before stepping. |
| Models | Allowlist six original Fragger pairs in dev. Migrate the old IndexedDB current entry to its model_id and save imports by id. Preserve contract checks and the trial inference. Training version is informational. External commands replay directly, with identity in agents and meta. |
| Capture | Start at tick zero and record stepped commands, actor-zero assists and state hashes. Automatic files need at least 1,200 ticks and a nonzero player command. Count devices on active input ticks. F5 takes over with a fresh manual round. Refuse unrecordable debug mutations during capture. |
| Durability | Store JSON fragments under session id and starting tick in IndexedDB. Commit a matching header with each chunk every 300 ticks, on hide and on finalization. Export concatenates each field in tick order into one JSON file per session in a store-only ZIP32 archive. Warn at 80% of the configurable 256 MB budget and stop at capacity without evicting older data. |
| Archive | Dev uploads completed sessions and removes the local copy after acknowledgment. Failed uploads remain available for retry or export. Server paths use UTC, sanitized policy and profile, with exclusive creation. Clear operates on selected local sessions only. |

## Requests to other silos

No contract changes requested. At Phase 2, verify the merged Training profile and preset behavior after the planned version bump. Keep the original Fragger exports available at the Phase 0 path.

## Open issues / known gaps

- This worktree uses Phase 0 geometry and preset stubs. The optional advanced knob editor was omitted.
- A hard shutdown can interrupt the latest transaction or POST. Recovery reaches the last committed complete tick. Use End match and wait for the save before closing the tab. A recovered prefix can be exported locally.
- Manual acceptance remains. Switch Fragger iterations in one browser session, check normal limits, ties, rematch and practice across hide/resume, verify F5 locks, simulate a failed upload and retry, then watch an eligible auto-save to the end and check hashes and metadata. Check local quota, ZIP export, selected Clear and migration from the single saved model in a real browser.

