## Arena v3 training environment, 2026-12-13

| Topic | Decision |
| --- | --- |
| Map sampling | Draw a shorter-side band, then try up to 32 deterministic seeds using the profile generator. Fall back to the first seed and report requested_band and size_miss. Skip impossible small draws on standard and bypass selection for fixed seeds. Save the exact map spec in summaries and recordings. |
| Assignment | Configured actors start at episode and assignment zero. Queue replacements for the next start. Actor 1 owns the world assignment ID. Active IDs follow the observation through auto-reset. Completed IDs travel with stats. External actors share one interface and the trainer chooses learner rows. |
| Scripted actors | Apply preset overrides before per-episode jitter using separate actor streams. Store effective knobs, temperature and reaction ticks in bots. The file seed and actor index seed bot execution. Preserve commands for both actors and the existing assist layout. |
| Shaping | Scan plane B opponent flags once per capture. Count visible ticks and shots using that observation. Count newly visited cells after each living tick, clearing on respawn. Keep counters active at zero weight. Patches affect future events and preserve pending rewards. |
| Match end | Preserve Fragger defaults. For v3 the trainer supplies signed event weights, positive win magnitude and 5 kills / 60 s. Finish all events on the terminal tick and add ±win once to base return before delivery, including dead slots. Equal kills draw. Report actual elapsed ticks. |

## Requests to other silos

No contract changes requested. E owns training defaults, assignment tracking, frozen model lifetime and shaping schedules under C4.

## Open issues / known gaps

Phase 0 aliases training to standard and scripted presets to classic. Recheck small training maps, spawn pairs and actual override/jitter variation after A and B merge. The smoke test checks effective settings against the recorded bot. The deterministic seed's winner and timing may change with gen_v3.
