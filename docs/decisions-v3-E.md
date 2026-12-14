## Trainer, arena v3, 2026-12-13

| Topic | Decision |
| --- | --- |
| Learner identity | Resolve learner slots once from configured actors. In league play actor 0 learns. Actor 1 can become external for a frozen match. Queue after reset and each auto-reset, verify C4 IDs and rate the completed assignment. Batch valid frozen rows by snapshot and reset per-slot memory on first. |
| Delayed rewards | Reserve rollout row zero for the previous open action per learner. Defer that action until valid or done, carrying its pre-action GRU state, observation, anchor logits, action, log probability, value and accumulated reward. Bootstrap preceding decisions at the deferred value. Death alone does not terminate GAE. |
| Schedules | Count one step per world per decision period including dead time. Patch the two shaping weights before each rollout. Fade the independent frozen anchor on the same counter. Cache its no-gradient recurrent outputs on valid observations. PPO adds forward KL summed over pre-clamp Gaussian move, both categorical looks and six Bernoulli buttons. |
| Metrics | Report base, shaping and total returns per completed match. Prefer env visibility and fall back to channel 6 at decision cadence. Correct the final period from elapsed ticks. Both simulation rates include rollout and update time. |
| Pool and promotion | Start 32 worlds with equal map bands. Draw hesitant, overcorrector and tagger at twice the other presets' weights. Init loads weights only. Promotion starts a new run with the parent's latest model as the first snapshot, preserving optimizer, counters, schedule, rating history, RNG and SHA-256 anchor reference. Resume uses the saved config. Both restart worlds and memory. Compare policy contracts, treating training sim versions as informational. |
| Snapshot sampling | Sample without replacement with 80% PFSP, 10% uniform and 10% weighted by loss rate. Use one virtual win and loss, draws worth half. Active and queued references share the cap. Use the pool while outgoing snapshots drain. Keep 16 recent, every 500th iteration, four highest Elo and four lowest smoothed win rates below half after at least five games. Protect the last committed snapshot set until latest.pt is replaced. |
| Elo and evaluation | Online Elo uses K=16, fixed scripted ratings and a fixed random baseline. Classic is 1000. Import the other presets from a preset-only evaluation. With no calibration, ratings start provisionally at 1000. Evaluate A/B games on identical fixed seeds and mirrored starts, omitting the initial match so record_next captures both sides. Report literal wins per match and time-weighted no-target shots per minute. Evaluation data never enters snapshot discovery. |
| Exports | Pass pool, league, calibration, schedule, init, anchor and parent provenance through the existing manifest training dictionary. No ONNX graph change. |

## Requests to other silos

- Integrator, run the planned short pool → promotion → league check against D and F, including a queued frozen game and an anchor restore. Confirm F's final CLI and output filenames against the README at merge. No changes to C4 or C5 requested.

## Open issues / known gaps

- The sandbox denied the worktree interpreter access to its Python 3.12 standard library. The fake checks ran with Python 3.13 and NumPy. PyTorch, native integration, BC loading, exports and viewer playback remain unverified here.
- Run preset calibration before interpreting Elo. Evaluation currently simulates a discarded initial match for each scored match because C4 starts recording on the following episode.
- Restart discards unfinished worlds and their pending actions. Checkpoints resume training at saved counters, without exact simulator continuation. Keep the original anchor file at the saved path.
