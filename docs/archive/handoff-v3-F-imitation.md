# Handoff v3-F: human recordings to (observation, action) shards to BPTT behaviour cloning

Read `docs/archive/plan-arena-v3.md` first, especially contracts C3 and C5. Also read:
- `rebuild.md`: "Recording contract for the offline trainer", "Observation format v4" and "Policy contract v2" (action layout)
- `docs/archive/bot-plan.md`, the imitation notes
- `DECISIONS.md` line 143, "RL from scratch first, imitation of human play later"; "later" is now

Your branch is `v3/f-imitation`.

## You own

- `crates/replay/**`
- the new `trainer/fps_trainer/dataset.py` and `bc.py`
- `trainer/pyproject.toml`, script entries only

`model.py` and `train.py` are read-only. Silo E wires `--init` and `--anchor`, which load your checkpoint.

## Why this works

Recordings store only commands plus state hashes. The sim is deterministic, so replay regenerates every observation exactly. The extractor replays a human recording and attaches a **passive bot sensor to actor 0**. The sensor captures vision and state features at the bot cadence (every 3 ticks) exactly as a bot in that body would see them. It pairs each capture with the human's next commands. A policy trained on these pairs sees the same inputs at inference time.

## Tasks

1. Preserve all source files. Default to verified human matches, wins and losses alike. Skip bots, unknown sources, mismatched builds, incomplete files and incompatible tuning with reasons. Exclude inactive spans (initial heuristic 20 s of neutral input, configurable), retain shorter pauses and start new chunks at gaps. Keep device metadata including mixed sessions. Allow explicit synthetic fixtures only for checks. Restore effective scripted knobs for verification.
   **`Recording.meta`.** C3 is already passed through by Phase 0. Expose it to the extractor.
2. **`replay extract <recordings...> --out <dir>`**, native with bounded file workers. Provide fps-extract <recordings-dir> <out-dir> via a Python wrapper that discovers nested files and invokes replay extract. Stream bounded shards for 32 GB RAM.
   - Verify the hashes while replaying, and skip with a reason on a mismatch or a version mismatch.
   - At each decision tick t (`t % 3 == 0`, same phase as bots), capture the observation for actor 0 using the bot's own capture path: vision v4 planes, 52 state features, hearing.
   - The state features include "previous input", taken from the human's applied command.
   - Write labels for the decision period, configurable by `--label-shift <ticks>` (default 1, matching the bot's capture + 1 apply latency):
     - **move**: the mean of the 3 ticks' (move_x, move_y)
     - **look**: the *sum* of look_x and look_y over the 3 ticks, in units of `max_turn_rate` per tick. Store it raw with window length. Divide by three before binning because the action is held for three ticks. Drop partial windows and windows crossing death or end of file. The binning happens in Python, so the bin rule can change without re-extracting.
     - **buttons**: majority for sustained controls, any for fire, jump and reload. Preserve short crouch presses when possible. Document lossy edge cases.
     - per-step **flags**: life start (`first`), alive, `meta` index
   - Shard format: `.npz` or a raw `.npy` plus a JSON index. Per shard:
     - vision as uint8 planes, compact (decode to 10 channels in Python with the same decode as `features.rs`, ported and tested against Rust)
     - state float32 `[N, 52]`
     - labels
     - episode and life boundaries
     - a source index (file, meta)

     Add a manifest that records `sim_version`, `obs_format`, `mapgen_version` and the counts.
   - Gamepad recordings: the assist floats are **excluded** from the labels (the policy must not learn assist). Flag these samples via `meta.input_device`, so they can be filtered out.
3. **`dataset.py`.**
   - Loads shards and yields **sequence chunks**: length L (default 64 decisions), with burn-in B (default 16), within one life.
   - Mirror augmentation, with probability 0.5 per chunk:
     - flip vision x, and negate the x component of the normals and the screen-flow x
     - negate strafe and look x
     - mirror the hearing sectors and the yaw-related state features (list them explicitly)
     - leave buttons unchanged
   - Train and validation split by original match, keeping all chunks together. Never augment validation. Permit explicit single-file smoke mode without claiming held-out metrics.
4. **`bc.py` (BPTT).**
   - Model: the existing `Policy` from `model.py`.
   - Loss: the negative log-likelihood of the human action under the policy's distribution, using the same parameterization as `score()`:
     - move: Normal with tanh mean and clamped log spread as in score(). Use observed movement as a proxy for unavailable pre-clamp samples. No atanh transform. State the unit-disk approximation.
     - look: cross-entropy on soft two-bin targets. Linearly split the raw look value between its two neighbouring `LOOK_BINS`. This is more faithful than snapping to the nearest bin.
     - buttons: BCE.
     - Leave the value head untrained. Aggregate match outcomes lack per-step returns.
   - **Truncated BPTT:** run the GRU from zero (or the stored state) over the burn-in without gradient, then over L steps with gradient. Detach between chunks. Reset the hidden state at `first`.
   - Use AdamW with cosine LR, mixed precision on cuda, and early stopping on validation NLL.
   - Write the C5 checkpoint (`model` state_dict plus `bc` info: data manifest, epochs, val metrics) and optionally the ONNX export through `export.py`, which you may import.
5. **Metrics:** validation NLL per head, look-bin top-1 and within-one-bin accuracy, fire precision and recall, and move cosine similarity.
6. Write docs/archive/decisions-v3-F.md including imitation run instructions for E to incorporate into trainer/README.md.

## Acceptance

Use one short current-version synthetic recording to check observation parity and held look reconstruction. Arbitrary tick inputs cannot all round-trip exactly. Check that BC reduces loss on a tiny sample, allowing for soft-label entropy. No dependence on old recordings or a new benchmark controller. Integrator owns SIM_VERSION.
