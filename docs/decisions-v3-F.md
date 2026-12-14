# Arena v3 F — human imitation

| Area | Decision |
| --- | --- |
| Recording eligibility | Keep raw files. Extract verified C3 human sources regardless of outcome. Require current sim, level ID, default tuning, device, end reason, complete tick rows and matching hashes. Accept a Git prefix of HEAD (at least seven digits) or the C3 dev fallback. Use `--client-build SHA` to specify the expected revision when running a matching binary elsewhere. Replay in-sim opponents with recorded seed, actor, policy, temperature, delay and knob overrides. Replay model commands directly. |
| Replay and storage | Two workers by default, configurable from 1 to 16. Verify before writing, then replay a second time with a passive external Bot on actor 0. Stream four C-order NPY arrays per match. The manifest maps numeric prefixes to source paths, full metadata, counts, versions and window settings. The arrays are packed v4 vision, 52 float state features, ten float action labels and integer flags [capture tick, first, alive, source ID]. The file boundary is the episode boundary. |
| Timing and labels | Capture before tick t every three ticks. Reject any death, dead tick, gap or incomplete span through the final label tick. Exclude neutral runs of at least 20 seconds and start fresh chunks after gaps. Average movement and sum raw normalized look rates over three applied inputs starting at t+1. Assist affects replay only. ADS and sprint use majority, fire, jump, crouch and reload use any press. Short crouches survive, but holding them can extend a slide. A held action loses within-window timing, reversals and release/repress edges. |
| Data split and augmentation | Group by level and world seed to keep duplicate exports together. Hold out about 10% of unique matches, at least one. Mirror half the training chunks in expectation, including burn-in. Reverse pixel columns, negate normal x and flow x, strafe and horizontal look. Negate state 0, 4, 6, 32, 42, 44 (right velocity, sin yaw, yaw change, damage direction sine, previous strafe and horizontal look). Map hearing sector k to (-k) mod 8 at 34–41. Keep cosine features, buttons and validation unchanged. |
| Pretraining | Reset on first or gap, then warm each truncated sequence from zero with up to 16 preceding observations without gradients. Train up to 64 subsequent decisions. Mask padding. At temperature one, use applied movement as a proxy for unavailable pre-unit-disk Normal samples, without atanh. Divide summed look by the window length and interpolate the neighbouring contract bins. Use button BCE. Freeze the value head. AdamW, cosine schedule, CUDA bfloat16 and early stopping by validation NLL. Save best weights for fresh PPO initialization and anchoring. |

## Run instructions for E

From `trainer/` with the synced venv and the matching native environment, use an empty extraction destination. The module commands work without installing the trainer package.

```powershell
.\.venv\Scripts\python.exe -m fps_trainer.dataset ..\recordings data\human
.\.venv\Scripts\python.exe -m fps_trainer.bc --data data\human --out runs\bc-01 --export
.\.venv\Scripts\python.exe -m fps_trainer.train configs\pool.toml --init runs\bc-01\bc.pt --anchor runs\bc-01\bc.pt
```

The registered commands are `fps-extract <recordings-dir> <out-dir>` and `fps-bc --data <dir> --out <run>`. The wrapper discovers nested JSON and passes paths via stdin. Native equivalent from the repo root is `cargo run --release --locked -p replay -- extract match.json --out trainer/data/human`. Options include `--workers 2 --idle-seconds 20 --label-shift 1`. Allow about 8 GB per hour of active play for uncompressed vision.

BC defaults to all devices. Use `--input-device mouse`, `gamepad` or `mixed` to select one. For exactly one match use `--smoke --epochs 2 --batch 2 --length 8 --burn 2`. Smoke saves the last epoch and reports no validation. Only the explicit `--allow-synthetic` extractor option accepts a synthetic source, and BC restricts it to smoke mode. To exercise the temporary fixture and export, run `python ../crates/replay/tests/imitation.py --export` from the synced trainer environment.

Each epoch prints total and per-head NLL, top-1 and within-one-bin look accuracy across both axes against the nearest bin, fire precision and recall at logit > 0, and movement cosine over nonzero targets. Undefined ratios report zero. Continuous Normal NLL may be negative and soft targets have irreducible entropy.

## Requests to other silos

- E, incorporate the commands above into the trainer README. Load the checkpoint's `model` into a fresh PPO optimizer. Counters describe BC training.
- Integrator, `[tool.uv] package = false` prevents normal console-script installation. F can edit only script entries. Enable packaging and sync the environment if the short `uv run fps-extract` and `uv run fps-bc` forms are required. Keep the module commands available.
- Integrator, refresh parity fixtures after the version bump. The historical browser session carries sim-0.4.0 and is checked for explicit rejection until replaced. Check the expected browser tick count when replacing it.

## Open issues / known gaps

- A dev build has no revision to compare. Exact replay, version, level and tuning checks still apply. Matching hashes cannot prove the provenance of mislabeled metadata.
- Memory for JSON and tick masks scales with the largest recording per worker. Vision is streamed and memory mapped. A write failure can leave partial arrays without a usable manifest. Retry in a fresh directory.
- The Phase 0 scripted knob methods are stubs. Verify a nondefault preset with effective overrides after B and C merge. Live auto-recording, real held-out performance and PPO startup belong to integration and later data collection.
