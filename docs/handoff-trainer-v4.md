# Handoff: orchestrating trainer v4 (Phases 5–8)

You are the orchestrator for `docs/plan-trainer-curriculum.md` in `C:\dev\fps-rust`, branch `v3/base`. Read that plan in full first: goals, decisions T1–T16, the Phase 5–8 sections, the executor notes and the **Done** notes under Phases 0–4. Then read `DECISIONS.md` (the "Trainer v4, Phase 1–4" sections at the end) and `trainer/README.md`.

The user's instruction for this plan is: **use ChatGPT Codex (`codex exec`) to execute each phase sequentially, one phase at a time, and Claude reviews the work after each phase.** You brief Codex, wait, review, verify, commit, then move to the next phase.

## State (2026-12-18)

See the [repository overview](../README.md#training-handoff) for the completed run, model location and checks. Earlier examples that use `foundation/found-a@final` predate the replacement run.

| Phase | Commit | Status |
| --- | --- | --- |
| 0 Fix-up, docs archive | `a516faa` | Done |
| 1 Run layout, naming, lineage, forking | `d9df893` | Done |
| 2 Robustness, supervisor | `383b206` | Done |
| 3 Logs, `status.json`, `fps-status` | `7bf7386` | Done |
| 4 Scenarios in sim/arena-env (`sim-0.7.0`, obs v5) | `4ad1a29` | Done |
| 5 Curriculum engine | `5cacd38` | Done |
| 6 Queue and 6-hour foundation run | `f9da03c`, `1a1d7e5`, `30314f5` | Completed locally as `foundation/found-b` at iteration 4,071 |
| 7 Self-play fork | - | Next, using `foundation/found-b@final` |
| 8 Experiments and round-robin comparison | — | |

Plan Done notes were committed in `a82c5ab` and with `4ad1a29`. The working tree was clean after `4ad1a29`.

## How each phase was run

1. **Brief.** Write a brief to the session scratchpad (not the repo). Point Codex at the plan section, the relevant DECISIONS entries, the files from earlier phases it builds on, and the constraints below. Ask for a final reply listing the files changed, a design summary, the tests run with results, what it couldn't verify, and every decision the plan left open.
2. **Run Codex in the background** (PowerShell, `run_in_background`):
   ```powershell
   $s='<scratchpad>'; Get-Content "$s\phaseN-brief.md" -Raw | codex exec -s workspace-write -C C:\dev\fps-rust -o "$s\codex-phaseN.txt" - *> "$s\codex-phaseN.log"
   ```
   Never use `--dangerously-bypass-approvals-and-sandbox`. Use a fresh `codex exec` per phase (the user asked for "a new codex session" for Phase 4).
3. **Review.** Read the `-o` output, then `git status` and `git diff`. Read the new modules in full. Check the plan's rules: minimal shaping (T3), no privileged observations, and stage-only task rewards never reaching `match`/self-play. Fix small problems yourself (examples so far: restored league-snapshot pruning in Phase 1; put entropy and explained variance back on the console line in Phase 3). For a disagreement over a plan decision, ask the user.
4. **Verify yourself.** Codex can't run `uv` or the venv Python in its sandbox, so you run:
   - `cd trainer; uv sync -q`, then `uv run python tests/check_runs.py`, `check_robust.py`, `check_status.py`, `check_league.py` (plus any new `check_*.py`).
   - If Rust or the client changed: `cargo test --workspace --release`, `cd client; npm run parity`, `node tests/client-v3.mjs`, `npx tsc --noEmit`.
   - The phase's own **Done when** smoke, run for real on the GPU (examples: Phase 2 ran `FPS_FAULT=... uv run fps-supervise new configs/smoke.toml --name p2-smoke --set ...`; Phase 3 ran the trainer, killed it and checked `fps-status --latest`; Phase 4 probed observations through the Python bindings and replayed episodes in the browser viewer).
   - `UV_SYSTEM_CERTS=true` is set as a user env var. If `uv` fails with `invalid peer certificate: UnknownIssuer`, the shell predates it: `export UV_SYSTEM_CERTS=true` or pass `--system-certs`.
5. **Clean up smoke output.** `trainer/runs/` is gitignored, but delete your smoke run folders (`trainer/runs/misc/<name>`) and `trainer/runs/registry.jsonl` if only smoke rows are in it, so the user's registry starts clean. Delete any temp files you put under `client/public/`.
6. **Commit** on `v3/base`, one commit per phase: `Trainer v4 Phase N: ...`, a body saying "Implemented by Codex ...; reviewed and verified ...", ending with the `Co-Authored-By` attribution line given in your session's system reminder. Add a `**Done 2026-..-..**` note under the phase's "Done when" in the plan (commit id, what was verified, what is still open). Don't push.
7. Report to the user in a few lines, then start the next phase.

### Codex constraints to put in every brief
- Do NOT commit or switch branches; leave changes in the working tree.
- No `uv`/venv; use system `python` for `py_compile` and pure-Python tests. Tests are plain scripts in `trainer/tests/check_*.py` (no pytest), runnable from `trainer/`.
- Rust: `cargo fmt -p <crate>`, never `--all`. Keep diffs focused.
- Update `trainer/README.md` and add a "Trainer v4, Phase N" table to `DECISIONS.md` in the existing format.
- If a plan decision turns out wrong in practice, implement the closest faithful option and flag it; don't silently deviate.

## When to stop and ask the user
- **Phase 6 split (user, 2026-12-14).** Codex builds the queue and the day config; Claude reviews them, then runs a 20-minute dress rehearsal with fault injection, calibrates the gates and hands the user the detached start command.
- If a plan decision looks wrong, or anything needs a user decision.

## Notes for Phase 5 (curriculum engine)
- **Hooks already in place.** `console.banner(reason, run, iteration, elapsed, rate, stage)` exists for stage-change and review banners. `console.table(rows)` accepts per-scenario rows with `gate = {metric, value, threshold, lower_is_better}` and prints ✓/✗; today `Console.log` passes a single `"match"` row. `status.json` (`fps_trainer/status.py`, `Progress`) already has empty fields for stage, stage age, unlocked stages, gate metrics and the review table. `robust.guarded(name)` is meant to wrap review evaluations. Events go through `Recovery.emit`. Milestones belong in `milestones/<stage>.pt`; `runs.resolve` already parses `<run>@<milestone>`, and checkpoint pruning ignores `milestones/`.
- **Env API (Phase 4).** `ArenaEnv.set_scenario_weights({id: w})` **replaces** the whole mix at each world's next reset: omitted ids get weight 0. `env.active_scenarios()` lists each world's current id. Episode infos carry `scenario`, `scenario_kind`, `success`, `goals_reached`, `time_to_goal`, `dummy_kills`, `time_to_first_hit`, `placement_miss` and behaviour stats. `metrics.jsonl` rows have `by_scenario`. Scenario `reward` tables patch the global weights by key.
- **Known quirks to handle.** `explore` always reports `success = 1` (it has no gate, so exclude it from success gates). The viewer labels `weak`/`passive` bots by their base preset `scripted:classic`; that's cosmetic.
- **Phase 5 Done when:** an 8-minute smoke with tiny thresholds passes all stages, reaches blend mode, survives a supervisor restart mid-stage with identical curriculum state (use `FPS_FAULT=crash@it:N`), and `fps-curriculum hold/advance` work.
- **Per-scenario advantage normalization** changes the PPO update. Check it against `train.py`'s current normalization, and check that warm-up/anchor paths still work.

## Open items carried forward
- Not yet exercised live: Ctrl-C forwarding under `fps-supervise` on Windows (it should checkpoint and exit 0) and the trainer's `SetThreadExecutionState` keep-awake. Check both in the Phase 6 rehearsal.
- User spot-check of the six scenario kinds in the episode viewer (Phase 4).
- From Phase 0: the D11 browser checklist (see the Step 9 note in `docs/archive/plan-v3-fixup.md`).

## Memory and conventions
- Auto-memory has notes on Codex CLI delegation, docs hygiene (`docs/` = live context and open plans; move finished plans to `docs/archive/`), emergent behaviour with minimal shaping, and human-like perception. Follow them.
- When the plan is complete, move it and this handoff to `docs/archive/`.
