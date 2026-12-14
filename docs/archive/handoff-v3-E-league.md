# Handoff v3-E: trainer: scripted pool, shaping fade, init and anchor, PPO league with Elo

Read `docs/archive/plan-arena-v3.md` first, especially contracts C4 and C5, plus `trainer/README.md` and the Trainer rows in `DECISIONS.md`. Your branch is `v3/e-league`.

## You own

- `trainer/fps_trainer/train.py`, `config.py` and `export.py`
- the new `league.py` and `eval.py`
- `trainer/configs/*`

`model.py` is read-only: if it must change, ask the integrator. Code against the C4 env API. Until D merges, its new calls are accepted and ignored, so unit-test your logic with a fake env.

## Facts you need

- Recurrent PPO runs on `[steps, slots]` rollouts with a validity mask: `collect`, `gae`, `update`, `checkpoint`, `run`, `main` and `--resume`.
- Opponents are drawn by weight from `[[opponents]]` after each match (`draw_opponent`, around line 127). Config is TOML, and unknown keys are an error.
- Today every external actor is a learner ("every external actor is a learner" in `DECISIONS.md`). The league changes that: some external slots are **frozen**.
- The policy is CNN plus MLP, then fuse, then `GRUCell(256)`, then 52 logits, plus a value head. `score()` matches Rust's sampler.

## Tasks

1. **Scripted pool.**
   - `[[opponents]]` entries take `policy = "scripted:<preset>"`, `weight`, `jitter` and optional `knobs`.
   - Add `configs/pool.toml`:
     - training profile, pair_mode any, 5 kills or 60 simulated seconds, initially 32 worlds. Apply §1 permanent weights. Keep all three map bands equally weighted by default via C4
     - all six presets, weighted toward tagger, overcorrector and hesitant throughout (configurable permanent shares)
     - `jitter` 0.25
     - random at a small weight
2. **Shaping fade.**
   - Config `[shaping]` sets `no_target_shot = -0.02`, `explore = 0.003`, and `fade_steps = 50_000_000` (env steps; 0 = permanent).
   - Every iteration, compute the linear factor and call `env.set_reward_weights`.
   - Handle terminal rewards across rollout boundaries even when a dead learner has no valid observation. Keep the last open transition until reward delivery. Log the current weights. Log shaped and unshaped return separately, so progress on the *true* objective is visible.
   - Count one env step per world decision period, independent of valid learner count. Log aggregate and per-world simulation speed, episode duration and visible time. Include update time.
3. **`--init` and `--anchor` (C5).**
   - `--init` loads the model weights only.
   - `--anchor` loads a frozen copy and adds `β · KL(π_θ ‖ π_anchor)` per valid step.
     - The KL is per head: Gaussian move (analytic), categorical look x and look y, Bernoulli buttons.
     - It is computed on the rollout's observations: rerun the anchor through the stored sequences using the same recurrent unroll as the PPO update.
   - Maintain independent anchor GRU history across rollouts. Cache anchor logits without gradients, reset on first, skip invalid rows. Never initialize from learner state.
   - Keep --resume for exact saved configuration. Add `--promote <pool-run>` with league config and a new output directory. Carry model, optimizer, global counters, fade progress and anchor provenance forward. Validate contracts, restart worlds and hidden states, initialize league history from the parent. Persist anchor reference and hash, league state, RNG and counters for resume. Fail clearly if a required anchor is missing.
   - `[anchor] beta = 0.5`, `fade_steps = 30_000_000`.
4. **League** (`league.py`, `configs/league.toml`).
   - Snapshot the learner every `snapshot_every` iterations (default 25) into `runs/<run>/league/<iter>.pt`, keeping a bounded recent window plus separately retained milestones, top performers and opponents exposing persistent weaknesses. Never prune source exports, active or queued models. Keep held-out evaluation seeds and checkpoints out of the training pool.
   - Each iteration, pick up to `active_snapshots` (default 4) frozen opponents by **PFSP**: weight ∝ p(1−p), where p is the learner's win rate vs that opponent, smoothed. Mix in configurable uniform sampling (default 10%) and hard opponents (10%), with neutral priors for unseen snapshots and a scripted fallback when empty.
   - Assign frozen snapshots to a fraction `league_fraction` (default 0.5) of worlds through `set_policy(world, 1, "external")`. The rest get scripted presets.
   - Follow C4. Queue one match ahead, tracking snapshot identity separately from actor policy. Apply changes only at episode boundaries. Rotate within the active cap as slots free up. Attribute Elo to the completed assignment. Give each frozen slot independent memory and reset at life boundaries.
   - During `collect`, run frozen opponents **batched per snapshot** under `torch.no_grad()`, with their own GRU states. Their transitions never enter the PPO buffer.
5. **Elo** (`league.py`).
   - An Elo table persisted to `league/elo.json`, updated from episode `winner` stats.
   - Scripted presets are **anchors with fixed ratings**: classic is 1000, and each other preset's rating comes from a one-off calibration in `eval.py`.
   - Log the learner's Elo per iteration.
6. **`eval.py`.**
   - Round robin over a list of checkpoints and presets: N matches per pair on fixed seeds and the training profile with mirrored pairs, identical world/map seeds and swapped sides. Use unjittered presets for calibration.
   - Outputs a win-rate matrix, an Elo table (Markdown and JSON), mean shots with no target per minute, and cells explored.
   - It also replaces the "watch it play" guesswork: save 2 episodes per pair for the viewer.
7. Export is unchanged apart from manifest `training` info: pool, league and anchor provenance.
8. Write `docs/archive/decisions-v3-E.md`, and update `trainer/README.md` with F’s imitation notes and the run recipes from plan §3 Phase 3.

## Acceptance

Use a small fake-env sequence to check auto-reset assignment, frozen exclusion and fade continuity. At integration use one short pool → promotion → league smoke with early snapshots. Leave calibration and full evaluation for real runs.
