# Handoff v3-D: arena-env: training profile, scripted pool plumbing, shaping terms, match stats

Read `docs/archive/plan-arena-v3.md` first, especially contracts C1, C2 and C4, `rebuild.md` "Training environment", and the arena-env rows in `DECISIONS.md`. Your branch is `v3/d-env`.

## You own

`crates/arena-env/**`, which covers the Rust code, the PyO3 bindings and `python/arena_env/__init__.py`. Silo E writes the trainer that calls you. Coordinate only through C4.

## Facts you need

- `VecEnv` runs `worlds` 1v1 matches on rayon. One step is one decision period: 3 ticks, 20 Hz.
- Rewards accumulate and are delivered with the next observation or with `done`.
- Config is in `config.rs`: `RewardWeights` with `fragger()`, `match_seconds` 120, `actors`, map seed, side, and tuning jitter.
- `reward_tick` is in `arena.rs` (around line 217). Per-actor stats live in `arena.rs`, around line 13.
- The Python wrapper exposes `reset`, `step`, `record_next`, `set_policy`, `take_episodes`, `take_recordings` and `save_recordings`.
- Each episode builds a fresh world. Before A merges, the `training` profile behaves like standard. Code against `generate_profile`.

## Tasks

1. **Map profile.** Config `map.profile` takes `"standard"` or `"training"`. Episodes and recordings carry `profile` in their map spec, so the viewer can rebuild them.
2. **Scripted pool plumbing.**
   - Follow C4 for sized draws, fixed seed bypass, pair_mode and assignment IDs. Preserve the positional temperature parameter. Return IDs with the first observation even on auto-reset. Expose completed assignment separately.
   - `set_policy(world, actor, name, temperature=1.0, *, knobs=None, jitter=0.0, assignment_id=None)` applies at the next episode start of that world.
   - It parses `scripted:<preset>`, applies overrides with `with_overrides`, and jitters with the world's episode RNG.
   - Also accept per-actor `knobs` and `jitter` in the config `actors` list.
   - Record effective knobs in stats and replay bot descriptors. Use a separate deterministic jitter stream.
3. **Shaping terms (C4).**
   - `no_target_shot`: when a `Shot` event happens for an actor during a decision period whose last captured observation had **no opponent-flag pixel anywhere in the 96×96 frame**, add the weight. Compute the "any opponent pixel" bit once per capture, as a cheap scan of plane B flags.
   - `explore`: keep a per-life `HashSet<(i32, i32, i32)>` of cells, `floor(x/cell), floor(z/cell), floor(y/1.5)`. The first visit pays the weight. Clear the set on respawn.
   - `set_reward_weights(dict)` updates the weights for all worlds from the next decision on. The fade schedule lives in the trainer, not here.
   - Return separate permanent and shaping totals. Partial weight patches preserve unspecified weights. Keep fragger() unchanged. For v3 use §1 signed event weights and apply the terminal bonus once before final reward delivery, even for dead slots.
4. **Match control.** Add a `kill_limit` (0 = off): the episode ends when an actor reaches it. Use 5 kills / 60 simulated seconds in v3 training configs. Stop after processing all events on the terminal tick. No wall-clock pacing. Report actual elapsed ticks. Add `"winner"` to the episode stats: the actor with the most kills, or -1 on a tie.
5. **Stats.** Per actor and per episode: kills, deaths, damage dealt, shots, `no_target_shots`, `cells_explored`, time with the opponent visible, policy name and knobs. The trainer turns these into TensorBoard scalars and Elo.
6. **Frozen and external slots.** Confirm that `actors: [external, external]` works: both slots return observations and accept actions. Document how the trainer tells which slot is learning. It's a trainer concern: the env treats both alike.
7. Update the Python type stubs and README, and write `docs/archive/decisions-v3-D.md`.

## Acceptance

Use one short deterministic run with early termination and queued opponent change. Check winner, signed terminal reward, episode IDs, profile and effective knobs. Report observed throughput if available. No benchmark threshold. Integrator owns SIM_VERSION.
