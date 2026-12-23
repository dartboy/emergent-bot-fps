# arena_env

Build from `trainer/` with `uv sync --system-certs`. From the repository root,
run `cargo test --locked -p arena-env --release` and
`trainer\.venv\Scripts\python.exe crates/arena-env/tests/smoke.py`.

## Training a learner against a pool

```python
from arena_env import ArenaEnv

env = ArenaEnv({
    "worlds": 32, "seed": 11, "kill_limit": 5, "match_seconds": 60,
    "map": {"profile": "training", "seed": None, "pair_mode": "any",
            "size_weights": [1, 1, 1]},
    "actors": [{"policy": "external"},
               {"policy": "scripted:hesitant", "temperature": 0.0,
                "knobs": {"aim_gain": 0.7}, "jitter": 0.1}],
    "reward": {"kill": 1, "death": -1, "damage_dealt": 0.005,
               "damage_taken": -0.005, "win": 2,
               "no_target_shot": -0.01, "explore": 0.002},
    "explore_cell": 2.0,
})
out = env.reset()
env.set_policy(0, 1, "external", 1.0, assignment_id=17)
env.set_reward_weights({"explore": 0.001})
```

Each world starts with the configured actors and IDs zero. Queue actor 1
after reset and after each done. The latest queued spec takes effect at
the next start and persists until replaced. Give each tracked assignment a
positive integer ID. An omitted ID uses zero. Scripted actors accept the
same keyword-only `knobs` and `jitter` in `set_policy` as in config. Each
episode applies overrides to the preset, then draws jitter in [0, 1] on a
separate stream for each actor. Temperature remains positional.

Supply float32 logits shaped [2 × worlds, 64] to `env.step(logits)`.
Both external slots receive observations and accept actions identically.
The trainer chooses which slots learn. For example, train on even rows
and dispatch valid odd rows to a frozen model by `assignment_id[world]`.
Keep both active and queued models available. Reset recurrent state on
`first`. Copy any arrays needed after the next call.

One decision advances up to three ticks. With `done`, reward and sampled
actions finish the old match. The observation, `episode_id` and
`assignment_id` already describe the new one. Drain `take_episodes()` for
completed IDs, map, policies, actor stats, actual `elapsed_ticks` and
`winner` (0, 1 or −1 for equal kills). Divide `visible_ticks` by
`env.spec["tick_rate"]` for seconds with a visible opponent in the latest
capture. Use `record_next(world)` before the start to save commands, hashes
and effective bot settings via `take_recordings()`.

## Sampling and scoring

The default profile is standard with mirrored pairs. Random maps draw
small, medium or large by relative weight, using the shorter side in metres
(20–35, 36–51, 52–80). Up to 32 deterministic seeds are tested. An impossible
small draw on standard or exhausted retries uses the first seed and reports
`size_miss`. Fixed seeds skip selection and return a null `requested_band`.

Defaults retain 120 seconds, no kill cap and Fragger scoring. Zero disables
each limit independently. Time rounds up to a decision boundary. A kill cap
ends the match after all events on that tick. Supplying a reward object
starts unspecified terms at zero. Later patches preserve omitted terms
and apply to future ticks across all worlds. The trainer schedules fades.

`base_return` includes the signed event weights and one terminal ±win
(zero on ties), even for dead actors. `shaping_return` counts only shots
without any opponent pixel in the preceding capture and first visits to
cells per life. Living positions are sampled after each tick. Cells use
floor division in x and z by `explore_cell` and in y by 1.5 m. Counts
continue at zero weight. Pending rewards arrive at the next valid
observation or at match end.
