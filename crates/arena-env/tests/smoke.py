"""Exercise C4 against a freshly built arena_env package."""

import json
from time import perf_counter

import numpy as np

from arena_env import ArenaEnv


def main() -> None:
    env = ArenaEnv({
        "seed": 11, "worlds": 1, "kill_limit": 1, "match_seconds": 60,
        "map": {"profile": "training", "pair_mode": "any", "seed": 3},
        "actors": [{"policy": "scripted", "temperature": 0.0},
                   {"policy": "scripted", "temperature": 0.0}],
        "reward": {"win": 2.0},
    })
    out = env.reset()
    assert out.episode_id[0] == out.assignment_id[0] == 0
    env.set_policy(0, 1, "scripted:hesitant", 0.25, knobs={"aim_gain": 0.7},
                   jitter=0.1, assignment_id=17)
    env.record_next(0)
    logits = np.zeros((2, env.spec["logits_size"]), np.float32)
    start = perf_counter()
    for episode in range(2):
        for _ in range(1200):
            out = env.step(logits)
            if out.done.all():
                break
        stats, = env.take_episodes()
        assert stats["episode_id"] == episode
        assert stats["assignment_id"] == (17 if episode else 0)
        assert out.episode_id[0] == episode + 1 and out.assignment_id[0] == 17
        assert out.assignment_ids.shape == (1, 2) and list(out.assignment_ids[0]) == [0, 17]
        assert stats["map"]["profile"] == "training" and not stats["size_miss"]
        assert stats["requested_band"] is None
        if episode == 0:
            elapsed = perf_counter() - start
            winner = stats["winner"]
            assert winner in (0, 1) and stats["elapsed_ticks"] < 3600
            assert stats["actors"][winner]["kills"] == 1
            assert stats["actors"][1 - winner]["deaths"] == 1
            assert out.reward[winner] == 2 and out.reward[1 - winner] == -2
            speed = stats["elapsed_ticks"] / env.spec["tick_rate"] / elapsed
            print(f"winner={winner} ticks={stats['elapsed_ticks']} rewards={out.reward} "
                  f"simulated seconds/s (one world)={speed:.2f}")
    (_, _, text), = env.take_recordings()
    recording = json.loads(text)
    assert recording["episode"]["assignment_id"] == 17
    assert recording["map"] == stats["map"] and recording["map"]["pair_mode"] == "any"
    bot = recording["bots"][1]
    assert bot["temperature"] == 0.25 and bot["reaction_ticks"] == 0
    assert bot["policy"] == "scripted:hesitant"
    assert bot["knobs"] and bot["knobs"] == stats["actors"][1]["knobs"]
    print(f"assignment=17 preset={bot['policy']} aim_gain={bot['knobs']['aim_gain']}")


if __name__ == "__main__":
    main()
