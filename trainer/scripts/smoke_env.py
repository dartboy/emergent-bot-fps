"""Environment smoke test: random logits for a while, throughput, one saved episode.

    uv run python scripts/smoke_env.py [--worlds 48] [--threads 0] [--steps 400]

Prints steps/s and decisions/s, checks the output invariants and writes one
recorded episode to runs/smoke/, which `replay verify` and the game can open.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from arena_env import ArenaEnv, SIM_VERSION


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=48)
    ap.add_argument("--threads", type=int, default=0, help="0 = one per logical CPU")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="runs/smoke")
    args = ap.parse_args()

    env = ArenaEnv(
        {
            "worlds": args.worlds,
            "threads": args.threads,
            "seed": args.seed,
            "match_seconds": 10,
            "jitter": {"fraction": 0.1},
        }
    )
    print(f"{SIM_VERSION}: {env.worlds} worlds x {env.actors} actors = {env.slots} slots, {env.spec['threads']} threads")
    env.record_next(0, {"run": "smoke"})
    rng = np.random.default_rng(args.seed)
    out = env.reset()
    assert out.valid[0::2].all() and out.first[0::2].all(), "every learner starts with an observation"
    assert not out.valid[1::2].any(), "in-sim opponents are never valid"

    logits = np.zeros((env.slots, env.spec["logits_size"]), np.float32)
    decisions = rewards = 0.0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        logits[:] = rng.uniform(-3, 3, logits.shape)
        answered = out.valid.copy()
        out = env.step(logits)
        assert (out.acted == answered).all(), "every answered observation was sampled"
        decisions += float(answered.sum())
        rewards += float(out.reward.sum())
    dt = time.perf_counter() - t0
    episodes = env.take_episodes()
    print(
        f"{args.steps} steps in {dt:.1f} s: {args.steps / dt:.1f} steps/s, {decisions / dt:.0f} decisions/s, "
        f"{decisions * 3 / 60 / dt:.0f} bot-seconds per second"
    )
    kills = sum(a["kills"] for e in episodes for a in e["actors"])
    print(f"{len(episodes)} episodes finished, {kills} kills, reward delivered {rewards:.2f}")
    paths = env.save_recordings(Path(args.out))
    for p in paths:
        print(f"recorded {p} ({p.stat().st_size / 1e6:.2f} MB): check with `replay verify {p.as_posix()}`")


if __name__ == "__main__":
    main()
