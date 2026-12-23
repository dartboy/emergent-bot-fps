"""Check that the trainer scores actions with the distribution Rust samples from.

    uv run python scripts/check_sampling.py

Holds random logits fixed per slot for many steps and compares what the
environment sampled (act_move, act_look, act_buttons, act_marker) with fps_trainer.model.score:
per-component frequencies and means, and E[log p] against -entropy. A mismatch
here (bin order, temperature, spread clamp) would make PPO's ratios wrong.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena_env import ArenaEnv
from fps_trainer.train import policy_kl
from fps_trainer.model import MARKER, LOGITS_SIZE, BUTTONS, LOOK_X, LOOK_Y, MOVE_MEAN, MOVE_SPREAD, score

T = 0.7
STEPS = 1500

env = ArenaEnv({"worlds": 4, "match_seconds": 600, "actors": [{"policy": "external", "temperature": T}, {"policy": "random"}]})
rng = np.random.default_rng(3)
slots = np.arange(0, env.slots, 2)
fixed = rng.normal(0, 1.5, (env.slots, LOGITS_SIZE)).astype(np.float32)
fixed[:, MOVE_SPREAD] = rng.uniform(-6, 1, (env.slots, 2))  # beyond both clamp ends
out = env.reset()
moves, looks, buttons, markers, who = [], [], [], [], []
for _ in range(STEPS):
    answered = out.valid.copy()
    out = env.step(fixed)
    rows = slots[answered[slots] == 1]
    moves.append(out.act_move[rows].copy())
    looks.append(out.act_look[rows].copy())
    buttons.append(out.act_buttons[rows].copy())
    markers.append(out.act_marker[rows].copy())
    who.append(rows)
move, look, butt, marker, who = map(np.concatenate, (moves, looks, buttons, markers, who))
print(f"{len(who)} samples, T = {T}")

worst = 0.0
for s in slots:
    m = who == s
    n = int(m.sum())
    l = torch.from_numpy(fixed[s]).double()
    mean = torch.tanh(l[MOVE_MEAN]).numpy()
    std = (T * torch.exp(l[MOVE_SPREAD].clamp(-5, 0.5))).numpy()
    z_mean = np.abs(move[m].mean(0) - mean) / (std / np.sqrt(n))
    ratio_std = move[m].std(0) / std
    for sl, axis in ((LOOK_X, 0), (LOOK_Y, 1)):
        p = torch.softmax(l[sl] / T, 0).numpy()
        f = np.bincount(look[m][:, axis], minlength=21) / n
        worst = max(worst, float(np.max(np.abs(f - p) / np.sqrt(p * (1 - p) / n + 1e-12))))
    p = torch.sigmoid(l[BUTTONS] / T).numpy()
    f = butt[m].mean(0)
    worst = max(worst, float(np.max(np.abs(f - p) / np.sqrt(p * (1 - p) / n + 1e-12))))
    lp, ent = score(
        l.float().expand(n, LOGITS_SIZE),
        torch.from_numpy(move[m]),
        torch.from_numpy(look[m].astype(np.int64)),
        torch.from_numpy(butt[m].astype(np.float32)),
        torch.from_numpy(marker[m].astype(np.int64)),
        T,
    )
    guess = torch.distributions.Categorical(logits=l[MARKER] / T)
    p = guess.probs.numpy()
    f = np.bincount(marker[m], minlength=len(p)) / n
    worst = max(worst, float(np.max(np.abs(f - p) / np.sqrt(p * (1 - p) / n + 1e-12))))
    gap = float(lp.mean() + ent[0] + guess.entropy())
    gap_z = gap / float(lp.std() / np.sqrt(n))
    print(
        f"slot {s}: n={n} move mean z={z_mean.max():.1f} std ratio={ratio_std.round(3)} "
        f"E[log p]+H={gap:+.3f} (z {gap_z:+.1f})"
    )
    assert z_mean.max() < 5 and np.all(np.abs(ratio_std - 1) < 0.1) and abs(gap_z) < 5, "move or log-prob mismatch"
print(f"largest look/button/marker frequency z-score: {worst:.1f}")
assert worst < 5, "look or button frequencies do not match the scored distribution"
# Isolate the new head. Only the selected log probability and KL should change.
base = torch.zeros(12, LOGITS_SIZE)
shifted = base.clone()
shifted[:, MARKER.start] = 4
actions = (torch.zeros(12, 2), torch.zeros(12, 2, dtype=torch.long),
           torch.zeros(12, 6), torch.arange(12), T)
lp0, ent0 = score(base, *actions)
lp1, ent1 = score(shifted, *actions)
torch.testing.assert_close(ent0, ent1)
dist = torch.distributions.Categorical
a, b = [dist(logits=x[:, MARKER] / T) for x in (shifted, base)]
torch.testing.assert_close(lp1 - lp0, a.log_prob(actions[3]) - b.log_prob(actions[3]))
torch.testing.assert_close(policy_kl(shifted, base, T), torch.distributions.kl_divergence(a, b))
print("sampling, marker KL and entropy exclusion match")
