"""Run configuration: a TOML file, merged over the defaults below.

Sections:

- `[run]`: name, seed, iterations, device, checkpoint cadence.
- `[ppo]`: recurrent PPO hyperparameters.
- `[record]`: how often sample episodes are saved for the game's viewer.
- `[env]`: passed to arena-env verbatim (crates/arena-env/src/config.rs:
  worlds, threads, match_seconds, actors, map, tuning, jitter, reward).
- `[[opponents]]`: the opponent pool. Each world draws an opponent per
  episode by weight (policy `scripted` or `random`, and a temperature).

Every key is optional; unknown keys are an error, so a typo cannot silently
fall back to a default.
"""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "run": {
        "name": "run",
        "seed": 1,
        # Training iterations (one rollout + one update each); 0 = until stopped.
        "iterations": 0,
        "device": "cuda",
        "checkpoint_every": 50,
        # Export ONNX + manifest with every checkpoint.
        "export": True,
        "torch_threads": 4,
    },
    "ppo": {
        # Decision periods per rollout (20 per second); also the BPTT window.
        "rollout_steps": 128,
        "epochs": 4,
        # Learner slots are split into this many minibatches (whole sequences).
        "minibatches": 4,
        "lr": 2.5e-4,
        "anneal_lr": False,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip": 0.2,
        "value_clip": 0.2,
        "value_coef": 0.5,
        "entropy_coef": 0.002,
        "max_grad_norm": 0.5,
        # Stop an update's epochs early once approx KL passes this (0 = never).
        "target_kl": 0.05,
    },
    "record": {
        # Save one sample episode every N iterations (0 = off) ...
        "every": 25,
        # ... and one at each checkpoint.
        "at_checkpoint": True,
    },
    "env": {
        "worlds": 96,
        "threads": 0,
        "match_seconds": 120,
        "actors": [
            {"policy": "external", "temperature": 1.0},
            {"policy": "scripted", "temperature": 0.5},
        ],
        "jitter": {"fraction": 0.1},
    },
    "opponents": [
        {"policy": "scripted", "temperature": 0.5, "weight": 3.0},
        {"policy": "random", "temperature": 1.0, "weight": 1.0},
    ],
}

# Sections checked key by key (env is checked by Rust).
_CHECKED = ("run", "ppo", "record")


def load(path: str | Path | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    user: dict[str, Any] = {}
    if path is not None:
        with open(path, "rb") as f:
            user = tomllib.load(f)
    for key, value in user.items():
        if key not in cfg:
            raise ValueError(f"unknown config section [{key}]")
        if key in _CHECKED:
            for k in value:
                if k not in cfg[key]:
                    raise ValueError(f"unknown key {key}.{k}")
            cfg[key].update(value)
        elif key == "env":
            cfg["env"].update(value)
        else:
            cfg[key] = value
    for dotted, value in (overrides or {}).items():
        section, k = dotted.split(".", 1)
        if section in _CHECKED and k not in cfg[section]:
            raise ValueError(f"unknown key {dotted}")
        cfg[section][k] = value
    validate(cfg)
    return cfg


def validate(cfg: dict[str, Any]) -> None:
    actors = cfg["env"]["actors"]
    learners = [a for a in actors if a["policy"] == "external"]
    if not learners:
        raise ValueError("env.actors needs at least one external (learning) actor")
    for a in learners:
        if not a.get("temperature", 1.0) > 0:
            raise ValueError("a learning actor needs a temperature > 0 (PPO scores sampled actions)")
    for o in cfg["opponents"]:
        if o.get("policy") not in ("scripted", "random"):
            raise ValueError(f"opponent policy must be scripted or random, got {o.get('policy')!r}")
        if not o.get("weight", 1.0) > 0:
            raise ValueError("opponent weights must be > 0")
    p = cfg["ppo"]
    if p["rollout_steps"] < 1 or p["epochs"] < 1 or p["minibatches"] < 1:
        raise ValueError("rollout_steps, epochs and minibatches must be >= 1")
